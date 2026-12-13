//! Prepare only a machine operator's matching, pinned Doctor task. The node and
//! unique request id fence late replies, including a reply after a core restart.

use super::*;
use crate::db::Tx;
use crate::modules::audit::{event, PgAuditSink};
use crate::modules::engines::store;
use crate::modules::jobs::{AttemptRow, JobRow};
use crate::modules::nodes::commands::NewCommand;
use crate::modules::scheduler::pipeline::{
    LaunchContributor, LaunchError, LaunchPlan, Placement, Resume,
};
use crate::seams::{AuditOutcome, AuditSink};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::NodeId;
use mrl_proto::agent::v1::{command::Kind, EnvironmentProbe, Probe};
use serde_json::json;

impl Installs {
    /// One pass of the resumable installation worker.
    pub async fn tick(&self) -> Result<(), JobsError> {
        let ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT id FROM engine_installs WHERE status IN ('PROBING','ENABLED') ORDER BY id",
        )
        .fetch_all(self.db.pool())
        .await?;
        for id in ids {
            let mut tx = self.db.begin().await?;
            let Some(row) = sqlx::query("SELECT * FROM engine_installs WHERE id=$1 AND status IN ('PROBING','ENABLED') FOR UPDATE SKIP LOCKED")
                .bind(id).fetch_optional(&mut *tx).await? else { continue };
            let req = request(&row)?;
            let Ok((bundle, _)) = verify(&req, &self.settings) else {
                continue;
            };
            let task = mrl_agent::probe::task(&req.digest);
            let org: Option<String> = row.try_get("org")?;
            let authority = org
                .filter(|id| Some(id) == self.settings.authority_org.as_ref())
                .and_then(|id| id.parse::<mrl_domain::ids::OrgId>().ok())
                .map(|id| id.as_uuid());
            let completed = sqlx::query(
                "SELECT p.node_id,p.request_id,p.state,
                COALESCE(c.state IN ('FAILED','EXPIRED','SUPERSEDED'),true) AS retry,
                COALESCE(r.progress=4 AND r.result->>'phase'='ready' AND r.task=$2
                    AND c.state NOT IN ('FAILED','EXPIRED','SUPERSEDED')
                    AND (pool.org_id IS NULL OR pool.org_id=$3),false) AS passed
                FROM engine_install_probes p LEFT JOIN machine_environment_requests r
                  ON r.node_id=p.node_id AND r.request_id=p.request_id AND r.operation=CASE WHEN p.state='PENDING' THEN 'prepare' ELSE 'check' END
                JOIN compute_nodes n ON n.id=p.node_id JOIN compute_pools pool ON pool.id=n.pool_id
                LEFT JOIN agent_commands c ON c.id=r.command_id AND c.node_id=p.node_id
                WHERE p.install_id=$1 AND p.state IN ('PENDING','CHECKING')
                AND (r.progress=4 OR p.expires_at<=now() OR c.id IS NULL OR c.state IN ('FAILED','EXPIRED','SUPERSEDED'))",
            )
            .bind(id)
            .bind(&task)
            .bind(authority)
            .fetch_all(&mut *tx)
            .await?;
            for result in completed {
                let node: Uuid = result.try_get("node_id")?;
                let passed: bool = result.try_get("passed")?;
                let state = match (passed, result.try_get::<String, _>("state")?.as_str()) {
                    (true, "PENDING") => "PREPARED",
                    (true, _) => "PASSED",
                    _ => "FAILED",
                };
                sqlx::query("UPDATE engine_install_probes SET state=$3,expires_at=CASE WHEN $4 THEN now() ELSE now()+interval '5 minutes' END WHERE install_id=$1 AND node_id=$2")
                    .bind(id).bind(node).bind(state).bind(result.try_get::<bool,_>("retry")?).execute(&mut *tx).await?;
                if state == "PASSED" {
                    self.publish(&mut tx, id, &bundle, node, result.try_get("request_id")?)
                        .await?;
                } else {
                    let action = if passed {
                        "engines.prepared"
                    } else {
                        "engines.check_failed"
                    };
                    self.audit(&mut tx, action, id, node).await?;
                }
            }
            let nodes = sqlx::query("SELECT n.id,coalesce(p.state='PREPARED',false) AS prepared FROM compute_nodes n
                JOIN compute_pools pool ON n.pool_id=pool.id
                LEFT JOIN engine_install_probes p ON p.node_id=n.id AND p.install_id=$1
                WHERE n.status='ONLINE' AND (pool.org_id IS NULL OR pool.org_id=$2)
                AND (p.state IS NULL OR p.state='PREPARED' OR (p.state='FAILED' AND p.expires_at<=now()))
                AND NOT EXISTS(SELECT 1 FROM machine_environment_requests r JOIN agent_commands c ON c.id=r.command_id
                    WHERE r.node_id=n.id AND c.state NOT IN ('FAILED','EXPIRED','SUPERSEDED')
                    AND r.progress<4 AND r.expires_at>now())
                ORDER BY n.id LIMIT 32 FOR UPDATE OF n SKIP LOCKED")
                .bind(id).bind(authority).fetch_all(&mut *tx).await?;
            for node in nodes {
                self.send(
                    &mut tx,
                    id,
                    node.try_get("id")?,
                    &task,
                    node.try_get("prepared")?,
                )
                .await?;
            }
            tx.commit().await?;
        }
        Ok(())
    }

    async fn send(
        &self,
        tx: &mut Tx,
        id: Uuid,
        node: Uuid,
        task: &str,
        prepared: bool,
    ) -> Result<(), JobsError> {
        let (operation, state) = if prepared {
            ("check", "CHECKING")
        } else {
            ("prepare", "PENDING")
        };
        let request = Uuid::now_v7();
        let probe = Kind::Probe(Probe {
            request_id: format!("{}{request}", mrl_proto::ENVIRONMENT_PROBE_PREFIX),
            environment: Some(EnvironmentProbe {
                task: task.into(),
                check_python: prepared,
            }),
            ..Default::default()
        });
        let sent = self
            .sender
            .send_in(
                tx,
                NodeId::from_uuid(node),
                NewCommand::new(probe).deadline(Duration::from_secs(30)),
            )
            .await
            .map_err(|_| JobsError::illegal("The machine did not accept the adapter check."))?;
        sqlx::query("INSERT INTO machine_environment_requests(node_id,operation,task,request_id,command_id,expires_at)
            VALUES($1,$5,$2,$3,$4,now()+interval '91 minutes')
            ON CONFLICT(node_id,operation) DO UPDATE SET task=excluded.task,request_id=excluded.request_id,
            command_id=excluded.command_id,expires_at=excluded.expires_at,progress=0,result=NULL")
            .bind(node).bind(task).bind(request).bind(sent.id).bind(operation).execute(&mut **tx).await?;
        sqlx::query("INSERT INTO engine_install_probes(install_id,node_id,request_id,expires_at,state)
            VALUES($1,$2,$3,now()+interval '91 minutes',$4)
            ON CONFLICT(install_id,node_id) DO UPDATE SET state=excluded.state,request_id=excluded.request_id,expires_at=excluded.expires_at")
            .bind(id).bind(node).bind(request).bind(state).execute(&mut **tx).await?;
        self.audit(tx, "engines.check_requested", id, node).await
    }

    async fn audit(
        &self,
        tx: &mut Tx,
        action: &str,
        id: Uuid,
        node: Uuid,
    ) -> Result<(), JobsError> {
        PgAuditSink::new(self.db.clone())
            .record_in(
                tx,
                event(
                    time::OffsetDateTime::now_utc(),
                    "system",
                    None,
                    action,
                    &format!("{id}/{node}"),
                    AuditOutcome::Success,
                    "",
                ),
            )
            .await?;
        Ok(())
    }

    async fn publish(
        &self,
        tx: &mut Tx,
        id: Uuid,
        b: &Bundle,
        node: Uuid,
        request: Uuid,
    ) -> Result<(), JobsError> {
        sqlx::query("SELECT pg_advisory_xact_lock(hashtext('mrl.engines.register'))")
            .execute(&mut **tx)
            .await?;
        sqlx::query("INSERT INTO training_engines(id,name,kind,origin) VALUES($1,$2,'engine','third_party') ON CONFLICT(name) DO NOTHING")
            .bind(Uuid::now_v7()).bind(&b.name).execute(&mut **tx).await?;
        let engine: Uuid = sqlx::query_scalar(
            "SELECT id FROM training_engines WHERE name=$1 AND origin='third_party'",
        )
        .bind(&b.name)
        .fetch_one(&mut **tx)
        .await?;
        let created = sqlx::query("INSERT INTO engine_versions(id,engine_id,version,manifest,schemas,manifest_sha256,
            runtime_ref,worker_protocol,status,approved_by,probe_results)
            SELECT id,$2,version,$3,$4,$5,lock_hash,'>=1.0,<2','ENABLED',approved_by,$6
            FROM engine_installs WHERE id=$1 AND approved_by IS NOT NULL ON CONFLICT(id) DO NOTHING")
            .bind(id).bind(engine).bind(&b.raw).bind(json!(b.schemas)).bind(store::manifest_sha256(&b.raw))
            .bind(json!({"cpu":{"status":"ENABLED","request_id":request.to_string()}})).execute(&mut **tx).await?;
        if created.rows_affected() == 1 {
            sqlx::query("INSERT INTO algorithm_definitions(engine_version_id,algorithm_id,display_name,summary,
                parent_trainer,switch,defaults,maturity,fidelity,fidelity_note,required_schemas,required_signals,
                config_schema,ui_schema,presets,emitted_metrics,verified_hw)
                SELECT ev.id,a->>'id',a->>'displayName',a->>'summary',a->>'parent',
                coalesce(a->'switch','{}'),coalesce(a->'defaults','{}'),a->>'maturity',a->>'fidelity',a->>'fidelityNote',
                ARRAY(SELECT jsonb_array_elements_text(a#>'{requires,datasetSchemas,train}')),
                ARRAY(SELECT key FROM jsonb_each_text(a#>'{requires,signals}') WHERE value='required'),
                ev.schemas->(a#>>'{config,schema}'),ev.schemas->(a#>>'{config,uiSchema}'),
                coalesce(a#>'{config,presets}','[]'),a->'metrics',ARRAY['cpu']
                FROM engine_versions ev CROSS JOIN LATERAL jsonb_array_elements(ev.manifest#>'{spec,algorithms}') a
                WHERE ev.id=$1").bind(id).execute(&mut **tx).await?;
            sqlx::query("UPDATE engine_installs SET status='ENABLED' WHERE id=$1")
                .bind(id)
                .execute(&mut **tx)
                .await?;
        }
        sqlx::query("INSERT INTO capability_evidence(id,engine_version_id,algorithm_id,hardware_class,source,node_id,result,decided_at,detail)
            SELECT gen_random_uuid(),$1,algorithm_id,'cpu','probe',$2,'PASSED',now(),jsonb_build_object('request_id',$3::uuid)
            FROM algorithm_definitions WHERE engine_version_id=$1")
            .bind(id).bind(node).bind(request).execute(&mut **tx).await?;
        sqlx::query("UPDATE engine_versions SET schemas=jsonb_set(schemas,'{__mrl_nodes}',
            (SELECT jsonb_agg(node_id ORDER BY node_id) FROM engine_install_probes WHERE install_id=$1 AND state='PASSED'))
            WHERE id=$1").bind(id).execute(&mut **tx).await?;
        self.audit(tx, "engines.checked", id, node).await
    }
}

/// Recheck the exact approved runtime and node after placement, including retries.
pub struct Launch(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for Launch {
    fn name(&self) -> &'static str {
        "installed_adapter"
    }

    async fn before_launch(
        &self,
        tx: &mut Tx,
        job: &JobRow,
        _attempt: &AttemptRow,
        _checkpoint: Resume,
    ) -> Result<Option<&'static str>, JobsError> {
        let estimate = crate::modules::submission::probe::probe_estimate(job);
        if job.kind != "TRAIN" || (job.run_id.is_none() && estimate.is_none()) {
            return Ok(None);
        }
        // Disable locks this same row before changing approval. Hold it until
        // the scheduler has committed the command, including on a replay.
        let approved: Option<bool> = sqlx::query_scalar(
            "SELECT i.status='ENABLED' AND i.approved_by IS NOT NULL AND v.status='ENABLED'
             FROM engine_installs i JOIN engine_versions v ON v.id=i.id
             WHERE i.id IN (
               SELECT engine_version_id FROM runs WHERE id=$1 AND org_id=$2 AND project_id=$3
               UNION ALL
               SELECT engine_version_id FROM resource_estimates WHERE $1 IS NULL AND id=$4
                 AND job_id=$5 AND org_id=$2 AND project_id=$3
             ) FOR SHARE OF i,v",
        )
        .bind(job.run_id)
        .bind(job.org_id)
        .bind(job.project_id)
        .bind(estimate)
        .bind(job.id)
        .fetch_optional(&mut **tx)
        .await?;
        Ok((approved == Some(false))
            .then_some("This adapter is no longer approved. Choose an enabled engine version."))
    }

    async fn contribute(
        &self,
        job: &JobRow,
        _attempt: &AttemptRow,
        p: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        let launch = &plan.launch;
        if !launch.engine_name.starts_with("ext-") {
            return Ok(());
        }
        let mut spec: serde_json::Value = serde_json::from_str(&launch.job_spec_json)
            .map_err(|e| LaunchError::Fail(FailureClass::HarnessError, e.to_string()))?;
        let estimate = crate::modules::submission::probe::probe_estimate(job);
        let approved: Option<(String,String)> = sqlx::query_as(
            "SELECT i.lock_hash,i.digest FROM engine_installs i
             JOIN engine_versions v ON v.id=i.id AND v.status='ENABLED'
             JOIN engine_install_probes p ON i.id=p.install_id
             JOIN algorithm_definitions a ON a.engine_version_id=i.id AND a.algorithm_id=$9
             WHERE p.node_id=$3 AND p.state='PASSED' AND i.status='ENABLED' AND i.approved_by IS NOT NULL
               AND i.name=$4 AND i.version=$5 AND i.id IN (
                 SELECT engine_version_id FROM runs WHERE id=$1 AND org_id=$2 AND project_id=$6
                 UNION ALL
                 SELECT engine_version_id FROM resource_estimates WHERE $1 IS NULL AND id=$7
                   AND job_id=$8 AND org_id=$2 AND project_id=$6
               )")
            .bind(job.run_id).bind(job.org_id).bind(p.node_id).bind(&launch.engine_name).bind(&launch.engine_version)
            .bind(job.project_id).bind(estimate).bind(job.id).bind(spec.get("algorithm").and_then(serde_json::Value::as_str))
            .fetch_optional(self.0.pool()).await.map_err(|e|LaunchError::Transient(e.to_string()))?;
        if let Some((_, digest)) = approved.filter(|(hash, _)| {
            launch.roles.len() == 1 && launch.roles[0].runtime_ref == format!("uv:sha256:{hash}")
        }) {
            spec["adapter_task"] = json!(mrl_agent::probe::task(&digest));
            plan.launch.job_spec_json = spec.to_string();
            return Ok(());
        }
        Err(LaunchError::Fail(
            FailureClass::DependencyEnv,
            "This adapter is disabled or its runtime has not passed the check on this machine."
                .into(),
        ))
    }
}
