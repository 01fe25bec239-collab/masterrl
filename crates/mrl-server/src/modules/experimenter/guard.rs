//! Apply the budget to actual placements and cancel outstanding work at the deadline.
use super::*;
use crate::db::Db;
use crate::modules::{
    jobs::{AttemptRow, JobRow, JobTransitions},
    scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement},
};
use crate::seams::{AuditEvent, AuditOutcome};
use mrl_domain::{failure::FailureClass, ids::ProjectId};

/// Rechecks the session even if the job waited in a queue through a core restart.
pub struct Guard(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for Guard {
    fn name(&self) -> &'static str {
        "experiment_limits"
    }
    async fn contribute(
        &self,
        job: &JobRow,
        _: &AttemptRow,
        p: &Placement,
        _: &mut LaunchPlan,
    ) -> std::result::Result<(), LaunchError> {
        if job.run_id.is_none() && job.kind != "CONVERT" {
            return Ok(());
        }
        let row:Option<(Value,bool,Value)>=sqlx::query_as(
            "SELECT s.plan,NOT s.stopped AND s.deadline>now(),j.arguments FROM experiment_sessions s JOIN experiment_journal j ON s.id=j.session_id
             WHERE s.org_id=$1 AND s.project_id=$2 AND (EXISTS(SELECT 1 FROM runs r WHERE r.id=$3 AND r.created_by=j.actor AND r.submit_key='experiment-'||j.ticket::text)
               OR EXISTS(SELECT 1 FROM weight_controls w JOIN model_versions v ON v.id=w.version_id WHERE v.job_id=$4 AND w.id=j.ticket))")
            .bind(job.org_id).bind(job.project_id).bind(job.run_id).bind(job.id).fetch_optional(self.0.pool()).await.map_err(|e|LaunchError::Transient(e.to_string()))?;
        if let Some((raw, live, args)) = row {
            let refuse = || {
                LaunchError::Fail(
                    FailureClass::UserConfig,
                    "The experiment ended or the placement exceeds its limits.".into(),
                )
            };
            let plan: Plan = serde_json::from_value(raw).map_err(|_| refuse())?;
            let gpus = args["config"]["resources"]["roles"][0]["gpu_count"]
                .as_u64()
                .unwrap_or(0);
            if !live
                || !plan.machines.contains(&NodeId::from_uuid(p.node_id))
                || p.gpu_ids().len() as u64 > gpus
            {
                return Err(refuse());
            }
        }
        Ok(())
    }
}

pub(crate) async fn expire(lab: &Lab, state: &AppState) -> Result<()> {
    let db = lab.0.db();
    let rows:Vec<(Uuid,Uuid,Uuid)>=sqlx::query_as(
        "WITH linked AS (
            SELECT r.id AS run_id,NULL::uuid AS job_id,j.session_id FROM experiment_journal j JOIN runs r ON r.submit_key='experiment-'||j.ticket::text AND r.created_by=j.actor
            UNION ALL SELECT NULL,v.job_id,j.session_id FROM experiment_journal j JOIN weight_controls w ON w.id=j.ticket JOIN model_versions v ON v.id=w.version_id
         )
         SELECT b.org_id,b.project_id,b.id FROM linked l JOIN experiment_sessions s ON s.id=l.session_id JOIN jobs b ON (b.run_id=l.run_id OR b.id=l.job_id)
         WHERE s.project_id=b.project_id AND s.org_id=b.org_id AND (s.stopped OR s.deadline<=now() OR b.created_at+make_interval(secs=>b.max_runtime_seconds)<=now())
         AND b.state IN ('QUEUED','ALLOCATING','PREPARING','RUNNING','RETRY_WAIT','PAUSED','PAUSING','RESUMING') LIMIT 100")
        .fetch_all(db.pool()).await?;
    for (org, project, id) in rows {
        let mut tx = db.begin().await?;
        if let Some(row) = JobTransitions::lock(&mut tx, org, id).await? {
            if JobTransitions::request_cancel(&mut tx, &row, "system:experimenter")
                .await
                .is_err()
            {
                continue;
            }
            state
                .seams
                .audit
                .record_in(
                    &mut tx,
                    AuditEvent {
                        at: state.seams.clock.now(),
                        actor: "system:experimenter".into(),
                        org: scope::org_text(org),
                        project: Some(ProjectId::from_uuid(project).to_string()),
                        action: "experiment.cancel".into(),
                        target: id.to_string(),
                        outcome: AuditOutcome::Success,
                        trace_id: Uuid::now_v7().simple().to_string(),
                    },
                )
                .await?;
            tx.commit().await?;
        }
    }
    Ok(())
}
