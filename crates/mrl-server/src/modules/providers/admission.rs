//! HTTP workers request a permit for each transport attempt. Only admission metadata
//! crosses the agent link. The provider request and answer stay on the selected node.

use super::spec::Limits;
use crate::app::AppState;
use crate::db::Db;
use crate::modules::jobs::{AttemptRow, JobRow};
use crate::modules::scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement};
use axum::http::{HeaderMap, StatusCode};
use axum::{routing::post, Extension, Json, Router};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{AttemptId, NodeId};
use mrl_proto::agent::v1::Credential;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Runs after BuiltinLaunch, before the scheduler sends UpdateCredentials.
pub(crate) struct ProviderLaunch(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for ProviderLaunch {
    fn name(&self) -> &'static str {
        "provider_admission"
    }

    async fn contribute(
        &self,
        job: &JobRow,
        attempt: &AttemptRow,
        placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if job.kind != super::work::GENERATE || plan.launch.engine_name != "builtin" {
            return Ok(());
        }
        let invalid = || {
            LaunchError::Fail(
                FailureClass::UserConfig,
                "This provider or its selected machine changed. Submit the job again.".into(),
            )
        };
        let mut spec: Value =
            serde_json::from_str(&plan.launch.job_spec_json).map_err(|_| invalid())?;
        if !matches!(spec["task"].as_str(), Some("generate" | "judge_label")) {
            return Ok(());
        }
        // Run-backed generation uses only staged registry weights. Never issue a
        // provider credential or accept a mixed local/HTTP launch.
        if job.run_id.is_some() {
            return if spec["task"] == "generate"
                && spec["sandbox"] == "data_prep"
                && spec["inputs"]["model_version_ids"].is_array()
                && spec["inputs"].get("provider").is_none()
            {
                Ok(())
            } else {
                Err(invalid())
            };
        }
        let p = &mut spec["inputs"]["provider"];
        let provider = p["id"]
            .as_str()
            .and_then(super::parse_provider_id)
            .ok_or_else(invalid)?;
        let revision = p["revision"].as_i64().ok_or_else(invalid)?;
        if job.resource_request["roles"][0]["node_ids"]
            != serde_json::json!([NodeId::from_uuid(placement.node_id)])
        {
            return Err(invalid());
        }
        p["shared_admission"] = Value::Bool(true);
        plan.launch.job_spec_json = spec.to_string();
        // A launch is planned again after each prerequisite. Never replace a credential
        // the node already received. Unsent random values cannot authorize a caller.
        let mut bytes = [0_u8; 32];
        getrandom::fill(&mut bytes)
            .map_err(|_| LaunchError::Transient("Could not prepare provider admission.".into()))?;
        let token = crate::modules::datasets::store::hex(&bytes);
        let added = sqlx::query(
            "INSERT INTO provider_call_grants (digest, attempt_id, node_id, provider_id, revision)
             SELECT $1, a.id, $3, p.id, p.limits_revision FROM ai_providers p
             JOIN jobs j ON j.org_id = p.org_id AND j.project_id = p.project_id
             JOIN job_attempts a ON a.id = j.current_attempt_id AND a.job_id = j.id
             JOIN builtin_jobs b ON b.job_id = j.id
             WHERE a.id = $2 AND p.id = $4 AND j.id = $5 AND j.epoch = a.epoch
               AND j.kind = 'GENERATE' AND b.task IN ('generate', 'judge_label')
               AND b.inputs->'provider'->>'id' = $6 AND p.limits_revision = $7
               AND p.deleted_at IS NULL AND p.kind <> 'custom_command'",
        )
        .bind(Sha256::digest(token.as_bytes()).to_vec())
        .bind(attempt.id)
        .bind(placement.node_id)
        .bind(provider)
        .bind(job.id)
        .bind(super::provider_id_text(provider))
        .bind(revision)
        .execute(self.0.pool())
        .await
        .map_err(|_| LaunchError::Transient("Could not save provider admission.".into()))?;
        if added.rows_affected() != 1 {
            return Err(invalid());
        }
        plan.credentials.push(Credential {
            name: "PROVIDER_ADMISSION".into(),
            value: token.into_bytes(),
            expires_at: None,
        });
        Ok(())
    }
}

/// Grants only for policies verified by the managed launch contributor.
pub(crate) struct JudgeGrants {
    db: Db,
    mode: crate::config::Mode,
    transfer: crate::modules::scheduler::launch::Transfer,
}

impl JudgeGrants {
    pub(crate) fn new(db: &Db, cfg: &crate::Config) -> Self {
        Self {
            db: db.clone(),
            mode: cfg.server.mode,
            transfer: crate::modules::scheduler::launch::Transfer::from_config(db, cfg),
        }
    }

    pub(crate) async fn issue(
        &self,
        job: &JobRow,
        attempt: &AttemptRow,
        placement: &Placement,
        plan: &mut LaunchPlan,
        slot: &str,
        provider: Uuid,
    ) -> Result<Value, LaunchError> {
        let invalid = || {
            LaunchError::Fail(
                FailureClass::UserConfig,
                "Check the judge provider and its key, then try again.".into(),
            )
        };
        let retry = |_| LaunchError::Transient("Could not prepare judge admission.".into());
        let row = super::api::fetch(&self.db, provider)
            .await
            .map_err(retry)?
            .filter(|p| {
                (p.org_id, p.project_id) == (job.org_id, job.project_id)
                    && p.kind != "custom_command"
            })
            .ok_or_else(invalid)?;
        let (settings, grants) = super::work::provider_inputs(&self.db, &row, self.mode)
            .await
            .map_err(|_| invalid())?;
        // A retry after credential delivery must never reuse an old key for a new endpoint.
        let prefix = format!("JUDGE_{slot}_{}_", row.limits_revision);
        let org = crate::modules::checkpoints::service::storage_org(job.org_id);
        for g in grants {
            let seams = self.transfer.seams(&self.db).await?;
            let value = crate::modules::secrets::SecretResolver::new(self.db.clone(), self.mode)
                .resolve(
                    seams.secrets.as_ref(),
                    g.storage_org.as_deref().unwrap_or(&org),
                    g.secret,
                    &g.allowed_use,
                )
                .await
                .map_err(|_| invalid())?;
            plan.credentials.push(Credential {
                name: format!("{prefix}KEY"),
                value: value.expose().as_bytes().to_vec(),
                expires_at: None,
            });
        }
        let mut bytes = [0_u8; 32];
        getrandom::fill(&mut bytes)
            .map_err(|_| LaunchError::Transient("Could not prepare judge admission.".into()))?;
        let token = crate::modules::datasets::store::hex(&bytes);
        let saved = sqlx::query(
            "INSERT INTO provider_call_grants (digest, attempt_id, node_id, provider_id, revision)
            SELECT $1,a.id,$3,p.id,p.limits_revision FROM ai_providers p
            JOIN jobs j ON j.org_id=p.org_id AND j.project_id=p.project_id
            JOIN job_attempts a ON a.id=j.current_attempt_id AND a.job_id=j.id
            WHERE a.id=$2 AND p.id=$4 AND j.id=$5 AND j.epoch=a.epoch
              AND j.kind IN ('TRAIN','REWARD_PREVIEW') AND p.limits_revision=$6
              AND p.deleted_at IS NULL AND p.kind<>'custom_command'",
        )
        .bind(Sha256::digest(token.as_bytes()).to_vec())
        .bind(attempt.id)
        .bind(placement.node_id)
        .bind(provider)
        .bind(job.id)
        .bind(row.limits_revision)
        .execute(self.db.pool())
        .await
        .map_err(retry)?;
        if saved.rows_affected() != 1 {
            return Err(invalid());
        }
        plan.credentials.push(Credential {
            name: format!("{prefix}ADMISSION"),
            value: token.into_bytes(),
            expires_at: None,
        });
        Ok(settings)
    }
}

pub(super) fn routes(db: Db) -> Router<AppState> {
    Router::new()
        .route("/transfer/provider-permit", post(permit))
        .layer(Extension(db))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    attempt: AttemptId,
    epoch: i64,
    call: String,
    release: bool,
    // Only a release with reported usage can settle a capped reservation.
    usage: Option<[u64; 2]>,
}

async fn permit(
    Extension(db): Extension<Db>,
    headers: HeaderMap,
    Json(req): Json<Request>,
) -> StatusCode {
    let Some(key) = headers
        .get("x-mrl-provider-admission")
        .filter(|h| h.len() == 64)
    else {
        return StatusCode::FORBIDDEN;
    };
    apply(&db, Sha256::digest(key.as_bytes()).to_vec(), req)
        .await
        .unwrap_or(StatusCode::SERVICE_UNAVAILABLE)
}

async fn apply(db: &Db, digest: Vec<u8>, req: Request) -> Result<StatusCode, sqlx::Error> {
    let Ok(call) = Uuid::parse_str(&req.call) else {
        return Ok(StatusCode::BAD_REQUEST);
    };
    let mut tx = db.pool().begin().await?;
    // A single row lock serializes all nodes, job kinds, replicas and settings edits.
    // A separate statement after taking the lock sees the previous holder's commit.
    let auth: Option<(Uuid, Uuid, sqlx::types::Json<Limits>, bool)> = sqlx::query_as(
        "SELECT p.id, j.id, p.limits, a.state = 'PENDING' FROM provider_call_grants g
         JOIN job_attempts a ON a.id = g.attempt_id
         JOIN jobs j ON j.current_attempt_id = a.id AND j.id = a.job_id AND j.org_id = a.org_id
         JOIN ai_providers p ON p.id = g.provider_id AND p.org_id = j.org_id AND p.project_id = j.project_id
         WHERE g.digest = $1 AND a.id = $2 AND a.epoch = $3 AND j.epoch = a.epoch
           AND j.kind IN ('GENERATE','TRAIN','REWARD_PREVIEW') AND j.state IN ('PREPARING','RUNNING')
           AND a.state IN ('PENDING','LAUNCHING','RUNNING')
           AND (a.state = 'PENDING' OR a.lease_expires_at > clock_timestamp())
           AND p.deleted_at IS NULL AND p.limits_revision = g.revision
           AND EXISTS (SELECT 1 FROM attempt_placements ap WHERE ap.attempt_id = a.id
                       AND ap.node_id = g.node_id AND ap.org_id = j.org_id)
         FOR UPDATE OF p FOR SHARE OF j, a")
        .bind(digest).bind(req.attempt.as_uuid()).bind(req.epoch)
        .fetch_optional(&mut *tx).await?;
    let Some((provider, job, limits, pending)) = auth else {
        return Ok(StatusCode::FORBIDDEN);
    };
    if pending {
        // The agent's launching status can race the first permit request.
        return Ok(StatusCode::SERVICE_UNAVAILABLE);
    }
    // With two zero prices even a lost response cannot incur a charge.
    let free = limits.price_in_per_mtok == Some(0.0) && limits.price_out_per_mtok == Some(0.0);
    if let Some(cap) = limits
        .max_spend_usd_per_job
        .filter(|cap| !free || *cap == 0.0)
    {
        // The provider lock above also serializes reservations and settlements.
        // Keep these receipts beyond the one-minute rate window. Never refund on
        // timeout, bare release, repeated settlement or replacement of an attempt.
        if !req.release {
            let reserved = sqlx::query(
                "INSERT INTO provider_job_spend (job_id, call_id, attempt_id, provider_id)
                 SELECT $1, $2, $3, $5 FROM provider_job_spend WHERE job_id = $1
                    AND provider_id IN ($5, '00000000-0000-0000-0000-000000000000')
                 HAVING count(*) = count(cost_microusd)
                    AND coalesce(sum(cost_microusd), 0) < $4::text::numeric * 1000000
                 ON CONFLICT DO NOTHING",
            )
            .bind(job)
            .bind(call)
            .bind(req.attempt.as_uuid())
            .bind(cap.to_string())
            .bind(provider)
            .execute(&mut *tx)
            .await?;
            if reserved.rows_affected() == 0 {
                return Ok(StatusCode::PAYMENT_REQUIRED);
            }
        } else if let Some([input, output]) = req.usage {
            sqlx::query(
                "UPDATE provider_job_spend s SET cost_microusd =
                     $4::text::numeric * (p.limits->>'price_in_per_mtok')::numeric
                   + $5::text::numeric * (p.limits->>'price_out_per_mtok')::numeric
                 FROM ai_providers p
                 WHERE s.job_id = $1 AND s.call_id = $2 AND s.attempt_id = $3
                   AND s.cost_microusd IS NULL AND p.id = $6 AND s.provider_id = p.id",
            )
            .bind(job)
            .bind(call)
            .bind(req.attempt.as_uuid())
            .bind(input.to_string())
            .bind(output.to_string())
            .bind(provider)
            .execute(&mut *tx)
            .await?;
        }
    }
    if req.release {
        sqlx::query(
            "UPDATE provider_calls SET active_until = LEAST(active_until, clock_timestamp())
             WHERE provider_id = $1 AND call_id = $2 AND attempt_id = $3",
        )
        .bind(provider)
        .bind(call)
        .bind(req.attempt.as_uuid())
        .execute(&mut *tx)
        .await?;
    } else {
        sqlx::query(
            "DELETE FROM provider_calls WHERE provider_id = $1
             AND admitted_at <= statement_timestamp() - interval '1 minute'
             AND active_until <= statement_timestamp()",
        )
        .bind(provider)
        .execute(&mut *tx)
        .await?;
        // The relay and worker reject replies over five seconds old. Include that
        // delivery bound in orphan expiry, in addition to the full transport timeout.
        let admitted = sqlx::query(
            "INSERT INTO provider_calls (provider_id, call_id, attempt_id, admitted_at, active_until)
             SELECT $1, $2, $3, statement_timestamp(), statement_timestamp() + make_interval(secs => $4)
             FROM provider_calls WHERE provider_id = $1
             HAVING count(*) FILTER (WHERE active_until > statement_timestamp()) < $5
                AND count(*) FILTER (WHERE admitted_at > statement_timestamp() - interval '1 minute') < $6
             ON CONFLICT DO NOTHING")
            .bind(provider).bind(call).bind(req.attempt.as_uuid())
            .bind(f64::from(limits.timeout_seconds) + 5.0)
            .bind(i64::from(limits.max_concurrency)).bind(i64::from(limits.requests_per_minute))
            .execute(&mut *tx).await?;
        if admitted.rows_affected() == 0 {
            return Ok(StatusCode::TOO_MANY_REQUESTS);
        }
    }
    tx.commit().await?;
    Ok(StatusCode::NO_CONTENT)
}
