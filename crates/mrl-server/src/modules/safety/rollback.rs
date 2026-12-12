//! Durable, one-shot mitigation of divergent training. The original run stays stopped.
use super::{guardian, AppState, Batch, Db, JobTransitions, JobsError, Notice, Severity, Tx};
use crate::modules::jobs::scope;
use crate::seams::{Principal, PrincipalKind, RequestContext};
use mrl_domain::ids::{ProjectId, RunId};
use serde_json::json;
use uuid::Uuid;

pub(super) async fn queue(tx: &mut Tx, batch: &Batch, checkpoint: Uuid) -> Result<bool, JobsError> {
    if !super::auto_rollback_enabled(&batch.options) {
        return Ok(false);
    };
    let Some(rate) = batch
        .resolved
        .pointer("/engine/learning_rate")
        .and_then(|v| v.as_f64())
        .map(|lr| lr / 2.0)
        .filter(|lr| *lr > 0.0 && lr.is_finite())
    else {
        return Ok(false);
    };
    // A rollback child cannot start another automatic rollback, even if the server
    // crashed before recording the result. The private P31 submit key survives that gap.
    let queued = sqlx::query(concat!(
        "INSERT INTO safety_rollbacks (run_id, attempt_id, checkpoint_id, learning_rate)
        SELECT r.id, $2, c.id, $4 FROM runs r JOIN checkpoints c ON c.run_id=r.id
        WHERE r.id=$1 AND c.id=$3 AND c.org_id=r.org_id AND ",
        crate::modules::checkpoints::service::resumable!(),
        " AND NOT starts_with(r.submit_key, chr(31) || 'p37:rollback:')
        ON CONFLICT DO NOTHING",
    ))
    .bind(batch.run_id)
    .bind(batch.attempt_id)
    .bind(checkpoint)
    .bind(rate)
    .execute(&mut **tx)
    .await?;
    Ok(queued.rows_affected() == 1)
}

#[derive(sqlx::FromRow)]
struct Pending {
    run_id: Uuid,
    org_id: Uuid,
    project_id: Uuid,
    job_id: Uuid,
    created_by: String,
    checkpoint_id: Uuid,
    learning_rate: f64,
}

pub(super) async fn reconcile(db: &Db, state: &AppState) -> Result<(), JobsError> {
    let pending = sqlx::query_as::<_, Pending>(
        "SELECT s.run_id, r.org_id, r.project_id,
        j.id AS job_id, r.created_by, s.checkpoint_id, s.learning_rate
        FROM safety_rollbacks s JOIN runs r ON r.id=s.run_id
        JOIN jobs j ON j.run_id=r.id AND j.org_id=r.org_id AND j.project_id=r.project_id
        WHERE s.finished_at IS NULL AND j.state='CANCELLED' AND j.failure_class='SAFETY_HALT'
          AND j.current_attempt_id=s.attempt_id AND j.state_reason->>'code'='MRL-MODEL-370'
        ORDER BY s.run_id LIMIT 32",
    )
    .fetch_all(db.pool())
    .await?;
    for request in pending {
        if let Err(err) = request.submit(db, state).await {
            tracing::warn!(%err,run=%request.run_id,"could not submit safety rollback");
        }
    }
    Ok(())
}

impl Pending {
    fn principal(&self, mode: crate::config::Mode) -> Principal {
        // Solo projects have real organization IDs too. Only a solo server may
        // reconstruct the local owner, and P31 still checks its current permissions.
        if mode == crate::config::Mode::Solo && self.created_by == Principal::local_owner().id {
            Principal::local_owner()
        } else {
            Principal {
                id: self.created_by.clone(),
                org: scope::org_text(self.org_id),
                kind: if self.created_by.parse::<mrl_domain::ids::UserId>().is_ok() {
                    PrincipalKind::User
                } else {
                    PrincipalKind::Service
                },
            }
        }
    }

    async fn submit(&self, db: &Db, state: &AppState) -> Result<(), JobsError> {
        let org = scope::org_text(self.org_id);
        let ctx = RequestContext {
            principal: self.principal(state.config.server.mode),
            org,
            project: Some(ProjectId::from_uuid(self.project_id).to_string()),
            trace_id: Uuid::new_v4().simple().to_string(),
            request_id: format!("p37:rollback:{}", self.run_id),
        };
        let child = match crate::modules::runs::branch::safety_branch(
            state,
            db,
            &ctx,
            self.run_id,
            self.checkpoint_id,
            self.learning_rate,
        )
        .await
        {
            Ok(id) => Some(id),
            Err(JobsError::Api(e))
                if e.code.status().is_client_error()
                    && e.code != crate::error::ErrorCode::IdempotencyInProgress =>
            {
                None
            }
            Err(JobsError::Domain(e)) if e.status.is_client_error() => None,
            Err(e) => return Err(e),
        };
        let mut tx = db.begin().await?;
        let Some(job) = JobTransitions::lock(&mut tx, self.org_id, self.job_id).await? else {
            return Ok(());
        };
        if sqlx::query(
            "UPDATE safety_rollbacks SET child_id=$2, finished_at=now()
            WHERE run_id=$1 AND finished_at IS NULL",
        )
        .bind(self.run_id)
        .bind(child)
        .execute(&mut *tx)
        .await?
        .rows_affected()
            == 0
        {
            return Ok(());
        }
        let accepted = if let Some(id) = child {
            sqlx::query_scalar::<_, bool>(
                "SELECT state <> 'REJECTED' FROM jobs WHERE run_id=$1 AND org_id=$2",
            )
            .bind(id)
            .bind(self.org_id)
            .fetch_one(&mut *tx)
            .await?
        } else {
            false
        };
        guardian::notify(&mut tx,&job,self.run_id, Notice {
            source:"safety", code:"MRL-MODEL-370", title:"Training loss is unstable.", severity:Severity::Critical,
            detail:json!({"detector":"D-DV-01","action":if accepted {"rollback"} else {"review_resume"},
                "message":if accepted {"Submitted a recovery run with half the learning rate."} else {"Automatic recovery could not start. Review the checkpoint and run settings."},
                "child_run_id":child.map(|id|RunId::from_uuid(id).to_string()),
                "resume_checkpoint_id":mrl_domain::ids::CheckpointId::from_uuid(self.checkpoint_id).to_string()})
        }).await?;
        guardian::audit(state.seams.audit.as_ref(), &mut tx, &job, "safety.rollback").await?;
        tx.commit().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Mode;

    #[test]
    fn p37_local_owner_depends_on_server_mode_even_for_an_organization_project() {
        let request = Pending {
            run_id: Uuid::new_v4(),
            org_id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            job_id: Uuid::new_v4(),
            created_by: Principal::local_owner().id,
            checkpoint_id: Uuid::new_v4(),
            learning_rate: 0.0001,
        };
        assert_eq!(
            request.principal(Mode::Solo).kind,
            PrincipalKind::LocalOwner
        );
        assert_ne!(
            request.principal(Mode::Team).kind,
            PrincipalKind::LocalOwner
        );
    }
}
