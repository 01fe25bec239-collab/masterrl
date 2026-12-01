//! Publish staged rollout samples through P19, outside the durable CONTROL inbox.

use crate::app::AppState;
use crate::db::Db;
use crate::modules::artifacts::{
    Artifact, ArtifactStore, DownloadGuard, Error, Idempotency, NewArtifact, NewLink,
};
use crate::modules::jobs::JobsError;
use crate::modules::lineage::Relation;
use crate::modules::nodes::commands::{CommandKind, CommandSender, NewCommand};
use crate::modules::nodes::Gateway;
use crate::seams::{
    Authorizer, Decision, Principal, PrincipalKind, RequestContext, RequestMeta, Resource,
    SeamError, Seams,
};
use axum::http::StatusCode;
use mrl_domain::ids::{AttemptId, JobId, NodeId, ProjectId, RunId};
use mrl_proto::agent::v1::{command::Kind, UploadArtifacts, UploadItem};
use mrl_proto::common::v1::AttemptRef;
use mrl_storage::TicketMethod;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

const ACTOR: &str = "system:rollout";

#[derive(sqlx::FromRow)]
struct Pending {
    attempt_id: Uuid,
    batch_no: i64,
    node_id: Uuid,
    policy_version: i64,
    size_bytes: i64,
    sha256: String,
    command_id: Option<Uuid>,
    retained: bool,
    retryable: bool,
    scratch_retained: bool,
    node_removed: bool,
    run_id: Uuid,
    job_id: Uuid,
    org_id: Uuid,
    project_id: Uuid,
    epoch: i64,
    allowed: bool,
    recorded_at: time::OffsetDateTime,
    outcome: Option<Value>,
}

impl Pending {
    fn path(&self) -> String {
        format!("rollouts/{}/{}.parquet", self.policy_version, self.batch_no)
    }

    fn prefix(&self) -> String {
        format!("jobs/{}/rollout-archive/{}/", self.job_id, self.attempt_id)
    }

    fn context(&self, namespace: &str) -> RequestContext {
        let principal = Principal {
            id: ACTOR.into(),
            kind: PrincipalKind::Service,
            org: Some(namespace.to_owned()),
        };
        RequestContext::new(
            principal,
            &RequestMeta {
                trace_id: self.attempt_id.simple().to_string(),
                request_id: self.batch_no.to_string(),
            },
        )
        .with_project(ProjectId::from_uuid(self.project_id).to_string())
    }
}

// This authorizer is used only for P19 registration of one archive selected by the publisher.
struct ArchiveScope {
    project: String,
    org: Option<String>,
    run: String,
}

#[async_trait::async_trait]
impl Authorizer for ArchiveScope {
    async fn authorize(
        &self,
        ctx: &RequestContext,
        action: &str,
        res: &Resource,
    ) -> Result<Decision, SeamError> {
        let admitted = ctx.principal.id == ACTOR
            && res.org == self.org
            && res.project.as_ref() == Some(&self.project)
            && match (action, res.kind.as_str()) {
                ("uploads.write", "artifact") => res.id.is_none(),
                ("lineage.read", "artifact") => true,
                ("runs.read", "run") => res.id.as_ref() == Some(&self.run),
                _ => false,
            };
        Ok(if admitted {
            Decision::Allow
        } else {
            Decision::Deny
        })
    }
}

/// Turns an admitted trainer's staged file into a committed artifact.
pub struct Publisher {
    db: Db,
    store: Arc<ArtifactStore>,
    commands: CommandSender,
}

impl Publisher {
    /// Use the same P19 store and node gateway as the API.
    pub fn new(db: Db, store: Arc<ArtifactStore>, gateway: &Arc<Gateway>) -> Self {
        Self {
            db,
            store,
            commands: CommandSender::new(gateway, &[CommandKind::UploadArtifacts]),
        }
    }

    /// Advance queued archives. Each completed upload is registered once.
    pub async fn pass(&self, seams: &Seams) -> Result<(), JobsError> {
        let pending: Vec<Pending> = sqlx::query_as(
            "SELECT u.attempt_id,u.batch_no,u.node_id,u.policy_version,u.size_bytes,u.sha256,u.command_id,
                    u.retained, COALESCE(c.state='EXPIRED' OR
                        c.result #>> '{failure,class}' IN ('FAILURE_CLASS_INFRA_TRANSIENT', 'FAILURE_CLASS_NODE_LOST'), false) AS retryable,
                    (n.id IS NULL OR n.status='DECOMMISSIONED') AS node_removed,
                    COALESCE(a.ended_at > now() - make_interval(secs => $1), true) AS scratch_retained,
                    b.run_id,j.id AS job_id,j.org_id,j.project_id,a.epoch,u.recorded_at,CASE WHEN u.retained THEN c.result ELSE c.outcome END AS outcome,
                    rollout_archive_allowed(j.org_id,b.run_id) AS allowed
               FROM rollout_archive_uploads u
               JOIN rollout_batches b USING (attempt_id,batch_no)
               JOIN job_attempts a ON a.id=u.attempt_id JOIN jobs j ON j.id=a.job_id
               LEFT JOIN compute_nodes n ON n.id=u.node_id
               LEFT JOIN agent_commands c ON c.id=u.command_id
              WHERE u.finished_at IS NULL AND u.retry_at <= now()
                AND (u.command_id IS NULL OR n.id IS NULL OR n.status='DECOMMISSIONED' OR c.state IN ('FAILED','EXPIRED','SUPERSEDED')
                     OR (c.state = 'COMPLETED' AND (u.retained OR c.outcome IS NOT NULL OR u.recorded_at < now() - interval '20 minutes')))
              ORDER BY u.retry_at,u.attempt_id,u.batch_no LIMIT 32",
        )
        .bind(mrl_agent::janitor::KEEP_ENDED.as_secs_f64())
        .fetch_all(self.db.pool())
        .await?;
        for item in pending {
            if let Err(error) = self.advance(seams, &item).await {
                tracing::warn!(attempt=%item.attempt_id, batch=item.batch_no, error=%error,
                    "rollout archive publication will retry");
                self.defer(&item, false).await?;
            }
        }
        Ok(())
    }

    async fn advance(&self, seams: &Seams, item: &Pending) -> Result<(), JobsError> {
        if !item.allowed || (item.command_id.is_none() && item.node_removed) {
            return self.finish(item, None).await;
        }
        let namespace = crate::modules::checkpoints::service::storage_org(item.org_id);
        let ctx = item.context(&namespace);
        let objects = self.store.org_store(&namespace).await.map_err(storage)?;
        let path = item.path();
        let key = format!("{}{}{path}", objects.keys().prefix(), item.prefix());
        if item.command_id.is_some() {
            let accepted = item.outcome.as_ref().is_some_and(|r| r["accepted"] == true);
            let recover = item.retained && (item.retryable || item.node_removed);
            if !accepted {
                if !recover {
                    return self.finish(item, None).await;
                }
                // An interrupted command may have completed the PUT before its result was saved.
                match objects.head(&key).await {
                    Ok(info) if info.size == item.size_bytes as u64 => {}
                    Ok(_) | Err(mrl_storage::StorageError::NotFound { .. }) => {
                        return self.retry_or_finish(item).await;
                    }
                    Err(error) => return Err(storage(error)),
                }
            }
            let manifest = json!({
                "schema_version": "artifact-manifest/v1", "kind": "other",
                "created_at": item.recorded_at.format(&time::format_description::well_known::Rfc3339).map_err(storage)?,
                "files": [{"path":path,"size":item.size_bytes,"sha256":item.sha256,"role":"other"}]
            });
            // The request ID and digest remain fixed when registration committed before a crash.
            let key_id = format!("rollout-{}-{}", item.attempt_id, item.batch_no);
            let idem = Idempotency {
                key: key_id.clone(),
                request_sha256: mrl_storage::sha256_hex(manifest.to_string().as_bytes()),
            };
            let run = RunId::from_uuid(item.run_id).to_string();
            let mut publication = seams.clone();
            publication.authorizer = Arc::new(ArchiveScope {
                org: crate::modules::jobs::scope::org_text(item.org_id),
                project: ProjectId::from_uuid(item.project_id).to_string(),
                run: run.clone(),
            });
            let artifact = self
                .store
                .register(
                    &publication,
                    &ctx,
                    NewArtifact {
                        name: key_id,
                        project_id: ctx.project.clone(),
                        prefix: Some(item.prefix()),
                        manifest,
                        links: vec![NewLink {
                            relation: Relation::Produced,
                            from: Some(run),
                            to: None,
                        }],
                        uploads: Default::default(),
                    },
                    Some(&idem),
                )
                .await;
            return match artifact {
                Ok(artifact) => self.finish(item, Some(artifact.id)).await,
                Err(e)
                    if e.status().is_server_error()
                        || e.code() == crate::error::ErrorCode::IdempotencyInProgress.as_str() =>
                {
                    Err(storage(e))
                }
                Err(e) if recover && e.code() == "MRL-STORE-011" => {
                    self.retry_or_finish(item).await
                }
                Err(e) => {
                    tracing::warn!(attempt=%item.attempt_id, batch=item.batch_no, code=e.code(),
                        "rollout archive failed P19 verification");
                    self.finish(item, None).await
                }
            };
        }

        if item.retained && !item.scratch_retained {
            return self.finish(item, None).await;
        }
        let mut tx = self.db.begin().await?;
        // Admission already fenced the worker event. The retained file can outlive its trainer.
        let Some(allowed): Option<bool> = sqlx::query_scalar(
            "SELECT rollout_archive_allowed($3,$4) FROM rollout_archive_uploads
             WHERE attempt_id=$1 AND batch_no=$2 AND command_id IS NULL AND finished_at IS NULL
             FOR UPDATE",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(item.org_id)
        .bind(item.run_id)
        .fetch_optional(&mut *tx)
        .await?
        else {
            return Ok(());
        };
        if !allowed {
            drop(tx);
            return self.finish(item, None).await;
        }
        self.store
            .intend(&namespace, &key, None)
            .await
            .map_err(storage)?;
        let ticket = self
            .store
            .agent_ticket(seams, &ctx, &key, TicketMethod::Put, item.size_bytes as u64)
            .await
            .map_err(storage)?;
        let epoch = u64::try_from(item.epoch).map_err(storage)?;
        let attempt = AttemptId::from_uuid(item.attempt_id);
        // Serialize with removal and with the sender's node status check.
        let status: Option<String> =
            sqlx::query_scalar("SELECT status FROM compute_nodes WHERE id=$1 FOR UPDATE")
                .bind(item.node_id)
                .fetch_optional(&mut *tx)
                .await?;
        if status.is_none_or(|status| status == "DECOMMISSIONED") {
            drop(tx);
            return self.finish(item, None).await;
        }
        let sent = self
            .commands
            .send_in(
                &mut tx,
                NodeId::from_uuid(item.node_id),
                NewCommand::new(Kind::UploadArtifacts(UploadArtifacts {
                    attempt: Some(AttemptRef {
                        attempt_id: attempt.to_string(),
                        job_id: JobId::from_uuid(item.job_id).to_string(),
                        fencing_epoch: epoch,
                    }),
                    checkpoint_id: String::new(),
                    retained_rollout_archive: true,
                    items: vec![UploadItem {
                        local_path: path,
                        url: ticket.url,
                        sha256: item.sha256.clone(),
                        size: item.size_bytes as u64,
                        expires_at: Some(prost_types::Timestamp {
                            seconds: ticket.expires_at.unix_timestamp(),
                            nanos: 0,
                        }),
                    }],
                }))
                .attempt(attempt, epoch)
                .deadline(Duration::from_secs(300))
                .not_after(Some(ticket.expires_at)),
            )
            .await
            .map_err(storage)?;
        sqlx::query(
            "UPDATE rollout_archive_uploads SET command_id=$3, retained=true WHERE attempt_id=$1 AND batch_no=$2",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(sent.id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn retry_or_finish(&self, item: &Pending) -> Result<(), JobsError> {
        if item.node_removed || !item.scratch_retained {
            return self.finish(item, None).await;
        }
        self.defer(item, true).await
    }

    async fn defer(&self, item: &Pending, upload_again: bool) -> Result<(), JobsError> {
        sqlx::query(
            "UPDATE rollout_archive_uploads
             SET command_id=CASE WHEN $4 THEN NULL ELSE command_id END,
                 retry_at=now()+interval '30 seconds'
             WHERE attempt_id=$1 AND batch_no=$2 AND command_id IS NOT DISTINCT FROM $3
               AND finished_at IS NULL",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(item.command_id)
        .bind(upload_again)
        .execute(self.db.pool())
        .await?;
        Ok(())
    }

    async fn finish(&self, item: &Pending, artifact: Option<String>) -> Result<(), JobsError> {
        let mut tx = self.db.begin().await?;
        if let Some(artifact) = artifact {
            sqlx::query(
                "UPDATE rollout_batches
                    SET summary=jsonb_set(summary,'{archive_ref}',to_jsonb($3::text))
                  WHERE attempt_id=$1 AND batch_no=$2 AND summary->>'archive_ref' IS NULL
                    AND rollout_archive_allowed($4,run_id)",
            )
            .bind(item.attempt_id)
            .bind(item.batch_no)
            .bind(artifact)
            .bind(item.org_id)
            .execute(&mut *tx)
            .await?;
        }
        sqlx::query("UPDATE rollout_archive_uploads SET finished_at=now() WHERE attempt_id=$1 AND batch_no=$2")
            .bind(item.attempt_id).bind(item.batch_no).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(())
    }
}

fn storage(error: impl std::fmt::Display) -> JobsError {
    JobsError::Seam(SeamError::new("rollout archive", error.to_string()))
}

/// Rechecks current dataset privacy before issuing any standalone archive download.
pub struct RolloutDownloadGuard(pub Db);

#[async_trait::async_trait]
impl DownloadGuard for RolloutDownloadGuard {
    async fn check(
        &self,
        _state: &AppState,
        _ctx: &RequestContext,
        org: &str,
        artifact: &Artifact,
    ) -> Result<(), Error> {
        if artifact.created_by != ACTOR {
            return Ok(());
        }
        let allowed: bool = sqlx::query_scalar(
            "SELECT EXISTS(
                SELECT 1 FROM lineage_edges l JOIN runs r ON r.id=l.from_id
                WHERE l.org_id=$1 AND l.from_kind='run' AND l.to_kind='art'
                  AND l.to_id=$2 AND l.relation='produced' AND rollout_archive_allowed(r.org_id,r.id))",
        )
        .bind(org).bind(artifact.uuid()).fetch_one(self.0.pool()).await?;
        if !allowed {
            return Err(Error::coded(
                "MRL-PERM-270",
                StatusCode::FORBIDDEN,
                "This run's dataset does not allow sample text to be downloaded.",
            ));
        }
        Ok(())
    }
}
