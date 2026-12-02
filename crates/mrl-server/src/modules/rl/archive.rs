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
    issued: bool,
    ticket_live: bool,
    put_revision: i64,
    put_ready: bool,
    closed: bool,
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
                    (u.ticket_expires_at IS NOT NULL OR u.command_id IS NOT NULL) AS issued,
                    COALESCE(u.ticket_expires_at > now(),false) AS ticket_live,
                    u.put_revision, u.put_ready, u.finished_at IS NOT NULL AS closed, COALESCE(c.state='EXPIRED' OR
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
              WHERE u.retry_at <= now()
                AND ((u.finished_at IS NOT NULL AND u.reconcile_put AND b.summary->>'archive_ref' IS NULL)
                     OR (u.finished_at IS NULL AND
                         (u.put_ready OR u.command_id IS NULL OR n.id IS NULL OR n.status='DECOMMISSIONED'
                          OR c.state IN ('FAILED','EXPIRED','SUPERSEDED')
                          OR (c.state = 'COMPLETED' AND (u.retained OR c.outcome IS NOT NULL OR u.recorded_at < now() - interval '20 minutes')))))
              ORDER BY u.retry_at,u.attempt_id,u.batch_no LIMIT 32",
        )
        .bind(mrl_agent::janitor::KEEP_ENDED.as_secs_f64())
        .fetch_all(self.db.pool())
        .await?;
        for item in pending {
            if let Err(error) = self.advance(seams, &item).await {
                tracing::warn!(attempt=%item.attempt_id, batch=item.batch_no, error=%error,
                    "rollout archive publication will retry");
                self.defer(&item, false, false).await?;
            }
        }
        Ok(())
    }

    async fn advance(&self, seams: &Seams, item: &Pending) -> Result<(), JobsError> {
        if !item.allowed {
            return self.finish(item, None).await;
        }
        let can_send = !item.closed && !item.node_removed && item.scratch_retained;
        if !can_send && !item.issued && !item.put_ready {
            return self.finish(item, None).await;
        }
        let namespace = crate::modules::checkpoints::service::storage_org(item.org_id);
        let ctx = item.context(&namespace);
        let objects = self.store.org_store(&namespace).await.map_err(storage)?;
        let path = item.path();
        let key = format!("{}{}{path}", objects.keys().prefix(), item.prefix());
        let accepted = item.outcome.as_ref().is_some_and(|r| r["accepted"] == true);
        let ready = if accepted || item.put_ready {
            true
        } else if item.issued {
            match objects.head(&key).await {
                Ok(info) => info.size == item.size_bytes as u64,
                Err(mrl_storage::StorageError::NotFound { .. }) => false,
                Err(error) => return Err(storage(error)),
            }
        } else {
            false
        };
        if ready {
            if let Some(artifact) = self.publish(seams, item, &ctx, &path).await? {
                return self.finish(item, Some(artifact)).await;
            }
        }

        if item.closed {
            return self.defer(item, false, true).await;
        }
        if !can_send || (item.command_id.is_some() && !item.retryable) {
            if item.ticket_live {
                return self.defer(item, false, true).await;
            }
            return self.finish(item, None).await;
        }
        if item.command_id.is_some() {
            return self.defer(item, true, true).await;
        }

        let mut tx = self.db.begin().await?;
        // Admission already fenced the worker event. The retained file can outlive its trainer.
        let Some(allowed): Option<bool> = sqlx::query_scalar(
            "SELECT rollout_archive_allowed($3,$4) FROM rollout_archive_uploads
             WHERE attempt_id=$1 AND batch_no=$2 AND command_id IS NULL AND finished_at IS NULL
               AND put_revision=$5
             FOR UPDATE",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(item.org_id)
        .bind(item.run_id)
        .bind(item.put_revision)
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
            return if item.ticket_live {
                self.defer(item, false, true).await
            } else {
                self.finish(item, None).await
            };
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
            "UPDATE rollout_archive_uploads
             SET command_id=$3, retained=true, put_ready=false,
                 ticket_expires_at=GREATEST(ticket_expires_at,$4)
             WHERE attempt_id=$1 AND batch_no=$2",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(sent.id)
        .bind(ticket.expires_at)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn publish(
        &self,
        seams: &Seams,
        item: &Pending,
        ctx: &RequestContext,
        path: &str,
    ) -> Result<Option<String>, JobsError> {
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
                ctx,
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
        match artifact {
            Ok(artifact) => Ok(Some(artifact.id)),
            Err(e)
                if e.status().is_server_error()
                    || e.code() == crate::error::ErrorCode::IdempotencyInProgress.as_str() =>
            {
                Err(storage(e))
            }
            Err(e) => {
                tracing::warn!(attempt=%item.attempt_id, batch=item.batch_no, code=e.code(),
                    "rollout archive failed P19 verification");
                Ok(None)
            }
        }
    }

    async fn defer(
        &self,
        item: &Pending,
        upload_again: bool,
        checked_put: bool,
    ) -> Result<(), JobsError> {
        sqlx::query(
            "UPDATE rollout_archive_uploads
             SET command_id=CASE WHEN $4 THEN NULL ELSE command_id END,
                 put_ready=put_ready AND NOT $5,
                 retry_at=now()+CASE WHEN finished_at IS NULL THEN interval '30 seconds' ELSE interval '5 minutes' END
             WHERE attempt_id=$1 AND batch_no=$2 AND command_id IS NOT DISTINCT FROM $3
               AND put_revision=$6 AND (finished_at IS NULL OR reconcile_put)",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(item.command_id)
        .bind(upload_again)
        .bind(checked_put)
        .bind(item.put_revision)
        .execute(self.db.pool())
        .await?;
        Ok(())
    }

    async fn finish(&self, item: &Pending, artifact: Option<String>) -> Result<(), JobsError> {
        let mut tx = self.db.begin().await?;
        let updated = sqlx::query(
            "UPDATE rollout_archive_uploads
             SET finished_at=COALESCE(finished_at,now()), reconcile_put=reconcile_put AND NOT $5
             WHERE attempt_id=$1 AND batch_no=$2 AND command_id IS NOT DISTINCT FROM $3
               AND put_revision=$4 AND (finished_at IS NULL OR reconcile_put)",
        )
        .bind(item.attempt_id)
        .bind(item.batch_no)
        .bind(item.command_id)
        .bind(item.put_revision)
        .bind(artifact.is_some() || !item.allowed)
        .execute(&mut *tx)
        .await?;
        if updated.rows_affected() == 0 {
            return Ok(());
        }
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
        tx.commit().await?;
        Ok(())
    }
}

/// Record a verified staged body before writing to external storage, then wake publication on completion.
pub(crate) async fn record_put(
    db: &Db,
    org: &str,
    relative: &str,
    size: u64,
    sha256: &str,
    completed: bool,
) -> Result<(), sqlx::Error> {
    if !relative.starts_with("jobs/") || !relative.contains("/rollout-archive/") {
        return Ok(());
    }
    let parts: Vec<_> = relative.splitn(8, '/').collect();
    let ["jobs", job, "rollout-archive", attempt, "rollouts", policy, file] = parts.as_slice()
    else {
        return Ok(());
    };
    let (Ok(job), Ok(attempt), Ok(policy), Some(batch)) = (
        Uuid::parse_str(job),
        Uuid::parse_str(attempt),
        policy.parse::<i64>(),
        file.strip_suffix(".parquet")
            .and_then(|n| n.parse::<i64>().ok()),
    ) else {
        return Ok(());
    };
    let org_id = if org == crate::modules::artifacts::LOCAL_ORG {
        Uuid::nil()
    } else if let Ok(org) = org.parse::<mrl_domain::ids::OrgId>() {
        org.as_uuid()
    } else {
        return Ok(());
    };
    sqlx::query(
        "UPDATE rollout_archive_uploads u
         SET put_revision=put_revision+1,
             reconcile_put=reconcile_put OR NOT $6,
             put_ready=put_ready OR $6,
             retry_at=now(),
             finished_at=CASE WHEN $6 THEN NULL ELSE finished_at END
         FROM rollout_batches b, job_attempts a
         WHERE u.attempt_id=$1 AND u.batch_no=$2 AND u.policy_version=$3
           AND u.ticket_expires_at IS NOT NULL
           AND a.id=u.attempt_id AND a.job_id=$4 AND a.org_id=$5
           AND b.attempt_id=u.attempt_id AND b.batch_no=u.batch_no
           AND b.summary->>'archive_ref' IS NULL AND rollout_archive_allowed($5,b.run_id)
           AND ($6 OR (u.size_bytes=$7 AND u.sha256=$8))",
    )
    .bind(attempt)
    .bind(batch)
    .bind(policy)
    .bind(job)
    .bind(org_id)
    .bind(completed)
    .bind(i64::try_from(size).unwrap_or(i64::MAX))
    .bind(sha256)
    .execute(db.pool())
    .await?;
    Ok(())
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
