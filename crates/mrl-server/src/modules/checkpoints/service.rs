//! [`CheckpointService`]: staging, the commit, corruption, full verification, resume points,
//! emergency checkpoints and the fast background tick.
//!
//! Job and attempt locks precede run and checkpoint row locks. The publisher uses a
//! checkpoint advisory lock while it copies checked objects, then rechecks the row locks.

pub(crate) use super::hf::ModelInventory;
use super::CheckpointsConfig;
use crate::db::{Db, DbError, Tx};
use crate::modules::artifacts::{ArtifactStore, LOCAL_ORG};
use crate::modules::events::{NewEvent, OutboxWriter};
use crate::modules::jobs::{scope, Chains, JobRow, JobTransitions, JobsError};
use crate::modules::nodes::commands::{envelope_len, CommandKind, CommandSender, NewCommand};
use crate::modules::nodes::Gateway;
use crate::seams::{
    AuditEvent, AuditOutcome, AuditSink, Principal, RequestContext, RequestMeta, SeamError, Seams,
    SecretStore,
};
use mrl_domain::ids::{AttemptId, CheckpointId, JobId, NodeId, RunId};
use mrl_domain::state::{Checkpoint, CheckpointEvent, CheckpointState, StateMachine};
use mrl_proto::agent::v1::{
    command::Kind, CheckpointAttempt, CheckpointDecision, Command, UploadArtifacts, UploadItem,
};
use mrl_proto::common::v1::AttemptRef;
use mrl_proto::worker::v1::{
    CheckpointCommitRequest, CheckpointKind, CheckpointStaged, CommitState,
};
use mrl_storage::{StorageError, Store, TicketMethod, TransferOptions};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use time::OffsetDateTime;
use tokio::sync::OnceCell;
use uuid::Uuid;

/// Most files one checkpoint may list. The upload command has a separate wire-size limit.
pub const MAX_FILES: usize = 4096;
/// Largest manifest the commit reads.
const MAX_MANIFEST_BYTES: u64 = 16 << 20;
const FILE_ROLES: &[&str] = &[
    "weights",
    "adapter",
    "config",
    "tokenizer",
    "optimizer",
    "scheduler",
    "rng",
    "trainer_state",
    "other",
    "manifest",
];
/// File roles dropped by optimizer stripping.
pub const STATE_ROLES: [&str; 4] = ["optimizer", "scheduler", "rng", "trainer_state"];

static KINDS: &[CommandKind] = &[
    CommandKind::UploadArtifacts,
    CommandKind::CheckpointAttempt,
    CommandKind::CheckpointDecision,
];

// Always use the producing run (which may be a branch parent). A worker
// cannot select the generic policy by changing the format on a TRL save.
macro_rules! has_training_state {
    () => {
        "EXISTS (SELECT FROM runs src
           LEFT JOIN engine_versions ev ON ev.id = src.engine_version_id
           LEFT JOIN training_engines te ON te.id = ev.engine_id
           LEFT JOIN run_configs rc ON rc.run_id = src.id
           WHERE src.id = c.run_id
             AND (src.engine_version_id IS NULL OR ev.manifest #>> '{spec,checkpoint,format}' = c.layout)
             AND (COALESCE(te.name, split_part(rc.resolved #>> '{common,engine}', '@', 1), '') <> 'trl'
                  OR (c.layout = 'hf-trainer-v1' AND c.kind = CASE
                     WHEN rc.resolved #>> '{common,update,strategy}' = 'full' THEN 'full_resume'
                     ELSE 'adapter_only' END))
             AND CASE WHEN c.layout IN ('mlx-sft-v1','hf-trainer-v1') THEN
               (SELECT CASE WHEN c.layout = 'mlx-sft-v1' THEN
                  te.name = 'mlx' AND c.kind = CASE
                    WHEN rc.resolved #>> '{common,update,strategy}' = 'full' THEN 'full_resume'
                    ELSE 'adapter_only' END
                  AND count(*) FILTER (WHERE (f.path,f.role) IN
                    (('optimizer.safetensors','optimizer'),('trainer_state.json','trainer_state'))) = 2
                ELSE count(*) FILTER (WHERE (f.path,f.role) IN
                    (('optimizer.pt','optimizer'),('scheduler.pt','scheduler'),
                     ('rng_state.pth','rng'),('trainer_state.json','trainer_state'))) = 4 END
                  AND CASE WHEN EXISTS (SELECT FROM trainer_gangs WHERE attempt_id=c.attempt_id)
                    THEN EXISTS (SELECT FROM trainer_gangs
                            WHERE attempt_id=c.attempt_id AND effective_precision IS NOT NULL)
                      AND c.hf_resume_files @> ARRAY['shards.json','model.safetensors.index.json']
                      AND c.hf_resume_files <@ array_agg(f.path)
                    ELSE c.hf_resume_files <@ array_agg(f.path) FILTER (WHERE f.role =
                     CASE c.kind WHEN 'adapter_only' THEN 'adapter' ELSE 'weights' END) END
                  AND CASE c.kind
                    WHEN 'full_resume' THEN c.hf_resume_files && ARRAY['model.safetensors','model.safetensors.index.json']
                    WHEN 'adapter_only' THEN c.hf_resume_files @> ARRAY['adapter_model.safetensors','adapter_config.json']
                    ELSE false END
                FROM checkpoint_files f WHERE f.checkpoint_id = c.id AND f.size_bytes > 0)
             ELSE c.kind = 'full_resume' OR (c.kind = 'adapter_only' AND
               (SELECT count(DISTINCT f.role) FROM checkpoint_files f WHERE f.checkpoint_id = c.id
                 AND f.role IN ('optimizer','scheduler','rng','trainer_state')) = 4)
             END)"
    };
}
pub(crate) use has_training_state;

// The existing proof stores HF-format weight paths for both Trainer and MLX.
// NULL means the storage check is pending, an empty list means it failed.
macro_rules! unchecked {
    () => {
        "c.state='COMMITTED' AND c.layout IN ('hf-trainer-v1','mlx-sft-v1')
           AND (c.kind <> 'weights_only' OR EXISTS (SELECT FROM trainer_gangs WHERE attempt_id=c.attempt_id))
           AND c.hf_resume_files IS NULL"
    };
}
pub(crate) use unchecked;

// Keep implicit selection and retention consistent with the scheduler, including a
// failed staging checksum that is still waiting for a server rehash.
macro_rules! verified_checkpoint {
    () => {
        "c.state = 'COMMITTED' AND c.safety_status <> 'SUSPECT'
             AND NOT EXISTS (SELECT 1 FROM job_attempts s WHERE s.resume_from_checkpoint_id = c.id
                 AND s.exit_report #>> '{failure,sub_code}' = 'MRL-STORE-010'
                 AND s.ended_at > COALESCE(c.verified_at, '-infinity'))"
    };
}
pub(crate) use verified_checkpoint;

macro_rules! resumable {
    () => {
        concat!(
            crate::modules::checkpoints::service::verified_checkpoint!(),
            " AND ",
            crate::modules::checkpoints::service::has_training_state!()
        )
    };
}
pub(crate) use resumable;

macro_rules! ckpt_cols {
    () => {
        "id, org_id, storage_org, run_id, job_id, attempt_id, attempt_epoch, global_step, \
         policy_version, kind, layout, is_final, state, state_version, verification_level, \
         manifest_key, manifest_sha256, total_bytes, file_count, metrics_at_save, corrupt_reason, \
         commit_requested_at, upload_command_id, tickets_expire_at, node_id, created_at, \
         committed_at, verified_at"
    };
}
pub(crate) use ckpt_cols;

/// One `checkpoints` row.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct CheckpointRow {
    /// Checkpoint id.
    pub id: Uuid,
    /// The org when it was staged.
    pub org_id: Uuid,
    /// Storage org text (`orgs/{storage_org}/…`).
    pub storage_org: String,
    /// The run.
    pub run_id: Uuid,
    /// The run's job.
    pub job_id: Uuid,
    /// The attempt that wrote it.
    pub attempt_id: Uuid,
    /// That attempt's fencing epoch.
    pub attempt_epoch: i64,
    /// Training step.
    pub global_step: i64,
    /// Online RL policy version.
    pub policy_version: Option<i64>,
    /// `full_resume`, `weights_only` or `adapter_only`.
    pub kind: String,
    /// Format tag, like `hf-trainer-v1`.
    pub layout: String,
    /// The run's final checkpoint.
    pub is_final: bool,
    /// State (wire name).
    pub state: String,
    /// Bumped by every state change; the event sequence.
    pub state_version: i64,
    /// `manifest_head` or `full_rehash`, once verified.
    pub verification_level: Option<String>,
    /// Object key of the checkpoint manifest.
    pub manifest_key: Option<String>,
    /// sha256 of the manifest.
    pub manifest_sha256: Option<Vec<u8>>,
    /// Sum of file sizes.
    pub total_bytes: Option<i64>,
    /// Number of files.
    pub file_count: Option<i32>,
    /// Metrics the worker reported at this step.
    pub metrics_at_save: Option<Value>,
    /// Why it is CORRUPT.
    pub corrupt_reason: Option<String>,
    /// When the worker asked to commit.
    pub commit_requested_at: Option<OffsetDateTime>,
    /// The `UploadArtifacts` command with the current tickets.
    pub upload_command_id: Option<Uuid>,
    /// When those tickets end.
    pub tickets_expire_at: Option<OffsetDateTime>,
    /// The node that staged it.
    pub node_id: Option<Uuid>,
    /// Staged.
    pub created_at: OffsetDateTime,
    /// Committed.
    pub committed_at: Option<OffsetDateTime>,
    /// Last verified.
    pub verified_at: Option<OffsetDateTime>,
}

impl CheckpointRow {
    /// The state.
    pub fn state(&self) -> CheckpointState {
        CheckpointState::from_str(&self.state).unwrap_or(CheckpointState::Corrupt)
    }

    /// True while it may still commit.
    pub fn is_open(&self) -> bool {
        matches!(
            self.state(),
            CheckpointState::Writing | CheckpointState::Uploaded | CheckpointState::Verifying
        )
    }
}

/// One `checkpoint_files` row.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct FileRow {
    /// Path relative to the checkpoint.
    pub path: String,
    /// What it is for (`weights`, `optimizer`, `manifest`, …).
    pub role: String,
    /// Where it is stored.
    pub object_key: String,
    /// The upload-only key. Older checkpoints stored this in `object_key`.
    pub staging_key: Option<String>,
    /// sha256.
    pub sha256: Vec<u8>,
    /// Size in bytes.
    pub size_bytes: i64,
    /// The object's entity tag at commit.
    pub storage_checksum: Option<String>,
}

/// How an emergency checkpoint request ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmergencyOutcome {
    /// A checkpoint staged after the request committed.
    Committed(Uuid),
    /// The agent refused the request or it was never sent.
    Refused(String),
    /// Nothing committed before the deadline.
    TimedOut,
}

/// Where the ticket signing key comes from: the server's keychain (production) or a store
/// handed in (tests). It is only opened when the first ticket is needed.
pub(crate) enum Secrets {
    Given(Arc<dyn SecretStore>),
    Keychain {
        service: String,
        dir: Result<std::path::PathBuf, String>,
        backend: crate::modules::keychain::KeychainBackend,
    },
}

impl Secrets {
    pub(crate) fn given(s: Arc<dyn SecretStore>) -> Self {
        Self::Given(s)
    }

    /// The same keychain `main` opens for the server's seams.
    // ponytail: a second handle on the server's keychain, because modules can't reach the
    // seams; A1 may add a module hook that hands modules `AppState`.
    pub(crate) fn keychain(config: &crate::Config) -> Self {
        Self::Keychain {
            service: config.auth.keychain_service.clone(),
            dir: crate::pgbundle::data_dir(&config.pgbundle)
                .map(|d| d.join("secrets"))
                .map_err(|e| e.to_string()),
            backend: config.keychain.backend,
        }
    }
}

/// See the module docs.
pub struct CheckpointService {
    db: Db,
    store: Arc<ArtifactStore>,
    secrets: Secrets,
    seams: OnceCell<Seams>,
    commands: CommandSender,
    config: CheckpointsConfig,
}

fn seam(what: &'static str, e: impl std::fmt::Display) -> JobsError {
    JobsError::Seam(SeamError::new(what, e.to_string()))
}

pub(super) fn storage(e: StorageError) -> JobsError {
    seam("storage", e)
}

/// Lowercase hex.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// 64 lowercase hex characters as 32 bytes.
pub(crate) fn sha_bytes(s: &str) -> Option<Vec<u8>> {
    if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    (0..32)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok())
        .collect()
}

fn kind_name(k: i32) -> Option<&'static str> {
    match CheckpointKind::try_from(k).ok()? {
        CheckpointKind::FullResume => Some("full_resume"),
        CheckpointKind::WeightsOnly => Some("weights_only"),
        CheckpointKind::AdapterOnly => Some("adapter_only"),
        CheckpointKind::Unspecified => None,
    }
}

/// The storage org text for a job's org (P19's spelling: `local` for the solo tenant).
pub fn storage_org(org: Uuid) -> String {
    scope::org_text(org).unwrap_or_else(|| LOCAL_ORG.to_owned())
}

fn is_cancelled_or_over(job_state: &str) -> bool {
    matches!(
        job_state,
        "CANCELLING" | "CANCELLED" | "COMPLETED" | "FAILED" | "REJECTED"
    )
}

/// The checks a staged file list must pass; `Err` is why it can't be used.
fn check_files(s: &CheckpointStaged) -> Result<(), String> {
    if s.files.is_empty() || s.files.len() > MAX_FILES {
        return Err(format!(
            "it lists {} files; 1 to {MAX_FILES} are allowed",
            s.files.len()
        ));
    }
    let manifests: Vec<_> = s.files.iter().filter(|f| f.role == "manifest").collect();
    if manifests.len() != 1 || manifests[0].sha256 != s.manifest_sha256 {
        return Err("it needs exactly one manifest file with the manifest digest".into());
    }
    if s.files.len() < 2 || manifests[0].size > MAX_MANIFEST_BYTES {
        return Err("it needs at least one data file and a manifest of at most 16 MiB".into());
    }
    if s.metrics_at_step.keys().any(|name| name.contains('\0')) {
        return Err("a metric name contains a NUL character".into());
    }
    if i64::try_from(s.step).is_err() || s.policy_version >= i64::MAX as u64 {
        return Err("its step or policy version is too large".into());
    }
    let mut seen = HashSet::new();
    for f in &s.files {
        if sha_bytes(&f.sha256).is_none() {
            return Err(format!("{} has no valid sha256", f.path));
        }
        if i64::try_from(f.size).is_err() {
            return Err(format!("{} is too large", f.path));
        }
        if !FILE_ROLES.contains(&f.role.as_str()) || f.path.contains('\0') {
            return Err(format!("{} has an invalid file role or path", f.path));
        }
        if !seen.insert(f.path.to_lowercase()) {
            return Err(format!("{} is listed twice", f.path));
        }
    }
    if seen.iter().any(|path| {
        path.match_indices('/')
            .any(|(i, _)| seen.contains(&path[..i]))
    }) {
        return Err("a staged file is also used as a directory".into());
    }
    if s.files
        .iter()
        .try_fold(0_i64, |sum, f| sum.checked_add(f.size as i64))
        .is_none()
    {
        return Err("its total size is too large".into());
    }
    Ok(())
}

/// Convert the P13 staging path to its checkpoint-relative name.
fn checkpoint_path<'a>(id: &str, path: &'a str) -> Option<&'a str> {
    let (prefix, path) = path.strip_prefix("checkpoints/")?.split_once('/')?;
    (prefix == id).then_some(path)
}

pub(crate) fn published_prefix(row: &CheckpointRow) -> String {
    format!(
        "orgs/{}/runs/{}/checkpoints/{}/_committed/",
        row.storage_org,
        RunId::from_uuid(row.run_id),
        CheckpointId::from_uuid(row.id)
    )
}

impl CheckpointService {
    pub(crate) fn new(
        db: Db,
        store: Arc<ArtifactStore>,
        secrets: Secrets,
        gateway: &Arc<Gateway>,
        config: CheckpointsConfig,
    ) -> Self {
        Self {
            db,
            store,
            secrets,
            seams: OnceCell::new(),
            commands: CommandSender::new(gateway, KINDS),
            config,
        }
    }

    /// The database.
    pub fn db(&self) -> &Db {
        &self.db
    }

    /// The settings.
    pub fn config(&self) -> &CheckpointsConfig {
        &self.config
    }

    pub(crate) async fn org_store(&self, org: &str) -> Result<Store, JobsError> {
        self.store
            .org_store(org)
            .await
            .map_err(|e| seam("storage", e))
    }

    /// Seams that carry only the ticket key's secret store (tickets read nothing else).
    async fn ticket_seams(&self) -> Result<&Seams, JobsError> {
        self.seams
            .get_or_try_init(|| async {
                let secrets: Arc<dyn SecretStore> = match &self.secrets {
                    Secrets::Given(s) => s.clone(),
                    Secrets::Keychain {
                        service,
                        dir,
                        backend,
                    } => {
                        let dir = dir.as_ref().map_err(|e| seam("secrets", e))?;
                        Arc::new(
                            crate::modules::keychain::KeychainStore::open(service, dir, *backend)
                                .await,
                        )
                    }
                };
                Seams::production(crate::config::Mode::Solo, "")
                    .secrets_arc(secrets)
                    .build(crate::config::Mode::Solo)
                    .map_err(|e| seam("secrets", e))
            })
            .await
    }

    /// Reads one checkpoint.
    pub async fn find(&self, id: Uuid) -> Result<Option<CheckpointRow>, JobsError> {
        Ok(sqlx::query_as::<_, CheckpointRow>(concat!(
            "SELECT ",
            ckpt_cols!(),
            " FROM checkpoints WHERE id = $1"
        ))
        .bind(id)
        .fetch_optional(self.db.pool())
        .await?)
    }

    /// A checkpoint's files.
    pub async fn files(&self, id: Uuid) -> Result<Vec<FileRow>, JobsError> {
        Ok(sqlx::query_as::<_, FileRow>(
            "SELECT path, role, object_key, staging_key, sha256, size_bytes, storage_checksum \
             FROM checkpoint_files WHERE checkpoint_id = $1 ORDER BY path",
        )
        .bind(id)
        .fetch_all(self.db.pool())
        .await?)
    }

    // ---- staging ----

    /// A relayed `CheckpointStaged` from `node`. Creates the row (WRITING, or CORRUPT when the
    /// attempt is fenced off or the file list is unusable) and sends upload tickets. A repeat
    /// changes nothing, but sends tickets again if none were sent yet.
    pub async fn on_staged(
        &self,
        node: Uuid,
        at: &AttemptRef,
        s: &CheckpointStaged,
    ) -> Result<(), JobsError> {
        let (Ok(ckpt), Ok(attempt)) = (
            s.checkpoint_id.parse::<CheckpointId>(),
            at.attempt_id.parse::<AttemptId>(),
        ) else {
            tracing::warn!(checkpoint = %s.checkpoint_id, attempt = %at.attempt_id, "staged checkpoint with unreadable ids; ignored");
            return Ok(());
        };
        let (ckpt, attempt) = (ckpt.as_uuid(), attempt.as_uuid());
        let Some((org, job, run)) = self.attempt_owner(attempt).await? else {
            tracing::warn!(attempt = %at.attempt_id, "staged checkpoint for an unknown attempt; ignored");
            return Ok(());
        };
        if at.job_id.parse::<JobId>().map(|id| id.as_uuid()).ok() != Some(job) {
            return Ok(());
        }
        let store_org = storage_org(org);
        let store = self.org_store(&store_org).await?;
        let prefix = store
            .keys()
            .checkpoint_staging(
                &RunId::from_uuid(run).to_string(),
                &CheckpointId::from_uuid(ckpt).to_string(),
                &AttemptId::from_uuid(attempt).to_string(),
            )
            .map_err(storage)?;
        let mut problem = check_files(s).err();
        let id_text = CheckpointId::from_uuid(ckpt).to_string();
        let mut keys = Vec::with_capacity(s.files.len());
        for f in &s.files {
            match checkpoint_path(&id_text, &f.path)
                .and_then(|path| store.keys().join(&prefix, path).ok().map(|key| (path, key)))
            {
                Some((path, key)) => keys.push((path, key)),
                None => {
                    problem
                        .get_or_insert_with(|| format!("{} is not a safe relative path", f.path));
                    keys.push(("", String::new()));
                }
            }
        }
        let kind = kind_name(s.kind);
        if kind.is_none() {
            problem.get_or_insert_with(|| "its kind is not set".to_owned());
        }
        let mut tx = self.db.begin().await?;
        let Some(job_row) = JobTransitions::lock(&mut tx, org, job).await? else {
            return Ok(());
        };
        let Some(att) = JobTransitions::lock_attempt(&mut tx, org, attempt).await? else {
            return Ok(());
        };
        let epoch = i64::try_from(at.fencing_epoch).unwrap_or(i64::MAX);
        if !launched_on(&mut tx, node, attempt, epoch).await? {
            tracing::warn!(node = %node, attempt = %at.attempt_id, epoch, "a node staged a checkpoint for an attempt it was not given; ignored");
            return Ok(());
        }
        if let Some(existing) = lock_row(&mut tx, ckpt).await? {
            tx.commit().await.map_err(DbError::from)?;
            if existing.attempt_id == attempt
                && existing.state() == CheckpointState::Writing
                && existing.upload_command_id.is_none()
            {
                self.send_tickets_or_later(&existing).await;
            }
            return Ok(());
        }
        if epoch != att.epoch || att.epoch != job_row.epoch {
            problem = Some(format!(
                "it comes from a replaced attempt (epoch {epoch}, current {})",
                job_row.epoch
            ));
        } else if is_cancelled_or_over(&job_row.state) {
            problem = Some(format!("the job is {}", job_row.state));
        }
        let total: i64 = s
            .files
            .iter()
            .map(|f| f.size as i64)
            .fold(0, i64::saturating_add);
        let manifest = s.files.iter().position(|f| f.role == "manifest");
        let metrics: serde_json::Map<String, Value> = s
            .metrics_at_step
            .iter()
            .filter(|(name, v)| v.is_finite() && !name.contains('\0'))
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        let early: Option<(Vec<u8>, OffsetDateTime)> = sqlx::query_as(
            "DELETE FROM checkpoint_early_commits WHERE checkpoint_id = $1 AND attempt_id = $2 \
               AND epoch = $3 AND node_id = $4 RETURNING digest, requested_at",
        )
        .bind(ckpt)
        .bind(attempt)
        .bind(epoch)
        .bind(node)
        .fetch_optional(&mut *tx)
        .await?;
        let digest = sha_bytes(&s.manifest_sha256);
        if early
            .as_ref()
            .is_some_and(|(d, _)| Some(d) != digest.as_ref())
        {
            problem.get_or_insert_with(|| "the manifest changed after staging".to_owned());
        }
        let Some(row) = sqlx::query_as::<_, CheckpointRow>(concat!(
            "INSERT INTO checkpoints (id, org_id, storage_org, run_id, job_id, attempt_id, \
               attempt_epoch, global_step, policy_version, kind, layout, is_final, state, \
               manifest_key, manifest_sha256, total_bytes, file_count, metrics_at_save, node_id, commit_requested_at, \
               request_ids) \
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,'WRITING',$13,$14,$15,$16,$17,$18,$19,$20) \
             ON CONFLICT (id) DO NOTHING RETURNING ",
            ckpt_cols!()
        ))
        .bind(ckpt)
        .bind(org)
        .bind(&store_org)
        .bind(run)
        .bind(job)
        .bind(attempt)
        .bind(epoch)
        .bind(i64::try_from(s.step).unwrap_or(i64::MAX))
        .bind(i64::try_from(s.policy_version).ok()
            .filter(|version| s.policy_version_present || *version != 0))
        .bind(kind.unwrap_or("full_resume"))
        .bind(s.format.replace('\0', ""))
        .bind(s.is_final)
        .bind(
            manifest
                .and_then(|i| keys.get(i).map(|(_, key)| key.clone()))
                .filter(|k| !k.is_empty()),
        )
        .bind(digest)
        .bind(total)
        .bind(i32::try_from(s.files.len()).unwrap_or(i32::MAX))
        .bind(Value::Object(metrics))
        .bind(node)
        .bind(early.map(|(_, requested)| requested))
        .bind(
            s.request_ids
                .iter()
                .take(64)
                .map(|r| r.replace('\0', ""))
                .collect::<Vec<_>>(),
        )
        .fetch_optional(&mut *tx)
        .await? else {
            return Ok(());
        };
        if problem.is_none() {
            for (f, (path, key)) in s.files.iter().zip(&keys) {
                sqlx::query(
                    "INSERT INTO checkpoint_files (checkpoint_id, org_id, path, role, object_key, \
                       staging_key, sha256, size_bytes) VALUES ($1,$2,$3,$4,$5,$5,$6,$7)",
                )
                .bind(ckpt)
                .bind(org)
                .bind(path)
                .bind(&f.role)
                .bind(key)
                .bind(sha_bytes(&f.sha256).unwrap_or_default())
                .bind(f.size as i64)
                .execute(&mut *tx)
                .await?;
            }
        }
        event(&mut tx, &row, Checkpoint::CREATED_EVENT, 0).await?;
        let row = match &problem {
            Some(why) => {
                mark_corrupt(&mut tx, &row, &format!("checkpoint can't be used: {why}")).await?
            }
            None => row,
        };
        tx.commit().await.map_err(DbError::from)?;
        if problem.is_none() {
            self.send_tickets_or_later(&row).await;
        }
        Ok(())
    }

    /// Sends tickets now; on failure the tick sends them (the row is already saved, and the
    /// node's later CONTROL messages must not wait behind a storage problem).
    async fn send_tickets_or_later(&self, row: &CheckpointRow) {
        if let Err(e) = self.send_tickets(row).await {
            tracing::warn!(code = e.code(), error = %e, checkpoint = %CheckpointId::from_uuid(row.id), "upload tickets not sent yet; trying again later");
        }
    }

    /// The org, job and run of an attempt, if it is a run's attempt.
    async fn attempt_owner(&self, attempt: Uuid) -> Result<Option<(Uuid, Uuid, Uuid)>, JobsError> {
        Ok(sqlx::query_as::<_, (Uuid, Uuid, Uuid)>(
            "SELECT a.org_id, j.id, j.run_id FROM job_attempts a \
             JOIN jobs j ON j.id = a.job_id AND j.org_id = a.org_id \
             WHERE a.id = $1 AND j.run_id IS NOT NULL",
        )
        .bind(attempt)
        .fetch_optional(self.db.pool())
        .await?)
    }

    /// Issues a PUT ticket for every staging file and sends them in one `UploadArtifacts`.
    pub(crate) async fn send_tickets(&self, row: &CheckpointRow) -> Result<(), JobsError> {
        let Some(node) = row.node_id else {
            return Ok(());
        };
        let claimed = sqlx::query(
            "UPDATE checkpoints SET tickets_checked_at = now() WHERE id = $1
             AND state IN ('WRITING','UPLOADED','VERIFYING')
             AND (tickets_checked_at IS NULL OR tickets_checked_at < now() - interval '5 seconds')",
        )
        .bind(row.id)
        .execute(self.db.pool())
        .await?;
        if claimed.rows_affected() == 0 {
            return Ok(());
        }
        let files = self.files(row.id).await?;
        let seams = self.ticket_seams().await?;
        let mut principal = Principal::local_owner();
        principal.id = "checkpoints".to_owned();
        principal.org = Some(row.storage_org.clone());
        let ctx = RequestContext::new(
            principal,
            &RequestMeta {
                trace_id: String::new(),
                request_id: String::new(),
            },
        );
        let mut items = Vec::with_capacity(files.len());
        let mut expires: Option<OffsetDateTime> = None;
        for f in &files {
            let size = u64::try_from(f.size_bytes).unwrap_or(0);
            let t = self
                .store
                .agent_ticket(
                    seams,
                    &ctx,
                    f.staging_key.as_deref().unwrap_or(&f.object_key),
                    TicketMethod::Put,
                    size,
                )
                .await
                .map_err(|e| seam("tickets", e))?;
            expires = Some(expires.map_or(t.expires_at, |e| e.min(t.expires_at)));
            items.push(UploadItem {
                local_path: if f.staging_key.is_some() {
                    format!(
                        "checkpoints/{}/{path}",
                        CheckpointId::from_uuid(row.id),
                        path = f.path
                    )
                } else {
                    f.path.clone()
                },
                url: t.url,
                sha256: hex(&f.sha256),
                size,
                expires_at: Some(prost_types::Timestamp {
                    seconds: t.expires_at.unix_timestamp(),
                    nanos: 0,
                }),
            });
        }
        let attempt = AttemptId::from_uuid(row.attempt_id);
        let epoch = u64::try_from(row.attempt_epoch).unwrap_or(0);
        let upload = UploadArtifacts {
            attempt: Some(AttemptRef {
                job_id: JobId::from_uuid(row.job_id).to_string(),
                attempt_id: attempt.to_string(),
                fencing_epoch: epoch,
            }),
            checkpoint_id: CheckpointId::from_uuid(row.id).to_string(),
            items,
            retained_rollout_archive: false,
        };
        let kind = Kind::UploadArtifacts(upload);
        if envelope_len(&Command {
            command_id: Uuid::nil().to_string(),
            kind: Some(kind.clone()),
        }) > crate::grpc::MAX_MESSAGE_BYTES
        {
            let mut tx = self.db.begin().await?;
            lock_run(&mut tx, row.run_id).await?;
            if let Some(locked) = lock_row(&mut tx, row.id).await? {
                if locked.is_open() && locked.state_version == row.state_version {
                    mark_corrupt(
                        &mut tx,
                        &locked,
                        "its upload tickets exceed the command size limit",
                    )
                    .await?;
                }
            }
            tx.commit().await.map_err(DbError::from)?;
            return Ok(());
        }
        let sent = self
            .commands
            .send(
                NodeId::from_uuid(node),
                NewCommand::new(kind)
                    .attempt(attempt, epoch)
                    .deadline(crate::modules::artifacts::TICKET_TTL),
            )
            .await
            .map_err(|e| seam("commands", e))?;
        sqlx::query(
            "UPDATE checkpoints SET upload_command_id = $2, tickets_expire_at = $3 \
             WHERE id = $1 AND state IN ('WRITING','UPLOADED','VERIFYING')",
        )
        .bind(row.id)
        .bind(sent.id)
        .bind(expires)
        .execute(self.db.pool())
        .await?;
        Ok(())
    }

    // ---- commit ----

    /// Persists a relayed commit request for the publisher. The inbox can advance before I/O.
    pub async fn on_commit_request(
        &self,
        node: Uuid,
        at: &AttemptRef,
        c: &CheckpointCommitRequest,
    ) -> Result<(), JobsError> {
        let (Ok(ckpt), Ok(attempt), Ok(job), Ok(epoch)) = (
            c.checkpoint_id.parse::<CheckpointId>(),
            at.attempt_id.parse::<AttemptId>(),
            at.job_id.parse::<JobId>(),
            i64::try_from(at.fencing_epoch),
        ) else {
            return Ok(());
        };
        let (ckpt, attempt, job) = (ckpt.as_uuid(), attempt.as_uuid(), job.as_uuid());
        let Some((org, owner_job, run)) = self.attempt_owner(attempt).await? else {
            return Ok(());
        };
        if owner_job != job {
            return Ok(());
        }
        let mut tx = self.db.begin().await?;
        let Some(job) = JobTransitions::lock(&mut tx, org, job).await? else {
            return Ok(());
        };
        if !launched_on(&mut tx, node, attempt, epoch).await? {
            return Ok(());
        }
        lock_run(&mut tx, run).await?;
        let digest = sha_bytes(&c.manifest_sha256);
        let Some(row) = lock_row(&mut tx, ckpt).await? else {
            if let Some(digest) =
                digest.filter(|_| epoch == job.epoch && !is_cancelled_or_over(&job.state))
            {
                sqlx::query(
                    "INSERT INTO checkpoint_early_commits (checkpoint_id, attempt_id, epoch, node_id, digest)
                     VALUES ($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING",
                )
                .bind(ckpt).bind(attempt).bind(epoch).bind(node).bind(digest)
                .execute(&mut *tx).await?;
                tx.commit().await.map_err(DbError::from)?;
            }
            return Ok(());
        };
        if !row.is_open()
            || row.node_id != Some(node)
            || row.attempt_id != attempt
            || row.attempt_epoch != epoch
            || row.job_id != job.id
        {
            return Ok(());
        }
        if let Some(why) = fence(&job, &row) {
            mark_corrupt(&mut tx, &row, &format!("rejected: {why}")).await?;
        } else if row.commit_requested_at.is_none() {
            if row.manifest_sha256 != digest {
                mark_corrupt(&mut tx, &row, "the manifest changed after staging").await?;
            } else {
                sqlx::query("UPDATE checkpoints SET commit_requested_at = now() WHERE id = $1")
                    .bind(row.id)
                    .execute(&mut *tx)
                    .await?;
            }
        }
        tx.commit().await.map_err(DbError::from)?;
        Ok(())
    }

    /// Commits the checkpoint if its commit was requested and every file is stored and
    /// matches (`manifest_head`). Returns the state afterwards. A file not stored yet leaves
    /// it open until the staging TTL; anything else wrong makes it CORRUPT.
    pub async fn try_commit(&self, id: Uuid) -> Result<Option<CheckpointState>, JobsError> {
        let Some(row) = self.find(id).await? else {
            return Ok(None);
        };
        if !row.is_open() || row.commit_requested_at.is_none() {
            return Ok(Some(row.state()));
        }
        let files = self.files(id).await?;
        let mut tx = self.db.begin().await?;
        // One publisher per checkpoint. The cleanup pass uses the same lock before deleting
        // candidate objects from an interrupted commit.
        let publishing: bool =
            sqlx::query_scalar("SELECT pg_try_advisory_xact_lock(hashtextextended($1::text, 23))")
                .bind(id.to_string())
                .fetch_one(&mut *tx)
                .await?;
        if !publishing {
            return Ok(Some(row.state()));
        }
        let current: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM checkpoints WHERE id = $1 AND state_version = $2
             AND state IN ('WRITING','UPLOADED','VERIFYING'))",
        )
        .bind(id)
        .bind(row.state_version)
        .fetch_one(&mut *tx)
        .await?;
        if !current {
            return Ok(None);
        }
        let engine = engine_for(&mut *tx, row.run_id).await?;
        let checked = self.head_check(&row, &files, engine.as_ref()).await?;
        let hf_files = if matches!(checked, Head::Ok(_))
            && matches!(row.layout.as_str(), "hf-trainer-v1" | "mlx-sft-v1")
            && row.kind != "weights_only"
        {
            let store = self.org_store(&row.storage_org).await?;
            Some(
                self.resume_files(&mut tx, &store, &row, &files, engine.as_ref())
                    .await?,
            )
        } else {
            None
        };
        let checked = if matches!(checked, Head::Ok(_))
            && hf_files.as_ref().is_none_or(Vec::is_empty)
            && sqlx::query_scalar::<_, bool>(
                "SELECT EXISTS(SELECT FROM trainer_gangs WHERE attempt_id=$1)",
            )
            .bind(row.attempt_id)
            .fetch_one(&mut *tx)
            .await?
        {
            Head::Bad(
                "The distributed checkpoint is incomplete or does not match this training group."
                    .into(),
            )
        } else {
            checked
        };
        let Some(job) = lock_job(&mut tx, row.job_id).await? else {
            return Ok(None);
        };
        lock_run(&mut tx, row.run_id).await?;
        let Some(locked) = lock_row(&mut tx, id).await? else {
            return Ok(None);
        };
        if locked.state_version != row.state_version || !locked.is_open() {
            return Ok(Some(locked.state()));
        }
        if let Some(why) = fence(&job, &locked) {
            let done = mark_corrupt(&mut tx, &locked, &format!("rejected: {why}")).await?;
            tx.commit().await.map_err(DbError::from)?;
            return Ok(Some(done.state()));
        }
        let checked = match checked {
            Head::Waiting(missing) => {
                let age = OffsetDateTime::now_utc() - locked.created_at;
                if age.whole_seconds() < self.config.staging_ttl_seconds as i64 {
                    return Ok(Some(locked.state()));
                }
                let why = format!("files never arrived in storage: {}", missing.join(", "));
                let done = mark_corrupt(&mut tx, &locked, &why).await?;
                tx.commit().await.map_err(DbError::from)?;
                return Ok(Some(done.state()));
            }
            Head::Bad(why) => {
                let done = mark_corrupt(&mut tx, &locked, &why).await?;
                tx.commit().await.map_err(DbError::from)?;
                return Ok(Some(done.state()));
            }
            Head::Ok(objects) => objects,
        };
        let mut row = locked;
        if row.is_final {
            let previous: Option<(i64, i64, OffsetDateTime, Uuid)> = sqlx::query_as(
                "SELECT attempt_epoch, global_step, created_at, id FROM checkpoints
                 WHERE run_id = $1 AND is_final AND state = 'COMMITTED'",
            )
            .bind(row.run_id)
            .fetch_optional(&mut *tx)
            .await?;
            if previous.is_some_and(|prior| {
                prior > (row.attempt_epoch, row.global_step, row.created_at, row.id)
            }) {
                // The bytes can still be used as an intermediate checkpoint.
                sqlx::query("UPDATE checkpoints SET is_final = false WHERE id = $1")
                    .bind(id)
                    .execute(&mut *tx)
                    .await?;
                row.is_final = false;
            } else if let Some((_, _, _, prior)) = previous {
                sqlx::query("UPDATE checkpoints SET is_final = false WHERE id = $1")
                    .bind(prior)
                    .execute(&mut *tx)
                    .await?;
            }
        }
        for ev in [
            CheckpointEvent::Upload,
            CheckpointEvent::RequestCommit,
            CheckpointEvent::Commit,
        ] {
            if Checkpoint::can_transition(row.state(), ev).is_ok() {
                row = step(&mut tx, &row, ev).await?;
            }
        }
        let mut manifest_key = None;
        for (file, key, etag) in checked {
            sqlx::query(
                "UPDATE checkpoint_files SET object_key = $3, storage_checksum = $4,
                 staging_key = COALESCE(staging_key, $5), path = $6
                 WHERE checkpoint_id = $1 AND path = $2",
            )
            .bind(id)
            .bind(&file.path)
            .bind(&key)
            .bind(etag)
            .bind(&file.object_key)
            .bind(file_path(row.id, &file))
            .execute(&mut *tx)
            .await?;
            if file.role == "manifest" {
                manifest_key = Some(key);
            }
        }
        sqlx::query(
            "UPDATE checkpoints SET verification_level = 'manifest_head', committed_at = now(),
               verified_at = now(), manifest_key = $2, hf_resume_files = $3 WHERE id = $1",
        )
        .bind(id)
        .bind(manifest_key)
        .bind(hf_files)
        .execute(&mut *tx)
        .await?;
        super::cleanup::queue_staging(&mut tx, &row).await?;
        if row.is_final {
            sqlx::query("UPDATE runs SET final_checkpoint_id = $2 WHERE id = $1")
                .bind(row.run_id)
                .bind(id)
                .execute(&mut *tx)
                .await?;
        }
        sqlx::query(
            "UPDATE runs r SET latest_committed_checkpoint_id = $2 WHERE r.id = $1 AND \
               (r.latest_committed_checkpoint_id IS NULL OR \
                (SELECT c.global_step FROM checkpoints c WHERE c.id = r.latest_committed_checkpoint_id) < $3)",
        )
        .bind(row.run_id)
        .bind(id)
        .bind(row.global_step)
        .execute(&mut *tx)
        .await?;
        tx.commit().await.map_err(DbError::from)?;
        Ok(Some(CheckpointState::Committed))
    }

    /// Checks the manifest and uploads verified copies to keys that have no PUT tickets.
    async fn head_check(
        &self,
        row: &CheckpointRow,
        files: &[FileRow],
        engine: Option<&Engine>,
    ) -> Result<Head, JobsError> {
        let store = self.org_store(&row.storage_org).await?;
        let mut missing = Vec::new();
        for f in files {
            let source = f.staging_key.as_deref().unwrap_or(&f.object_key);
            match store.head(source).await {
                Ok(info) if info.size == f.size_bytes as u64 => {}
                Ok(info) => {
                    return Ok(Head::Bad(format!(
                        "{} is {} bytes in storage, {} expected",
                        f.path, info.size, f.size_bytes
                    )))
                }
                Err(StorageError::NotFound { .. }) => missing.push(f.path.clone()),
                Err(e) => return Err(storage(e)),
            }
        }
        if !missing.is_empty() {
            return Ok(Head::Waiting(missing));
        }
        let Some(manifest) = files.iter().find(|f| f.role == "manifest") else {
            return Ok(Head::Bad("it has no manifest file".into()));
        };
        if manifest.size_bytes as u64 > MAX_MANIFEST_BYTES {
            return Ok(Head::Bad("its manifest is too large".into()));
        }
        let source = manifest
            .staging_key
            .as_deref()
            .unwrap_or(&manifest.object_key);
        let bytes = match store.get(source).await {
            Ok(bytes) => bytes,
            Err(StorageError::NotFound { .. }) => {
                return Ok(Head::Waiting(vec![manifest.path.clone()]))
            }
            Err(e) => return Err(storage(e)),
        };
        if Some(mrl_storage::sha256_hex(&bytes)) != row.manifest_sha256.as_deref().map(hex) {
            return Ok(Head::Bad(
                "the stored manifest does not match its digest".into(),
            ));
        }
        if let Some(why) = manifest_problem(row, files, &bytes, engine) {
            return Ok(Head::Bad(why));
        }

        let scratch = self.store.scratch_dir().map_err(|e| seam("storage", e))?;
        let mut objects = Vec::with_capacity(files.len());
        for f in files {
            let key = published_key(&store, row, f)?;
            if f.role == "manifest" {
                store.put(&key, bytes.clone()).await.map_err(storage)?;
            } else {
                let source = f.staging_key.as_deref().unwrap_or(&f.object_key);
                let tmp = scratch.path().join("file");
                let expected = hex(&f.sha256);
                let transfer = match store
                    .download_file(source, &tmp, Some(&expected), TransferOptions::default())
                    .await
                {
                    Ok(outcome) => outcome,
                    Err(StorageError::ChecksumMismatch { .. }) => {
                        return Ok(Head::Bad(format!(
                            "{} does not hash to its staged sha256",
                            f.path
                        )));
                    }
                    Err(StorageError::NotFound { .. }) => {
                        return Ok(Head::Waiting(vec![f.path.clone()]))
                    }
                    Err(e) => return Err(storage(e)),
                };
                if transfer.size != f.size_bytes as u64 {
                    return Ok(Head::Bad(format!("{} changed size after staging", f.path)));
                }
                crate::modules::uploads::store_file(&store, &tmp, &key, transfer.size)
                    .await
                    .map_err(|e| seam("storage", e))?;
                tokio::fs::remove_file(&tmp)
                    .await
                    .map_err(|e| seam("storage", e))?;
            }
            let etag = store.head(&key).await.map_err(storage)?.etag;
            objects.push((f.clone(), key, etag));
        }
        Ok(Head::Ok(objects))
    }

    // ---- corruption ----

    /// Marks the checkpoint CORRUPT (if it isn't already, or tombstoned) and points the run
    /// back at its previous COMMITTED checkpoint. Returns the state afterwards.
    pub async fn corrupt(&self, id: Uuid, why: &str) -> Result<CheckpointState, JobsError> {
        let Some(row) = self.find(id).await? else {
            return Ok(CheckpointState::Corrupt);
        };
        let mut tx = self.db.begin().await?;
        lock_run(&mut tx, row.run_id).await?;
        let Some(row) = lock_row(&mut tx, id).await? else {
            return Ok(CheckpointState::Corrupt);
        };
        if Checkpoint::can_transition(row.state(), CheckpointEvent::MarkCorrupt).is_err() {
            return Ok(row.state());
        }
        mark_corrupt(&mut tx, &row, why).await?;
        tx.commit().await.map_err(DbError::from)?;
        Ok(CheckpointState::Corrupt)
    }

    // ---- full verification ----

    /// Reads and hashes every current file. The caller must recheck the snapshot before applying
    /// the result, since stripping or deletion may have changed the file set during the read.
    pub(crate) async fn check_hashes(
        &self,
        row: &CheckpointRow,
    ) -> Result<Option<String>, JobsError> {
        let store = self.org_store(&row.storage_org).await?;
        let files = self.files(row.id).await?;
        if files.is_empty() {
            return Ok(Some("the checkpoint files".into()));
        }
        for f in files {
            let actual = match store.sha256(&f.object_key).await {
                Ok(s) => s,
                Err(StorageError::NotFound { .. }) => return Ok(Some(f.path)),
                Err(e) => return Err(storage(e)),
            };
            if actual != hex(&f.sha256) {
                return Ok(Some(f.path));
            }
        }
        Ok(None)
    }

    /// Applies a hash check against the locked current version. The caller owns the transaction.
    pub(crate) async fn record_verification(
        tx: &mut Tx,
        row: &CheckpointRow,
        bad_file: Option<&str>,
    ) -> Result<CheckpointRow, JobsError> {
        let locked = lock_row(tx, row.id)
            .await?
            .ok_or_else(|| JobsError::not_found("checkpoint"))?;
        if !same_committed_files(&locked, row) {
            return Err(JobsError::changed("checkpoint"));
        }
        if let Some(path) = bad_file {
            return mark_corrupt(
                tx,
                &locked,
                &format!("{path} is missing or does not hash to its recorded sha256"),
            )
            .await;
        }
        Ok(sqlx::query_as::<_, CheckpointRow>(concat!(
            "UPDATE checkpoints SET verification_level = 'full_rehash', verified_at = now() WHERE id = $1 RETURNING ",
            ckpt_cols!(),
        )).bind(row.id).fetch_one(&mut **tx).await?)
    }

    /// Re-reads every committed file. A mismatch marks the checkpoint CORRUPT (MRL-STORE-011).
    pub async fn rehash(&self, id: Uuid) -> Result<CheckpointRow, JobsError> {
        let row = self.committed(id).await?;
        let bad = self.check_hashes(&row).await?;
        let mut tx = self.db.begin().await?;
        lock_run(&mut tx, row.run_id).await?;
        let result = Self::record_verification(&mut tx, &row, bad.as_deref()).await?;
        system_audit(&mut tx, &self.db, &row, "checkpoints.verify").await?;
        tx.commit().await.map_err(DbError::from)?;
        match bad {
            Some(path) => Err(mismatch(&path)),
            None => Ok(result),
        }
    }

    /// Verifies the current COMMITTED checkpoint before promotion or export.
    pub async fn require_full_verification(&self, id: Uuid) -> Result<CheckpointRow, JobsError> {
        let row = self.committed(id).await?;
        if row.verification_level.as_deref() == Some("full_rehash") && self.unchanged(&row).await? {
            let current = self.committed(id).await?;
            if same_committed_files(&current, &row) {
                return Ok(current);
            }
        }
        self.rehash(id).await
    }

    pub(crate) async fn committed(&self, id: Uuid) -> Result<CheckpointRow, JobsError> {
        match self.find(id).await? {
            Some(r) if r.state() == CheckpointState::Committed => Ok(r),
            Some(r) => Err(JobsError::domain(
                super::codes::NOT_COMMITTED,
                axum::http::StatusCode::CONFLICT,
                format!("This checkpoint is {}, not COMMITTED.", r.state),
            )),
            None => Err(JobsError::not_found("checkpoint")),
        }
    }

    /// True if every object still has the size and entity tag it had at commit.
    async fn unchanged(&self, row: &CheckpointRow) -> Result<bool, JobsError> {
        let store = self.org_store(&row.storage_org).await?;
        let files = self.files(row.id).await?;
        if files.is_empty() {
            return Ok(false);
        }
        for f in files {
            match store.head(&f.object_key).await {
                Ok(i) if i.size == f.size_bytes as u64 => {
                    if f.staging_key.as_deref() == Some(f.object_key.as_str())
                        || f.staging_key.is_none()
                        || f.storage_checksum.is_none()
                        || i.etag != f.storage_checksum
                    {
                        match store.sha256(&f.object_key).await {
                            Ok(hash) if hash == hex(&f.sha256) => {}
                            Ok(_) | Err(StorageError::NotFound { .. }) => return Ok(false),
                            Err(e) => return Err(storage(e)),
                        }
                    }
                }
                Ok(_) | Err(StorageError::NotFound { .. }) => return Ok(false),
                Err(e) => return Err(storage(e)),
            }
        }
        Ok(true)
    }

    // ---- resume ----

    pub(crate) async fn latest_resumable<'e>(
        executor: impl sqlx::PgExecutor<'e>,
        run: Uuid,
    ) -> Result<Option<Uuid>, JobsError> {
        Ok(sqlx::query_scalar(concat!(
            "SELECT c.id FROM runs r JOIN checkpoints c ON c.run_id = r.id AND c.org_id = r.org_id
             WHERE r.id = $1 AND ",
            resumable!(),
            " ORDER BY (c.id = r.latest_committed_checkpoint_id) DESC NULLS LAST,
                 c.global_step DESC, c.committed_at DESC, c.id DESC LIMIT 1",
        ))
        .bind(run)
        .fetch_optional(executor)
        .await?)
    }

    pub(crate) async fn require_known_precision(&self, checkpoint: Uuid) -> Result<(), JobsError> {
        let unknown: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT FROM checkpoints c JOIN trainer_gangs g ON g.attempt_id=c.attempt_id
             WHERE c.id=$1 AND g.effective_precision IS NULL)",
        )
        .bind(checkpoint)
        .fetch_one(self.db.pool())
        .await?;
        if unknown {
            return Err(JobsError::domain(
                crate::modules::submission::codes::RESUME_INCOMPATIBLE,
                axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                "This checkpoint's training precision is unknown. Choose another checkpoint to resume or consolidate these weights for a new run.",
            ));
        }
        Ok(())
    }

    /// The checkpoint a new attempt of `run` resumes from: the latest safe COMMITTED one whose
    /// objects are unchanged since commit. A changed or missing one becomes CORRUPT and the
    /// previous COMMITTED one is tried.
    pub async fn resume_point(&self, run: Uuid) -> Result<Option<Uuid>, JobsError> {
        loop {
            let Some(id) = Self::latest_resumable(self.db.pool(), run).await? else {
                return Ok(None);
            };
            let Some(row) = self.find(id).await? else {
                return Ok(None);
            };
            if row.state() != CheckpointState::Committed {
                continue;
            }
            let unchanged = self.unchanged(&row).await?;
            let mut tx = self.db.begin().await?;
            lock_run(&mut tx, run).await?;
            let Some(current) = lock_row(&mut tx, id).await? else {
                continue;
            };
            if Self::latest_resumable(&mut *tx, run).await? != Some(id)
                || !same_committed_files(&current, &row)
            {
                continue;
            }
            if unchanged {
                tx.commit().await.map_err(DbError::from)?;
                return Ok(Some(id));
            }
            mark_corrupt(
                &mut tx,
                &current,
                "its files changed or went missing after commit",
            )
            .await?;
            tx.commit().await.map_err(DbError::from)?;
        }
    }

    // ---- emergency checkpoints ----

    /// Asks the job's running attempt to checkpoint now and keep training (server → agent
    /// `CheckpointAttempt` → worker). Waits until a checkpoint staged after the request is
    /// COMMITTED, the agent refuses, or `deadline` passes.
    pub async fn emergency_checkpoint(
        &self,
        job: Uuid,
        reason: &str,
        deadline: Duration,
    ) -> Result<EmergencyOutcome, JobsError> {
        let since = OffsetDateTime::now_utc();
        let end = tokio::time::Instant::now() + deadline;
        let Some((sent, attempt, epoch, request)) =
            self.request_checkpoint(job, reason, deadline).await?
        else {
            return Ok(EmergencyOutcome::Refused(
                "the job has no running attempt".into(),
            ));
        };
        loop {
            if tokio::time::Instant::now() >= end {
                return Ok(EmergencyOutcome::TimedOut);
            }
            // Its own checkpoint (the request id came back with it, INT-1); a worker that
            // does not echo ids: any checkpoint staged after the request.
            let done: Option<Uuid> = sqlx::query_scalar(
                "SELECT id FROM checkpoints WHERE job_id = $1 AND state = 'COMMITTED' \
                   AND attempt_id = $3 AND attempt_epoch = $4 \
                   AND ($5 = ANY(request_ids) OR (request_ids = '{}' AND created_at >= $2)) \
                 ORDER BY ($5 = ANY(request_ids)) DESC, global_step DESC LIMIT 1",
            )
            .bind(job)
            .bind(since)
            .bind(attempt)
            .bind(epoch)
            .bind(&request)
            .fetch_optional(self.db.pool())
            .await?;
            if let Some(id) = done {
                return Ok(EmergencyOutcome::Committed(id));
            }
            let status = self
                .commands
                .status(sent)
                .await
                .map_err(|e| seam("commands", e))?;
            if let Some(s) = status {
                let refused = s.result.as_ref().is_some_and(|r| r["accepted"] == false);
                if refused || matches!(s.state.as_str(), "FAILED" | "EXPIRED" | "SUPERSEDED") {
                    let why = s
                        .result
                        .as_ref()
                        .and_then(|r| r["failure"]["message"].as_str())
                        .unwrap_or("the agent did not take the request")
                        .to_owned();
                    return Ok(EmergencyOutcome::Refused(why));
                }
            }
            tokio::time::sleep_until(
                end.min(tokio::time::Instant::now() + Duration::from_millis(250)),
            )
            .await;
        }
    }

    /// Sends `CheckpointAttempt` to the node running the job's current attempt. `None` when
    /// no attempt of the job is running.
    async fn request_checkpoint(
        &self,
        job: Uuid,
        reason: &str,
        deadline: Duration,
    ) -> Result<Option<(Uuid, Uuid, i64, String)>, JobsError> {
        let target: Option<(Uuid, i64, Uuid)> = sqlx::query_as(
            "SELECT a.id, a.epoch, c.node_id FROM jobs j \
             JOIN job_attempts a ON a.id = j.current_attempt_id AND a.epoch = j.epoch \
               AND a.state = 'RUNNING' \
             JOIN agent_commands c ON c.attempt_id = a.id AND c.epoch = a.epoch \
               AND c.kind = 'LaunchAttempt' AND c.state IN ('SENT','RECEIVED','COMPLETED') \
             WHERE j.id = $1 AND j.state = 'RUNNING'
               AND trainer_writer(a.id, c.node_id) ORDER BY c.created_at DESC LIMIT 1",
        )
        .bind(job)
        .fetch_optional(self.db.pool())
        .await?;
        let Some((attempt, epoch, node)) = target else {
            return Ok(None);
        };
        let attempt = AttemptId::from_uuid(attempt);
        let epoch = u64::try_from(epoch).unwrap_or(0);
        let request_id = Uuid::now_v7().simple().to_string();
        let cmd = CheckpointAttempt {
            attempt: Some(AttemptRef {
                job_id: JobId::from_uuid(job).to_string(),
                attempt_id: attempt.to_string(),
                fencing_epoch: epoch,
            }),
            request_id: request_id.clone(),
            deadline_s: u32::try_from(deadline.as_secs()).unwrap_or(u32::MAX),
            reason: reason.to_owned(),
        };
        let sent = self
            .commands
            .send(
                NodeId::from_uuid(node),
                NewCommand::new(Kind::CheckpointAttempt(cmd))
                    .attempt(attempt, epoch)
                    .deadline(deadline),
            )
            .await
            .map_err(|e| seam("commands", e))?;
        Ok(Some((sent.id, attempt.as_uuid(), epoch as i64, request_id)))
    }

    /// INT-1: each decided checkpoint (COMMITTED or CORRUPT) of a live attempt gets one
    /// `CheckpointDecision` to its agent; only then does the agent tell the worker. The command
    /// and `decision_sent_at` are written in one transaction (the agent applies a decision once).
    /// P31 #3: a decision whose command never ran (the agent restarted mid-command and reported
    /// it `interrupted`, or it expired or was superseded) is sent again; a replay is harmless.
    async fn send_decisions(&self) -> Result<(), JobsError> {
        // (checkpoint, node, attempt, epoch, job, state, corrupt reason)
        type Decided = (Uuid, Uuid, Uuid, i64, Uuid, String, Option<String>);
        let rows: Vec<Decided> = sqlx::query_as(
            "SELECT c.id, c.node_id, c.attempt_id, c.attempt_epoch, c.job_id, c.state, c.corrupt_reason
             FROM checkpoints c JOIN job_attempts a ON a.id = c.attempt_id AND a.epoch = c.attempt_epoch
             WHERE c.state IN ('COMMITTED','CORRUPT')
               AND c.node_id IS NOT NULL AND a.state IN ('LAUNCHING','RUNNING')
               AND (c.decision_sent_at IS NULL OR EXISTS (
                   SELECT 1 FROM agent_commands d WHERE d.id = c.decision_command_id
                     AND (d.state IN ('EXPIRED','SUPERSEDED')
                          OR (d.state = 'FAILED' AND d.result #>> '{failure,sub_code}' = 'interrupted'))))
             ORDER BY c.created_at LIMIT 200",
        )
        .fetch_all(self.db.pool())
        .await?;
        for (id, node, attempt, epoch, job, state, reason) in rows {
            let state = if state == "COMMITTED" {
                CommitState::Committed
            } else {
                CommitState::Corrupt
            };
            let attempt_id = AttemptId::from_uuid(attempt);
            let epoch = u64::try_from(epoch).unwrap_or(0);
            let decision = CheckpointDecision {
                attempt: Some(AttemptRef {
                    job_id: JobId::from_uuid(job).to_string(),
                    attempt_id: attempt_id.to_string(),
                    fencing_epoch: epoch,
                }),
                checkpoint_id: CheckpointId::from_uuid(id).to_string(),
                state: state as i32,
                reason: reason.unwrap_or_default(),
            };
            let mut tx = self.db.begin().await?;
            let unsent: bool = sqlx::query_scalar(
                "SELECT c.decision_sent_at IS NULL OR EXISTS (
                     SELECT 1 FROM agent_commands d WHERE d.id = c.decision_command_id
                       AND (d.state IN ('EXPIRED','SUPERSEDED')
                            OR (d.state = 'FAILED' AND d.result #>> '{failure,sub_code}' = 'interrupted')))
                 FROM checkpoints c WHERE c.id = $1 FOR UPDATE OF c",
            )
            .bind(id)
            .fetch_one(&mut *tx)
            .await?;
            if !unsent {
                continue;
            }
            let sent = match self
                .commands
                .send_in(
                    &mut tx,
                    NodeId::from_uuid(node),
                    NewCommand::new(Kind::CheckpointDecision(decision)).attempt(attempt_id, epoch),
                )
                .await
            {
                Ok(c) => Some(c.id),
                // A removed machine has nobody to tell.
                Err(crate::modules::nodes::NodesError::CommandRefused(why)) => {
                    tracing::info!(checkpoint = %id, why, "checkpoint decision not sent");
                    None
                }
                Err(e) => return Err(seam("commands", e)),
            };
            sqlx::query(
                "UPDATE checkpoints SET decision_sent_at = now(), decision_command_id = $2 WHERE id = $1",
            )
            .bind(id)
            .bind(sent)
            .execute(&mut *tx)
            .await?;
            tx.commit().await.map_err(DbError::from)?;
        }
        Ok(())
    }

    // ---- the fast background tick ----

    /// One pass: pending commits, expired tickets, FINALIZING jobs and the time-based
    /// cadence. Errors are logged; the next tick tries again.
    pub async fn tick(&self, chains: &Chains) {
        let log = |what: &str, r: Result<(), JobsError>| {
            if let Err(e) = r {
                tracing::warn!(code = e.code(), error = %e, what, "checkpoint pass failed; trying again later");
            }
        };
        log("commits", self.pending_commits().await);
        log("decisions", self.send_decisions().await);
        log("tickets", self.refresh_tickets().await);
        log("finalize", super::verifier::finalize(self, chains).await);
        log("cadence", self.time_based_cadence().await);
        log("suspects", self.recheck_suspects().await);
        log("legacy training saves", self.check_legacy_saves().await);
    }

    // Use only the producing run's immutable model blobs. A checkpoint's own
    // config, index and manifest cannot establish which tensors should exist.
    async fn resume_files(
        &self,
        executor: &mut sqlx::PgConnection,
        store: &Store,
        row: &CheckpointRow,
        files: &[FileRow],
        engine: Option<&Engine>,
    ) -> Result<Vec<String>, JobsError> {
        let group = sqlx::query_as(
            "SELECT jsonb_array_length(g.members) AS world,
                 COALESCE(rc.resolved #>> '{common,parallelism}','') AS strategy,
                 g.effective_precision AS precision
               FROM trainer_gangs g LEFT JOIN run_configs rc ON rc.run_id=$2 AND rc.org_id=$3
               WHERE g.attempt_id=$1",
        )
        .bind(row.attempt_id)
        .bind(row.run_id)
        .bind(row.org_id)
        .fetch_optional(&mut *executor)
        .await?;
        if group.is_none() && row.layout != "mlx-sft-v1" {
            return super::hf::verified_files(store, row, files, None, None).await;
        }
        let model: Vec<(String, String, i64)> = sqlx::query_as(
            "SELECT f.path, f.object_key, f.size_bytes
                   FROM runs r JOIN model_versions v ON v.id = r.base_model_version_id
                     AND v.project_id = r.project_id AND v.org_id = r.org_id
                   JOIN model_files f ON f.model_version_id = v.id AND f.org_id = v.org_id
                  WHERE r.id = $1 AND r.org_id = $2 AND v.state = 'READY'
                    AND v.kind = 'full_weights' AND v.quantization IS NULL
                    AND (f.path = 'config.json' OR
                         ($3 AND (f.path = 'model.safetensors.index.json' OR f.path LIKE '%.safetensors')) OR
                         (NOT $3 AND f.path LIKE 'model%.safetensors' AND f.path NOT LIKE '%/%'))",
        )
        .bind(row.run_id)
        .bind(row.org_id)
        .bind(group.is_some())
        .fetch_all(executor)
        .await?;
        let source = self.org_store(&storage_org(row.org_id)).await?;
        if let Some(group) = group {
            let Some(expected) = ModelInventory::read(&source, &model).await? else {
                return Ok(vec![]);
            };
            return super::hf::verified_files(store, row, files, None, Some((group, expected)))
                .await;
        }
        let Some(resolved) = engine.and_then(|e| e.mlx_config.as_ref()) else {
            return Ok(vec![]);
        };
        let input = super::hf::MlxInput {
            resolved,
            store: source,
            model,
        };
        super::hf::verified_files(store, row, files, Some(input), None).await
    }

    // Pre-upgrade saves need the same proof as new ones. Until checked, they
    // cannot displace another save and cleanup keeps them. Final flags may
    // have changed since publication, but the manifest and files must agree.
    async fn check_legacy_saves(&self) -> Result<(), JobsError> {
        let rows = sqlx::query_as::<_, CheckpointRow>(concat!(
            "SELECT ",
            ckpt_cols!(),
            " FROM checkpoints c WHERE ",
            unchecked!(),
            " ORDER BY hf_last_check NULLS FIRST, committed_at DESC, id LIMIT 10"
        ))
        .fetch_all(self.db.pool())
        .await?;
        for row in rows {
            // Keep failures unchecked, behind rows that have not had a turn yet.
            let verified = match self.verify_legacy_save(&row).await {
                Ok(files) => Some(files),
                Err(e) => {
                    tracing::warn!(checkpoint = %row.id, error = %e, "will retry checking legacy checkpoint");
                    None
                }
            };
            sqlx::query(
                "UPDATE checkpoints SET hf_resume_files=$2, hf_last_check=now() WHERE id=$1
                AND state='COMMITTED' AND state_version=$3 AND hf_resume_files IS NULL
                AND manifest_key IS NOT DISTINCT FROM $4",
            )
            .bind(row.id)
            .bind(verified)
            .bind(row.state_version)
            .bind(&row.manifest_key)
            .execute(self.db.pool())
            .await?;
        }
        Ok(())
    }

    async fn verify_legacy_save(&self, row: &CheckpointRow) -> Result<Vec<String>, JobsError> {
        let mut verified = Vec::new();
        if let Some(key) = &row.manifest_key {
            let store = self.org_store(&row.storage_org).await?;
            let files = self.files(row.id).await?;
            if files.iter().any(|f| {
                f.role == "manifest"
                    && f.object_key == *key
                    && f.size_bytes as u64 <= MAX_MANIFEST_BYTES
            }) && self.unchanged(row).await?
            {
                let engine = engine_for(self.db.pool(), row.run_id).await?;
                let bytes = store.get(key).await.map_err(storage)?;
                if manifest_problem(row, &files, &bytes, engine.as_ref()).is_none() {
                    verified = self
                        .resume_files(
                            &mut *self.db.pool().acquire().await?,
                            &store,
                            row,
                            &files,
                            engine.as_ref(),
                        )
                        .await?;
                }
            }
        }
        Ok(verified)
    }

    /// Re-hashes COMMITTED checkpoints an attempt failed to stage with a checksum mismatch
    /// (MRL-STORE-010) since they were last verified: the core reads the bytes itself, so an
    /// agent's report alone never marks a checkpoint CORRUPT. The scheduler skips them meanwhile.
    async fn recheck_suspects(&self) -> Result<(), JobsError> {
        let ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT c.id FROM checkpoints c WHERE c.state = 'COMMITTED' AND EXISTS (
                 SELECT 1 FROM job_attempts s WHERE s.resume_from_checkpoint_id = c.id
                   AND s.exit_report #>> '{failure,sub_code}' = 'MRL-STORE-010'
                   AND s.ended_at > COALESCE(c.verified_at, '-infinity'))
             ORDER BY c.id LIMIT 10",
        )
        .fetch_all(self.db.pool())
        .await?;
        for id in ids {
            match self.rehash(id).await {
                Ok(_) => {}
                Err(e) if e.code() == super::codes::FILES_MISMATCH.to_string() => {
                    tracing::warn!(checkpoint = %id, "a checkpoint failed to stage and its stored bytes changed; marked CORRUPT");
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    async fn pending_commits(&self) -> Result<(), JobsError> {
        let ttl = self.config.staging_ttl_seconds as f64;
        let ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT id FROM checkpoints WHERE state IN ('WRITING','UPLOADED','VERIFYING')
               AND (commit_requested_at IS NOT NULL OR created_at < now() - make_interval(secs => $1))
             ORDER BY commit_checked_at NULLS FIRST, created_at, id LIMIT 100",
        )
        .bind(ttl)
        .fetch_all(self.db.pool())
        .await?;
        for id in ids {
            sqlx::query("UPDATE checkpoints SET commit_checked_at = now() WHERE id = $1")
                .bind(id)
                .execute(self.db.pool())
                .await?;
            let result = self.try_pending(id).await;
            if let Err(e) = result {
                tracing::warn!(code = e.code(), checkpoint = %id, "checkpoint commit was not decided: {e}");
            }
        }
        sqlx::query(
            "DELETE FROM checkpoint_early_commits WHERE requested_at < now() - make_interval(secs => $1)",
        ).bind(ttl).execute(self.db.pool()).await?;
        Ok(())
    }

    async fn try_pending(&self, id: Uuid) -> Result<(), JobsError> {
        let Some(row) = self.find(id).await? else {
            return Ok(());
        };
        if row.commit_requested_at.is_some() {
            self.try_commit(id).await?;
            return Ok(());
        }
        let mut tx = self.db.begin().await?;
        lock_run(&mut tx, row.run_id).await?;
        if let Some(locked) = lock_row(&mut tx, id).await? {
            if locked.is_open() && locked.commit_requested_at.is_none() {
                mark_corrupt(&mut tx, &locked, "the worker never asked to commit it").await?;
            }
        }
        tx.commit().await.map_err(DbError::from)?;
        Ok(())
    }

    /// Open checkpoints with a live attempt get fresh tickets when the command was lost or
    /// the previous tickets are close to expiring.
    async fn refresh_tickets(&self) -> Result<(), JobsError> {
        let rows = sqlx::query_as::<_, CheckpointRow>(concat!(
            "SELECT ",
            ckpt_cols!(),
            " FROM checkpoints c WHERE state IN ('WRITING','UPLOADED','VERIFYING')
               AND (tickets_checked_at IS NULL OR tickets_checked_at < now() - interval '5 seconds')
               AND (tickets_expire_at IS NULL OR tickets_expire_at < now() + interval '30 seconds'
                    OR EXISTS (SELECT 1 FROM agent_commands a WHERE a.id = c.upload_command_id
                               AND (a.state IN ('EXPIRED','SUPERSEDED','FAILED')
                                    -- The agent gave up uploading (INT-1): new tickets retry it.
                                    OR (jsonb_typeof(a.outcome->'failure') = 'object'
                                        AND a.outcome_at < now() - interval '30 seconds'))))
               AND EXISTS (SELECT 1 FROM jobs j JOIN job_attempts a ON a.id = c.attempt_id
                           WHERE j.id = c.job_id AND j.epoch = c.attempt_epoch AND a.epoch = j.epoch
                             AND j.state NOT IN ('CANCELLING','CANCELLED','COMPLETED','FAILED','REJECTED'))
             ORDER BY tickets_checked_at NULLS FIRST, created_at, id LIMIT 100"
        ))
        .fetch_all(self.db.pool())
        .await?;
        for row in rows {
            if self.live_attempt(&row).await? {
                self.send_tickets_or_later(&row).await;
            }
        }
        Ok(())
    }

    async fn live_attempt(&self, row: &CheckpointRow) -> Result<bool, JobsError> {
        let state: Option<String> = sqlx::query_scalar(
            "SELECT j.state FROM jobs j JOIN job_attempts a ON a.job_id = j.id \
             WHERE a.id = $1 AND a.epoch = j.epoch AND j.epoch = $2",
        )
        .bind(row.attempt_id)
        .bind(row.attempt_epoch)
        .fetch_optional(self.db.pool())
        .await?;
        Ok(state.is_some_and(|s| !is_cancelled_or_over(&s)))
    }

    /// Time-based cadence (Doc 24 §5): a RUNNING attempt whose newest checkpoint (or start) is
    /// older than the run's cadence gets a `CheckpointAttempt`, at most one per period.
    async fn time_based_cadence(&self) -> Result<(), JobsError> {
        let due: Vec<Uuid> = sqlx::query_scalar(
            "SELECT id FROM (
                 SELECT j.id, GREATEST(a.started_at, a.created_at,
                     (SELECT max(c.created_at) FROM checkpoints c
                      WHERE c.attempt_id = a.id AND c.state NOT IN ('CORRUPT','TOMBSTONED')),
                     (SELECT max(x.created_at) FROM agent_commands x
                      WHERE x.attempt_id = a.id AND x.kind = 'CheckpointAttempt')) AS since,
                     CASE WHEN jsonb_typeof(rc.resolved #> '{checkpoint,time_based}') = 'number'
                         AND (rc.resolved #>> '{checkpoint,time_based}') ~ '^[0-9]{1,8}$'
                         THEN (rc.resolved #>> '{checkpoint,time_based}')::double precision
                         ELSE $1 END AS minutes
                 FROM jobs j JOIN job_attempts a ON a.id = j.current_attempt_id
                   AND a.epoch = j.epoch AND a.state = 'RUNNING'
                 LEFT JOIN run_configs rc ON rc.run_id = j.run_id
                 WHERE j.state = 'RUNNING' AND j.run_id IS NOT NULL
             ) active WHERE minutes > 0 AND extract(epoch FROM now() - since) >= minutes * 60
             ORDER BY since, id LIMIT 500",
        )
        .bind(self.config.time_based_minutes as f64)
        .fetch_all(self.db.pool())
        .await?;
        for job in due {
            let deadline = Duration::from_secs(self.config.emergency_deadline_seconds);
            if let Err(e) = self.request_checkpoint(job, "time_based", deadline).await {
                tracing::warn!(code = e.code(), job = %job, "scheduled checkpoint was not requested: {e}");
            }
        }
        Ok(())
    }
}

#[derive(sqlx::FromRow)]
struct Engine {
    name: String,
    version: String,
    format: String,
    mlx_config: Option<Value>,
}

async fn engine_for<'e>(
    executor: impl sqlx::PgExecutor<'e>,
    run: Uuid,
) -> Result<Option<Engine>, sqlx::Error> {
    sqlx::query_as(
        "SELECT te.name, ev.version, ev.manifest #>> '{spec,checkpoint,format}' AS format,
                CASE WHEN te.name='mlx' THEN rc.resolved END AS mlx_config
         FROM runs r JOIN engine_versions ev ON ev.id = r.engine_version_id
         JOIN training_engines te ON te.id = ev.engine_id
         LEFT JOIN run_configs rc ON rc.run_id = r.id WHERE r.id = $1",
    )
    .bind(run)
    .fetch_optional(executor)
    .await
}

/// What the storage check found.
enum Head {
    /// Everything matches: the file, its published key and the published entity tag.
    Ok(Vec<(FileRow, String, Option<String>)>),
    /// These files are not stored yet.
    Waiting(Vec<String>),
    /// Something is wrong; the checkpoint is corrupt.
    Bad(String),
}

fn mismatch(path: &str) -> JobsError {
    JobsError::domain(
        super::codes::FILES_MISMATCH,
        axum::http::StatusCode::CONFLICT,
        format!("The stored file {path} doesn't match what was saved, so the checkpoint is now CORRUPT."),
    )
}

/// Why the stored manifest (a `checkpoint-manifest/v1` document) can't stand for this
/// checkpoint: it must name this checkpoint, step and final flag, and list exactly the other
/// staged files with the same sizes and hashes.
fn manifest_problem(
    row: &CheckpointRow,
    files: &[FileRow],
    bytes: &[u8],
    engine: Option<&Engine>,
) -> Option<String> {
    let Ok(doc) = serde_json::from_slice::<Value>(bytes) else {
        return Some("its manifest is not JSON".into());
    };
    let id = CheckpointId::from_uuid(row.id).to_string();
    if doc["schema_version"] != "checkpoint-manifest/v1"
        || doc["checkpoint_id"] != id
        || doc["run_id"] != RunId::from_uuid(row.run_id).to_string()
        || doc["attempt_id"] != AttemptId::from_uuid(row.attempt_id).to_string()
        || doc["kind"] != row.kind
        || doc["format"] != row.layout
        || doc["step"].as_i64() != Some(row.global_step)
        || (row.is_open() && doc["is_final"].as_bool() != Some(row.is_final))
    {
        return Some("its manifest disagrees with the staged checkpoint identity".into());
    }
    if engine.is_some_and(|e| {
        doc["engine"]["name"] != e.name
            || doc["engine"]["adapter_version"] != e.version
            || row.layout != e.format
    }) {
        return Some("its manifest does not match the run's engine and checkpoint format".into());
    }
    if doc["engine"]["name"].as_str().is_none_or(str::is_empty)
        || doc["engine"]["adapter_version"]
            .as_str()
            .is_none_or(str::is_empty)
        || doc["base_model_sha256"]
            .as_str()
            .and_then(sha_bytes)
            .is_none()
        || doc["created_at"]
            .as_str()
            .and_then(|t| {
                OffsetDateTime::parse(t, &time::format_description::well_known::Rfc3339).ok()
            })
            .is_none()
        || row.kind == "adapter_only" && !doc["adapter"].is_object()
    {
        return Some("its manifest is missing required checkpoint metadata".into());
    }
    let mut staged: HashMap<&str, &FileRow> = files
        .iter()
        .filter(|f| f.role != "manifest")
        .map(|f| (file_path(row.id, f), f))
        .collect();
    let Some(listed) = doc["files"].as_array() else {
        return Some("its manifest does not list its files".into());
    };
    if listed.is_empty() || listed.len() != staged.len() {
        return Some(format!(
            "its manifest lists {} files, {} were staged",
            listed.len(),
            staged.len()
        ));
    }
    for f in listed {
        let path = f["path"].as_str().unwrap_or_default();
        let Some(s) = staged.remove(path) else {
            return Some(format!(
                "its manifest lists {path} twice or it was not staged"
            ));
        };
        if f["size"].as_i64() != Some(s.size_bytes)
            || f["sha256"].as_str() != Some(&hex(&s.sha256))
            || f["role"] != s.role
        {
            return Some(format!(
                "{path} differs between the manifest and the staged list"
            ));
        }
    }
    None
}

pub(crate) fn same_committed_files(current: &CheckpointRow, snapshot: &CheckpointRow) -> bool {
    current.state() == CheckpointState::Committed
        && current.state_version == snapshot.state_version
        && current.manifest_sha256 == snapshot.manifest_sha256
}

pub(super) fn file_path(id: Uuid, file: &FileRow) -> &str {
    if file.staging_key.is_none() {
        let ckpt = CheckpointId::from_uuid(id).to_string();
        checkpoint_path(&ckpt, &file.path).unwrap_or(&file.path)
    } else {
        &file.path
    }
}

/// Key for a checked object that was never the target of an upload ticket.
pub(crate) fn published_key(
    store: &Store,
    row: &CheckpointRow,
    file: &FileRow,
) -> Result<String, JobsError> {
    store
        .keys()
        .join(&published_prefix(row), file_path(row.id, file))
        .map_err(storage)
}

/// Why the job no longer accepts this checkpoint (stale epoch, cancelled, finished).
fn fence(job: &JobRow, row: &CheckpointRow) -> Option<String> {
    if row.attempt_epoch != job.epoch {
        return Some(format!(
            "it comes from a replaced attempt (epoch {}, current {})",
            row.attempt_epoch, job.epoch
        ));
    }
    is_cancelled_or_over(&job.state).then(|| format!("the job is {}", job.state))
}

/// True if `node` was given the attempt at `epoch` (a LaunchAttempt sent to it).
async fn launched_on(
    tx: &mut Tx,
    node: Uuid,
    attempt: Uuid,
    epoch: i64,
) -> Result<bool, JobsError> {
    Ok(sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM agent_commands WHERE node_id = $1 AND attempt_id = $2 \
           AND epoch = $3 AND kind = 'LaunchAttempt' AND state IN ('SENT','RECEIVED','COMPLETED')
           AND trainer_writer(attempt_id, node_id))",
    )
    .bind(node)
    .bind(attempt)
    .bind(epoch)
    .fetch_one(&mut **tx)
    .await?)
}

/// Reads and locks a job by id (in whatever org it is filed under now).
pub(crate) async fn lock_job(tx: &mut Tx, job: Uuid) -> Result<Option<JobRow>, JobsError> {
    let org: Option<Uuid> = sqlx::query_scalar("SELECT org_id FROM jobs WHERE id = $1")
        .bind(job)
        .fetch_optional(&mut **tx)
        .await?;
    match org {
        Some(org) => JobTransitions::lock(tx, org, job).await,
        None => Ok(None),
    }
}

/// Locks the run row: commits, corruption and deletions of one run go one at a time.
pub(crate) async fn lock_run(tx: &mut Tx, run: Uuid) -> Result<(), JobsError> {
    sqlx::query("SELECT 1 FROM runs WHERE id = $1 FOR UPDATE")
        .bind(run)
        .execute(&mut **tx)
        .await?;
    Ok(())
}

/// Validate the save-and-stop checkpoint while the caller holds the job lock.
pub(crate) async fn require_stop_checkpoint(
    tx: &mut Tx,
    job: &JobRow,
    checkpoint: Uuid,
) -> Result<(), JobsError> {
    let stopped = matches!(job.state.as_str(), "CANCELLING" | "CANCELLED");
    if !stopped && job.state != "RUNNING" {
        return Err(JobsError::illegal(
            "The attempt is no longer running. Refresh the run before stopping it.",
        ));
    }
    let saved: Option<Uuid> = sqlx::query_scalar(
        "SELECT id FROM checkpoints
          WHERE id = $1 AND job_id = $2 AND org_id = $3 AND state = 'COMMITTED'
            AND attempt_epoch = $5 AND (attempt_id = $4 OR ($4 IS NULL AND $6))
          FOR UPDATE",
    )
    .bind(checkpoint)
    .bind(job.id)
    .bind(job.org_id)
    .bind(job.current_attempt_id)
    .bind(job.epoch)
    .bind(stopped)
    .fetch_optional(&mut **tx)
    .await?;
    if saved.is_none() {
        return Err(JobsError::illegal(
            "The saved checkpoint is gone or belongs to an earlier attempt. Save the current progress before stopping.",
        ));
    }
    Ok(())
}

/// Reads and locks one checkpoint.
pub(crate) async fn lock_row(tx: &mut Tx, id: Uuid) -> Result<Option<CheckpointRow>, JobsError> {
    Ok(sqlx::query_as::<_, CheckpointRow>(concat!(
        "SELECT ",
        ckpt_cols!(),
        " FROM checkpoints WHERE id = $1 FOR UPDATE"
    ))
    .bind(id)
    .fetch_optional(&mut **tx)
    .await?)
}

/// Records an autonomous checkpoint change inside the transaction that applies it.
pub(crate) async fn system_audit(
    tx: &mut Tx,
    db: &Db,
    row: &CheckpointRow,
    action: &str,
) -> Result<(), JobsError> {
    let (org, project): (Uuid, Uuid) =
        sqlx::query_as("SELECT org_id, project_id FROM runs WHERE id = $1")
            .bind(row.run_id)
            .fetch_one(&mut **tx)
            .await?;
    crate::modules::audit::PgAuditSink::new(db.clone())
        .record_in(
            tx,
            AuditEvent {
                at: OffsetDateTime::now_utc(),
                actor: "system:checkpoints".into(),
                org: scope::org_text(org),
                project: Some(mrl_domain::ids::ProjectId::from_uuid(project).to_string()),
                action: action.into(),
                target: CheckpointId::from_uuid(row.id).to_string(),
                outcome: AuditOutcome::Success,
                trace_id: String::new(),
            },
        )
        .await?;
    Ok(())
}

async fn event(tx: &mut Tx, row: &CheckpointRow, kind: &str, seq: i64) -> Result<(), JobsError> {
    let payload = json!({
        "checkpoint_id": CheckpointId::from_uuid(row.id).to_string(),
        "run_id": RunId::from_uuid(row.run_id).to_string(),
        "step": row.global_step,
        "state": row.state,
        "is_final": row.is_final,
    });
    let ev = NewEvent::new(kind, Checkpoint::AGGREGATE, row.id, seq, payload)
        .map_err(|e| seam("events", e))?
        .org(row.org_id);
    OutboxWriter::write(tx, &ev).await?;
    Ok(())
}

/// One state step of a locked row, with its outbox event.
pub(crate) async fn step(
    tx: &mut Tx,
    row: &CheckpointRow,
    ev: CheckpointEvent,
) -> Result<CheckpointRow, JobsError> {
    let to = Checkpoint::can_transition(row.state(), ev)?;
    let row = sqlx::query_as::<_, CheckpointRow>(concat!(
        "UPDATE checkpoints SET state = $2, state_version = state_version + 1, \
           tombstoned_at = CASE WHEN $2 = 'TOMBSTONED' THEN now() ELSE tombstoned_at END \
         WHERE id = $1 AND state_version = $3 RETURNING ",
        ckpt_cols!()
    ))
    .bind(row.id)
    .bind(Checkpoint::state_name(to))
    .bind(row.state_version)
    .fetch_optional(&mut **tx)
    .await?
    .ok_or_else(|| JobsError::changed("checkpoint"))?;
    event(tx, &row, Checkpoint::event_type(ev), row.state_version).await?;
    Ok(row)
}

/// Points the run past `id`: `latest_committed` to the newest other COMMITTED checkpoint,
/// and `final_checkpoint_id` cleared if it was `id`.
pub(crate) async fn repoint(tx: &mut Tx, run: Uuid, id: Uuid) -> Result<(), JobsError> {
    sqlx::query(
        "UPDATE runs SET latest_committed_checkpoint_id = (SELECT c.id FROM checkpoints c \
             WHERE c.run_id = $1 AND c.state = 'COMMITTED' AND c.id <> $2 \
             ORDER BY c.global_step DESC, c.committed_at DESC, c.id DESC LIMIT 1) \
         WHERE id = $1 AND latest_committed_checkpoint_id = $2",
    )
    .bind(run)
    .bind(id)
    .execute(&mut **tx)
    .await?;
    sqlx::query(
        "UPDATE runs SET final_checkpoint_id = NULL WHERE id = $1 AND final_checkpoint_id = $2",
    )
    .bind(run)
    .bind(id)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Marks a locked row CORRUPT with `why` and repoints its run.
pub(crate) async fn mark_corrupt(
    tx: &mut Tx,
    row: &CheckpointRow,
    why: &str,
) -> Result<CheckpointRow, JobsError> {
    let row = step(tx, row, CheckpointEvent::MarkCorrupt).await?;
    let why: String = why.chars().filter(|c| *c != '\0').take(1000).collect();
    sqlx::query("UPDATE checkpoints SET corrupt_reason = $2, verified_at = now() WHERE id = $1")
        .bind(row.id)
        .bind(&why)
        .execute(&mut **tx)
        .await?;
    repoint(tx, row.run_id, row.id).await?;
    Ok(CheckpointRow {
        corrupt_reason: Some(why),
        ..row
    })
}

/// Run-config settings under `checkpoint` (absent keys fall back to the server's).
pub(crate) fn run_setting<'a>(resolved: &'a Value, key: &str) -> Option<&'a Value> {
    resolved.get("checkpoint").and_then(|c| c.get(key))
}

/// Metrics as a map, for retention and the verifier.
pub(crate) fn metrics(row: &CheckpointRow) -> BTreeMap<String, f64> {
    row.metrics_at_save
        .as_ref()
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| Some((k.clone(), v.as_f64()?)))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mrl_proto::worker::v1::FileEntry;

    const SHA: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    fn staged(files: Vec<FileEntry>) -> CheckpointStaged {
        CheckpointStaged {
            checkpoint_id: "ckpt_x".into(),
            manifest_sha256: SHA.into(),
            files,
            ..Default::default()
        }
    }

    fn file(path: &str, role: &str) -> FileEntry {
        FileEntry {
            path: path.into(),
            size: 0,
            sha256: SHA.into(),
            role: role.into(),
        }
    }

    #[test]
    fn hex_round_trips_and_refuses_bad_digests() {
        let b = sha_bytes(SHA).unwrap();
        assert_eq!(hex(&b), SHA);
        assert!(sha_bytes("E3B0").is_none());
        assert!(sha_bytes(&SHA.to_uppercase()).is_none());
    }

    #[test]
    fn staged_policy_version_leaves_room_for_recovery() {
        let mut checkpoint = staged(vec![file("m.json", "manifest"), file("w", "weights")]);
        checkpoint.policy_version_present = true;
        assert!(check_files(&checkpoint).is_ok());
        checkpoint.policy_version = i64::MAX as u64;
        assert!(check_files(&checkpoint).is_err());
    }

    #[test]
    fn file_lists_need_one_manifest_and_unique_paths() {
        assert!(check_files(&staged(vec![
            file("m.json", "manifest"),
            file("w", "weights")
        ]))
        .is_ok());
        assert!(check_files(&staged(vec![file("w", "weights")])).is_err());
        assert!(check_files(&staged(vec![
            file("m.json", "manifest"),
            file("W", "weights"),
            file("w", "weights")
        ]))
        .is_err());
        assert!(check_files(&staged(vec![
            file("m.json", "manifest"),
            file("w", "weights"),
            file("W/child", "weights")
        ]))
        .is_err());
        let mut bad = file("w", "weights");
        bad.sha256 = "nope".into();
        assert!(check_files(&staged(vec![file("m.json", "manifest"), bad])).is_err());
    }
}
