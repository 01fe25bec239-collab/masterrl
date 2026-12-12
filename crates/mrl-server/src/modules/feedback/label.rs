//! AI labelling of pairwise items (15b S13-T07) through any registered provider.
//!
//! - API providers (OpenAI-compatible, Anthropic, Gemini, local servers, MasterRL models):
//!   a built-in `judge_label` job (GENERATE) calls the provider from the machine that runs
//!   it, with `mrl_runtime.providers` and the provider's limits; the key arrives as a
//!   scoped credential. Its `labels.jsonl` holds each item's two raw replies; the server
//!   reads them with [`super::judge`] when the job completes ([`JudgeLabels`]), so the job
//!   can't vouch for its own labels.
//! - Custom commands: the core runs them itself on a Solo computer ([`resume_pass`]), in the
//!   command sandbox, a few items per transaction; a restart picks the run up where it
//!   stopped (labels are once per item and provider).
//! - Before either starts, the provider's notice for `ai_labels` must be accepted (409
//!   MRL-STATE-390), and the use is recorded with the provider (lineage). One labelling run
//!   per provider at a time (409 MRL-CONFLICT-392).

use super::assign::{self, NewRecord};
use super::judge::{self, Pick, Verdict};
use super::{item_id_text, parse_item_id, Feedback};
use crate::app::Task;
use crate::db::{Db, Tx};
use crate::modules::artifacts::{ArtifactStore, InputFile};
use crate::modules::checkpoints::service::storage_org;
use crate::modules::events::{ConsumerError, Event, EventConsumer};
use crate::modules::jobs::chains::{CompletionWrite, PreparedVerification};
use crate::modules::jobs::{CompletionVerifier, JobRow, Rejection, Verification};
use crate::modules::providers::api::{self as providers, Row as Provider};
use crate::modules::providers::connect::CallError;
use crate::modules::providers::limits::{Cache, Gate};
use crate::seams::{SeamError, Secret, SecretStore};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;
use uuid::Uuid;

/// The built-in task.
pub const TASK: &str = "judge_label";
/// Its job kind.
pub const KIND: &str = "GENERATE";
/// The output file.
pub const OUTPUT: &str = "labels.jsonl";
/// Most tokens a judge reply may use.
pub const MAX_TOKENS: u32 = 8;
/// Most items one run labels.
pub const MAX_ITEMS: usize = 5000;
/// Largest labels file read.
const MAX_OUTPUT: u64 = 64 << 20;

static STORES: LazyLock<RwLock<HashMap<String, Arc<ArtifactStore>>>> =
    LazyLock::new(Default::default);

fn db_key(db: &Db) -> String {
    let o = db.pool().connect_options();
    format!(
        "{}:{}/{}",
        o.get_host(),
        o.get_port(),
        o.get_database().unwrap_or_default()
    )
}

/// Registers the module's object storage for `db` (the verifier reads job outputs with it).
pub fn register_store(db: &Db, store: Arc<ArtifactStore>) {
    STORES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(db_key(db), store);
}

pub(super) fn store_for(db: &Db) -> Option<Arc<ArtifactStore>> {
    STORES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&db_key(db))
        .cloned()
}

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("feedback", e.to_string())
}

/// A pairwise item to label.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct Pending {
    /// Item.
    pub id: Uuid,
    /// Request.
    pub prompt: String,
    /// First answer.
    pub response_a: String,
    /// Second answer.
    pub response_b: String,
}

/// The task's pairwise items without a label from `provider` (oldest first).
pub async fn pending(
    conn: &mut sqlx::PgConnection,
    task: Uuid,
    provider: Uuid,
    limit: i64,
) -> Result<Vec<Pending>, sqlx::Error> {
    sqlx::query_as(
        "SELECT i.id, i.prompt, i.response_a, i.response_b FROM feedback_items i
          WHERE i.task_id = $1 AND i.response_b IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM feedback_records r
                             WHERE r.item_id = i.id AND r.provider_id = $2
                               AND r.skip_reason IS DISTINCT FROM 'call_failed')
          ORDER BY i.seq LIMIT $3",
    )
    .bind(task)
    .bind(provider)
    .bind(limit)
    .fetch_all(&mut *conn)
    .await
}

/// The `items.jsonl` input of a labelling job.
pub fn items_file(items: &[Pending]) -> Vec<u8> {
    let mut out = Vec::new();
    for i in items {
        out.extend_from_slice(
            json!({"item": item_id_text(i.id), "prompt": i.prompt, "a": i.response_a,
                   "b": i.response_b})
            .to_string()
            .as_bytes(),
        );
        out.push(b'\n');
    }
    out
}

/// Stores `bytes` content-addressed in the org's storage and names it as a job input.
pub async fn stage(
    store: &ArtifactStore,
    org: Uuid,
    name: &str,
    file: &str,
    bytes: Vec<u8>,
) -> Result<InputFile, SeamError> {
    let sha = mrl_storage::sha256_hex(&bytes);
    let st = store.org_store(&storage_org(org)).await.map_err(seam)?;
    let key = st.keys().blob(&sha).map_err(seam)?;
    let size = bytes.len() as u64;
    st.put(&key, bytes.into()).await.map_err(seam)?;
    Ok(InputFile {
        name: name.into(),
        key,
        sha256: sha,
        size,
        local_path: format!("{name}/{file}"),
    })
}

fn pick(v: &Value) -> Option<Pick> {
    judge::parse(v.as_str()?)
}

/// What a labelling job's output says, checked by the server: one record per item of the
/// task (unknown items, repeats and extra lines are ignored).
pub fn read_output(bytes: &[u8], known: &HashMap<Uuid, ()>) -> (Vec<(Uuid, Verdict)>, u64) {
    let mut seen = BTreeMap::new();
    let mut ignored = 0;
    for line in bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
        let Ok(v) = serde_json::from_slice::<Value>(line) else {
            ignored += 1;
            continue;
        };
        let Some(id) = v["item"].as_str().and_then(parse_item_id) else {
            ignored += 1;
            continue;
        };
        if !known.contains_key(&id) || seen.contains_key(&id) {
            ignored += 1;
            continue;
        }
        let verdict = if v["error"].is_string() {
            Verdict::Dropped(judge::FAILED)
        } else if v["ab"].is_string() && v["ba"].is_string() {
            judge::combine(pick(&v["ab"]), pick(&v["ba"]))
        } else {
            // A broken row cannot supply coverage or mask a later complete reply.
            ignored += 1;
            continue;
        };
        seen.insert(id, verdict);
    }
    (seen.into_iter().collect(), ignored)
}

/// Inserts the AI records of `verdicts` and returns the counts.
async fn record(
    tx: &mut Tx,
    labeling: Uuid,
    run: (Uuid, Uuid, Uuid),
    guideline_version: i32,
    verdicts: &[(Uuid, Verdict)],
) -> Result<Value, sqlx::Error> {
    let (org, task, provider) = run;
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for (item, v) in verdicts {
        let (value, skip) = match v {
            Verdict::Label(l) => (Some(l.clone()), None),
            Verdict::Dropped(why) => (None, Some((*why).to_owned())),
        };
        let r = NewRecord {
            org_id: org,
            task_id: task,
            item_id: *item,
            annotator: format!(
                "ai:{}",
                crate::modules::providers::provider_id_text(provider)
            ),
            provider_id: Some(provider),
            judge_template: Some(judge::TEMPLATE_VERSION),
            value,
            skip_reason: skip,
            guideline_version,
            time_ms: None,
            supersedes_id: None,
            // A failed call is final for this pass, but a new pass may try again.
            idempotency_key: Some(labeling.to_string()),
            request_sha256: None,
        };
        if assign::insert(tx, &r, Uuid::now_v7()).await? {
            *counts
                .entry(match v {
                    Verdict::Label(_) => "labelled",
                    Verdict::Dropped(why) => why,
                })
                .or_default() += 1;
        }
    }
    Ok(json!(counts))
}

#[derive(Debug)]
struct Settle {
    labeling: Uuid,
    run: (Uuid, Uuid, Uuid),
    guideline_version: i32,
    verdicts: Vec<(Uuid, Verdict)>,
    ignored: u64,
}

#[async_trait]
impl CompletionWrite for Settle {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        let open: Option<Uuid> = sqlx::query_scalar(
            "SELECT id FROM feedback_labelings WHERE id = $1 AND state = 'RUNNING' FOR UPDATE",
        )
        .bind(self.labeling)
        .fetch_optional(&mut **tx)
        .await
        .map_err(seam)?;
        if open.is_none() {
            return Ok(());
        }
        let mut counts = record(
            tx,
            self.labeling,
            self.run,
            self.guideline_version,
            &self.verdicts,
        )
        .await
        .map_err(seam)?;
        counts["ignored_lines"] = json!(self.ignored);
        sqlx::query(
            "UPDATE feedback_labelings SET state = 'DONE', counts = $2, finished_at = now()
              WHERE id = $1",
        )
        .bind(self.labeling)
        .bind(counts)
        .execute(&mut **tx)
        .await
        .map_err(seam)?;
        Ok(())
    }
}

/// Permanent errors in a committed output fail verification. A backend outage leaves
/// the job in FINALIZING for another pass. Bound the read even if the blob changed.
pub(super) async fn output_file(
    db: &Db,
    store: &ArtifactStore,
    job: &JobRow,
    path: &str,
    limit: u64,
) -> Result<Result<axum::body::Bytes, &'static str>, SeamError> {
    use mrl_storage::StorageError;
    let out = crate::modules::builtin::outputs(db, job.org_id, job.id)
        .await
        .map_err(seam)?
        .ok_or_else(|| seam("the job's outputs are still being saved"))?;
    let org = storage_org(job.org_id);
    let Some(artifact) = store.get(&org, out.artifact_id).await.map_err(seam)? else {
        return Ok(Err("is missing"));
    };
    let Some(entry) = artifact.manifest["files"]
        .as_array()
        .and_then(|files| files.iter().find(|f| f["path"] == path))
    else {
        return Ok(Err("is missing"));
    };
    if entry["size"]
        .as_u64()
        .is_none_or(|size| size == 0 || size > limit)
    {
        return Ok(Err("is empty or too large"));
    }
    let (key, file) = match store.download_source(&org, &artifact, path).await {
        Ok(source) => source,
        Err(e) if e.status().is_client_error() => return Ok(Err("is missing or damaged")),
        Err(e) => return Err(seam(e)),
    };
    let st = store.org_store(&org).await.map_err(seam)?;
    match st.head(&key).await {
        Ok(info) if info.size != file.size => return Ok(Err("changed size in storage")),
        Err(StorageError::NotFound { .. }) => return Ok(Err("is missing")),
        Err(e) => return Err(seam(e)),
        Ok(_) => {}
    }
    match st.get_range(&key, 0..file.size).await {
        Ok(bytes) if mrl_storage::sha256_hex(&bytes) == file.sha256 => Ok(Ok(bytes)),
        Ok(_) => Ok(Err("changed in storage")),
        Err(StorageError::NotFound { .. }) => Ok(Err("is missing")),
        Err(e) => Err(seam(e)),
    }
}

/// Completion chain: a finished `judge_label` job's replies become AI records.
pub struct JudgeLabels {
    db: Db,
}

impl JudgeLabels {
    /// Reads labelling runs from `db`.
    pub fn new(db: Db) -> Self {
        Self { db }
    }
}

#[async_trait]
impl CompletionVerifier for JudgeLabels {
    fn name(&self) -> &'static str {
        "feedback_judge_labels"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        Ok(self.prepare(job).await?.0)
    }

    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        if job.kind != KIND || job.run_id.is_some() {
            return Ok((Verification::Abstain, None));
        }
        let run: Option<(Uuid, Uuid, Uuid, String, i32, Vec<Uuid>)> = sqlx::query_as(
            "SELECT l.id, l.task_id, l.provider_id, l.state, l.guideline_version, l.item_ids
               FROM feedback_labelings l
              WHERE l.job_id = $1",
        )
        .bind(job.id)
        .fetch_optional(self.db.pool())
        .await
        .map_err(seam)?;
        let Some((labeling, task, provider, state, guideline_version, items)) = run else {
            return Ok((Verification::Abstain, None));
        };
        if state != "RUNNING" {
            return Ok((Verification::Verified, None));
        }
        let failed = |why: &str| {
            (
                Verification::Failed(Rejection::new(
                    crate::modules::providers::codes::OUTPUTS_UNUSABLE,
                    None,
                    format!("The job's {OUTPUT} {why}. No labels were added."),
                )),
                None,
            )
        };
        let store = store_for(&self.db).ok_or_else(|| seam("no object storage for feedback"))?;
        let bytes = match output_file(&self.db, &store, job, OUTPUT, MAX_OUTPUT).await? {
            Ok(b) => b,
            Err(why) => return Ok(failed(why)),
        };
        let known: HashMap<Uuid, ()> = items.into_iter().map(|id| (id, ())).collect();
        let (verdicts, ignored) = read_output(&bytes, &known);
        if verdicts.len() != known.len() {
            return Ok(failed("does not contain a result for every requested pair"));
        }
        let write: Arc<dyn CompletionWrite> = Arc::new(Settle {
            labeling,
            run: (job.org_id, task, provider),
            guideline_version,
            verdicts,
            ignored,
        });
        Ok((Verification::Verified, Some(write)))
    }
}

/// Event consumer: a labelling job that failed, was cancelled or rejected ends its run as
/// FAILED (frees the provider). Replays find the run settled.
pub struct LabelingEnded;

#[async_trait]
impl EventConsumer for LabelingEnded {
    fn name(&self) -> &'static str {
        "feedback-labeling-ended"
    }

    fn accepts(&self, t: &str) -> bool {
        matches!(t, "job.failed" | "job.cancelled" | "job.rejected")
    }

    async fn handle(&self, tx: &mut Tx, event: &Event) -> Result<(), ConsumerError> {
        sqlx::query(
            "UPDATE feedback_labelings l
                SET state = 'FAILED', finished_at = now(),
                    reason = coalesce(j.state_reason,
                                      jsonb_build_object('message', 'The labelling job ended as ' || j.state || '.'))
               FROM jobs j
              WHERE l.job_id = j.id AND j.id = $1 AND l.state = 'RUNNING'
                AND j.state IN ('FAILED', 'CANCELLED', 'REJECTED')",
        )
        .bind(event.aggregate_id)
        .execute(&mut **tx)
        .await?;
        Ok(())
    }
}

/// Items per transaction of the core's own labelling.
const BATCH: i64 = 4;

#[derive(sqlx::FromRow)]
struct CommandRun {
    id: Uuid,
    org_id: Uuid,
    task_id: Uuid,
    provider_id: Uuid,
    guideline_version: i32,
    provider_revision: i64,
    item_ids: Vec<Uuid>,
}

/// One step of the core's labelling of custom-command runs: a few items of one run.
/// `Ok(true)` when it did something.
pub async fn step(
    svc: &Feedback,
    secrets: Option<&Arc<dyn SecretStore>>,
) -> Result<bool, SeamError> {
    // A Solo database may restart in Team mode. Retire pending commands before reading
    // any provider settings or resolving any key, even if there are no items left.
    if svc.mode != crate::config::Mode::Solo {
        let result = sqlx::query(
            "UPDATE feedback_labelings SET state = 'FAILED', finished_at = now(), reason = $1
             WHERE state = 'RUNNING' AND job_id IS NULL")
            .bind(json!({"code": crate::modules::providers::codes::COMMAND_SOLO_ONLY.to_string(),
                         "message": "A team server never runs people's own commands. Use the desktop app."}))
            .execute(svc.db.pool()).await.map_err(seam)?;
        return Ok(result.rows_affected() > 0);
    }
    // This first look is only a hint. Provider and key resolution each use the pool,
    // so finish them before claiming work, even when the pool has just one connection.
    let run: Option<CommandRun> = sqlx::query_as(
        "SELECT id, org_id, task_id, provider_id, guideline_version, provider_revision, item_ids
         FROM feedback_labelings WHERE state = 'RUNNING' AND job_id IS NULL
         ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED",
    )
    .fetch_optional(svc.db.pool())
    .await
    .map_err(seam)?;
    let Some(CommandRun {
        id: labeling,
        org_id: org,
        task_id: task,
        provider_id,
        guideline_version,
        provider_revision: revision,
        item_ids: targets,
    }) = run
    else {
        return Ok(false);
    };
    let finish = |state: &'static str, reason: Option<Value>| (state, reason);
    let provider = providers::fetch(&svc.db, provider_id)
        .await
        .map_err(seam)?
        .filter(|p| p.limits_revision == revision && p.org_id == org);
    let key = match &provider {
        Some(p) => command_key(svc, secrets, p).await,
        None => Ok(None),
    };
    let mut tx = svc.db.begin().await.map_err(seam)?;
    let claimed: Option<Uuid> = sqlx::query_scalar(
        "SELECT id FROM feedback_labelings
          WHERE id = $1 AND org_id = $2 AND state = 'RUNNING' AND job_id IS NULL
          FOR UPDATE SKIP LOCKED",
    )
    .bind(labeling)
    .bind(org)
    .fetch_optional(&mut *tx)
    .await
    .map_err(seam)?;
    if claimed.is_none() {
        return Ok(false);
    }
    // Keep the configuration used to resolve the key current through the command.
    let live: Option<Uuid> = sqlx::query_scalar(
        "SELECT id FROM ai_providers WHERE id = $1 AND org_id = $2
           AND limits_revision = $3 AND deleted_at IS NULL FOR SHARE",
    )
    .bind(provider_id)
    .bind(org)
    .bind(revision)
    .fetch_optional(&mut *tx)
    .await
    .map_err(seam)?;
    let outcome = match provider.filter(|_| live.is_some()) {
        None => Some(finish(
            "FAILED",
            Some(
                json!({"code": crate::modules::providers::codes::PROVIDER_INVALID.to_string(),
                        "message": "The provider changed after the labelling run started."}),
            ),
        )),
        Some(p) => {
            let items: Vec<Pending> = sqlx::query_as(
                "SELECT i.id, i.prompt, i.response_a, i.response_b FROM feedback_items i
                 WHERE i.id = ANY($1) AND i.task_id = $2 AND NOT EXISTS (
                    SELECT 1 FROM feedback_records r WHERE r.item_id = i.id AND r.provider_id = $3
                      AND (r.skip_reason IS DISTINCT FROM 'call_failed' OR r.idempotency_key = $4)
                 ) ORDER BY i.seq LIMIT $5",
            )
            .bind(&targets)
            .bind(task)
            .bind(provider_id)
            .bind(labeling.to_string())
            .bind(BATCH)
            .fetch_all(&mut *tx)
            .await
            .map_err(seam)?;
            if items.is_empty() {
                Some(finish("DONE", None))
            } else {
                let result = match key {
                    Ok(key) => label_with_command(svc, key, &p, &items).await,
                    Err(e) => Err(e),
                };
                match result {
                    Ok(verdicts) => {
                        record(
                            &mut tx,
                            labeling,
                            (org, task, provider_id),
                            guideline_version,
                            &verdicts,
                        )
                        .await
                        .map_err(seam)?;
                        None
                    }
                    Err(e) => Some(finish(
                        "FAILED",
                        Some(json!({"code": e.code().to_string(), "message": e.to_string()})),
                    )),
                }
            }
        }
    };
    if let Some((state, reason)) = outcome {
        sqlx::query(
            "UPDATE feedback_labelings SET state = $2, reason = $3, finished_at = now(),
                counts = (SELECT jsonb_build_object(
                    'labelled', count(*) FILTER (WHERE value IS NOT NULL),
                    'inconsistent', count(*) FILTER (WHERE skip_reason = 'inconsistent'),
                    'invalid_output', count(*) FILTER (WHERE skip_reason = 'invalid_output'),
                    'call_failed', count(*) FILTER (WHERE skip_reason = 'call_failed'))
                  FROM feedback_records WHERE task_id = $4 AND provider_id = $5
                    AND item_id = ANY(feedback_labelings.item_ids) AND idempotency_key = $1::uuid::text)
              WHERE id = $1",
        )
        .bind(labeling)
        .bind(state)
        .bind(reason)
        .bind(task)
        .bind(provider_id)
        .execute(&mut *tx)
        .await
        .map_err(seam)?;
    }
    tx.commit().await.map_err(seam)?;
    Ok(true)
}

async fn command_key(
    svc: &Feedback,
    secrets: Option<&Arc<dyn SecretStore>>,
    p: &Provider,
) -> Result<Option<Secret>, CallError> {
    let Some(s) = p.secret_id else {
        return Ok(None);
    };
    let resolver = crate::modules::secrets::SecretResolver::new(svc.db.clone(), svc.mode);
    let id = mrl_domain::ids::SecretId::from_uuid(s);
    for org in [
        storage_org(p.org_id),
        crate::modules::artifacts::LOCAL_ORG.to_owned(),
    ] {
        if let Ok(v) = resolver
            .resolve(secrets, &org, id, crate::modules::providers::spec::KEY_USE)
            .await
        {
            return Ok(Some(v));
        }
    }
    Err(CallError::Address(
        "The provider's key can't be read from the keychain.".into(),
    ))
}

async fn label_with_command(
    svc: &Feedback,
    key: Option<Secret>,
    p: &Provider,
    items: &[Pending],
) -> Result<Vec<(Uuid, Verdict)>, CallError> {
    let Some(cmd) = p.command.as_ref() else {
        return Err(CallError::Command("The provider has no command.".into()));
    };
    let runner = crate::modules::providers::command::Runner {
        forbidden: svc.providers.forbidden.clone(),
        scratch: svc.providers.scratch.clone(),
    };
    let bounded = crate::modules::providers::command::Runner::bounded_template(
        &cmd.0,
        p.limits.0.timeout_seconds,
    );
    let gate = Gate::of(p.id, &p.limits.0, p.limits_revision);
    let cache = command_cache();
    let mut out = Vec::new();
    for i in items {
        let mut replies = Vec::new();
        for (first, second) in [
            (&i.response_a, &i.response_b),
            (&i.response_b, &i.response_a),
        ] {
            let prompt = judge::fill(&i.prompt, first, second);
            let call = || async {
                let _slot = gate.acquire(Duration::from_secs(120)).await?;
                runner
                    .answer(
                        &bounded,
                        &p.model,
                        key.as_ref(),
                        &prompt,
                        tokio_util::sync::CancellationToken::new(),
                    )
                    .await
            };
            let reply = cache.command(p, &prompt, MAX_TOKENS, call).await;
            match reply {
                Ok(a) => replies.push(judge::parse(&a.text)),
                Err(e @ (CallError::Sandbox(_) | CallError::Limit(_))) => return Err(e),
                Err(_) => {
                    replies.clear();
                    break;
                }
            }
        }
        out.push((
            i.id,
            match replies.as_slice() {
                [ab, ba] => judge::combine(*ab, *ba),
                _ => Verdict::Dropped(judge::FAILED),
            },
        ));
    }
    Ok(out)
}

fn command_cache() -> Arc<Cache> {
    static C: LazyLock<Arc<Cache>> = LazyLock::new(Arc::default);
    C.clone()
}

/// The background pass running the core's own labelling (custom commands on a Solo core).
pub fn resume_pass(svc: Feedback, secrets: Option<Arc<dyn SecretStore>>) -> Task {
    Task::new(
        "feedback.labelling",
        crate::config::Role::Background,
        move |cancel| async move {
            loop {
                let busy = match step(&svc, secrets.as_ref()).await {
                    Ok(b) => b,
                    Err(error) => {
                        tracing::warn!(%error, "could not label feedback with a command");
                        false
                    }
                };
                let pause = if busy {
                    Duration::ZERO
                } else {
                    Duration::from_secs(2)
                };
                tokio::select! {
                    () = cancel.cancelled() => return Ok(()),
                    () = tokio::time::sleep(pause) => {}
                }
            }
        },
    )
}

/// The connection error of an API provider as a stored reason.
pub fn reason(e: &CallError) -> Value {
    json!({"code": e.code().to_string(), "message": e.to_string()})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_output_is_read_by_the_servers_rules() {
        let (a, b, c) = (Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3));
        let known: HashMap<Uuid, ()> = [(a, ()), (b, ()), (c, ())].into_iter().collect();
        let stranger = item_id_text(Uuid::from_u128(99));
        let lines = [
            json!({"item": item_id_text(a), "ab": "1", "ba": "2"}).to_string(),
            json!({"item": item_id_text(a), "ab": "2", "ba": "1"}).to_string(),
            json!({"item": item_id_text(b), "ab": "1", "ba": "1"}).to_string(),
            json!({"item": item_id_text(c), "error": "timeout"}).to_string(),
            json!({"item": stranger, "ab": "1", "ba": "2"}).to_string(),
            "not json".to_owned(),
        ];
        let (v, ignored) = read_output(lines.join("\n").as_bytes(), &known);
        assert_eq!(ignored, 3, "a repeat, an unknown item and a broken line");
        assert_eq!(v[0], (a, Verdict::Label(json!({"choice": "a"}))));
        assert_eq!(v[1], (b, Verdict::Dropped(judge::INCONSISTENT)));
        assert_eq!(v[2], (c, Verdict::Dropped(judge::FAILED)));
    }

    #[test]
    fn the_items_file_carries_no_secrets_and_one_line_per_item() {
        let items = vec![Pending {
            id: Uuid::from_u128(5),
            prompt: "p".into(),
            response_a: "a\nb".into(),
            response_b: "c".into(),
        }];
        let f = items_file(&items);
        assert_eq!(f.iter().filter(|b| **b == b'\n').count(), 1);
        let v: Value = serde_json::from_slice(&f[..f.len() - 1]).unwrap();
        assert_eq!(v["a"], "a\nb");
    }
}
