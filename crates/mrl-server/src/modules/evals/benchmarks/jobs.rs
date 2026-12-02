//! What the benchmark jobs are given: staged uploads (copied into the project's storage when a
//! Solo upload sits in the local area, as P27 does), the Hub grant, the training sets'
//! leakage hashes, and the inputs of the import and scoring tasks.

use super::store::VersionRow;
use super::{Mapping, Resolved, Source, Spec, INPUT_PREFIX, SCRIPT};
use crate::app::AppState;
use crate::db::Db;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::modules::artifacts::{self, ArtifactStore, InputFile};
use crate::modules::builtin::BuiltinGrant;
use crate::modules::checkpoints::service::storage_org;
use crate::modules::evals::spec::{self, Metric};
use crate::modules::evals::{codes, EvalsError};
use crate::modules::jobs::{scope, JobsError};
use crate::modules::rewards::launch::StageError;
use crate::seams::{PrincipalKind, RequestContext};
use axum::http::StatusCode;
use mrl_domain::ids::{DatasetVersionId, ProjectId, RewardVersionId, SecretId, UploadId};
use serde_json::{json, Value};
use std::collections::HashSet;
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

fn storage(e: impl std::fmt::Display) -> EvalsError {
    EvalsError::Jobs(JobsError::Seam(crate::seams::SeamError::new(
        "storage",
        e.to_string(),
    )))
}

fn bad(path: &str, message: impl Into<String>, hint: impl Into<String>) -> EvalsError {
    let mut e = FieldError::new(path, ErrorCode::FieldValue, message, hint);
    e.code = codes::BENCHMARK_INVALID.to_string();
    EvalsError::fields(vec![e])
}

/// One staged input file.
pub fn input(name: &str, path: &str, key: String, sha256: String, size: u64) -> InputFile {
    InputFile {
        name: name.into(),
        local_path: format!("{name}/{path}"),
        key,
        sha256,
        size,
    }
}

/// Completed uploads of the project as the folder input `name`, with their sha256s. The
/// caller needs `uploads.write` on each (checked here, like P27's dataset uploads).
#[allow(clippy::too_many_arguments)]
pub async fn uploads(
    state: &AppState,
    db: &Db,
    store: &ArtifactStore,
    ctx: &RequestContext,
    (org, project): (Uuid, Uuid),
    ids: &[String],
    name: &str,
    at: &str,
) -> Result<(Vec<InputFile>, Vec<String>), EvalsError> {
    let target_org = storage_org(org);
    let caller_org = artifacts::org_of(ctx).map_err(storage)?;
    let local = ctx.principal.kind == PrincipalKind::LocalOwner;
    let project_text = ProjectId::from_uuid(project).to_string();
    let mut files = Vec::new();
    let mut shas = Vec::new();
    let mut names = HashSet::new();
    let mut seen = HashSet::new();
    for (i, raw) in ids.iter().enumerate() {
        let id: UploadId = raw
            .parse()
            .map_err(|_| bad(&format!("{at}/{i}"), "Use an upload id, `upl_…`.", ""))?;
        if !seen.insert(id.as_uuid()) {
            return Err(bad(
                at,
                "Each upload may appear only once.",
                "Remove the repeat.",
            ));
        }
        let row: Option<(String, String, i64, String, String, Option<String>)> = sqlx::query_as(
            "SELECT org_id, filename, size, sha256, state, blob_key FROM uploads
             WHERE id = $1 AND project_id = $2 AND (org_id = $3 OR ($4 AND org_id = $5))",
        )
        .bind(id.as_uuid())
        .bind(&project_text)
        .bind(&target_org)
        .bind(local)
        .bind(&caller_org)
        .fetch_optional(db.pool())
        .await?;
        let (from, filename, size, sha, status, key) =
            row.ok_or_else(|| JobsError::not_found("upload"))?;
        scope::authorize(
            state,
            ctx,
            "uploads.write",
            &scope::resource("upload", Some(raw.clone()), org, project),
        )
        .await?;
        let key = key.filter(|_| status == "COMPLETED").ok_or_else(|| {
            bad(
                &format!("{at}/{i}"),
                "Finish each upload before using it.",
                "Wait for the upload to complete.",
            )
        })?;
        let st = store.org_store(&target_org).await.map_err(storage)?;
        let blob = st.keys().blob(&sha).map_err(storage)?;
        st.keys().join(st.keys().prefix(), &filename).map_err(|_| {
            bad(
                &format!("{at}/{i}"),
                "An upload has an unsafe file name.",
                "",
            )
        })?;
        if filename.contains('/') || !names.insert(filename.to_ascii_lowercase()) {
            return Err(bad(
                at,
                "Use distinct plain file names for the uploads.",
                "Rename the files and upload them again.",
            ));
        }
        let size = u64::try_from(size).map_err(storage)?;
        if from != target_org {
            copy_into(store, &from, &st, &key, &blob, &sha, size).await?;
        } else if key != blob {
            return Err(storage("The upload does not point to its checked blob."));
        }
        shas.push(sha.clone());
        files.push(input(name, &filename, blob, sha, size));
    }
    Ok((files, shas))
}

async fn copy_into(
    store: &ArtifactStore,
    from: &str,
    target: &mrl_storage::Store,
    key: &str,
    destination: &str,
    sha: &str,
    size: u64,
) -> Result<(), EvalsError> {
    store
        .intend(target.keys().org_id(), destination, Some(sha))
        .await
        .map_err(storage)?;
    if crate::modules::uploads::blob_intact(target, destination, size, sha)
        .await
        .map_err(storage)?
    {
        return Ok(());
    }
    let source = store.org_store(from).await.map_err(storage)?;
    let scratch = store.scratch_dir().map_err(storage)?;
    let path = scratch.path().join("upload");
    let mut file = tokio::fs::File::create(&path).await.map_err(storage)?;
    let mut start = 0;
    while start < size {
        let end = (start + 4 * 1024 * 1024).min(size);
        let bytes = source.get_range(key, start..end).await.map_err(storage)?;
        file.write_all(&bytes).await.map_err(storage)?;
        start = end;
    }
    file.flush().await.map_err(storage)?;
    drop(file);
    if mrl_storage::sha256_file(&path).await.map_err(storage)? != (size, sha.to_owned()) {
        return Err(storage("The upload no longer matches its digest."));
    }
    store
        .put_blob(target, &path, destination, size, sha)
        .await
        .map_err(storage)
}

/// The `hub_import` grant for `secret` (the caller manages that secret).
pub async fn hub_grant(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    (org, project): (Uuid, Uuid),
    secret: &str,
) -> Result<BuiltinGrant, EvalsError> {
    let id: SecretId = secret
        .parse()
        .map_err(|_| bad("/source/secret_id", "Use a secret id, `sec_…`.", ""))?;
    let row: Option<(Option<String>, Vec<String>)> = sqlx::query_as(
        "SELECT project_id, allowed_uses FROM secrets_metadata WHERE org_id = $1 AND id = $2
         AND NOT deleting AND (project_id IS NULL OR project_id = $3)",
    )
    .bind(storage_org(org))
    .bind(id.as_uuid())
    .bind(ProjectId::from_uuid(project).to_string())
    .fetch_optional(db.pool())
    .await?;
    let (owner, uses) = row.ok_or_else(|| JobsError::not_found("secret"))?;
    scope::authorize(
        state,
        ctx,
        "secrets.manage",
        &crate::seams::Resource {
            kind: "secret".into(),
            id: Some(secret.into()),
            org: scope::org_text(org),
            project: owner,
        },
    )
    .await?;
    if !uses.iter().any(|u| u == "hub_import") {
        return Err(bad(
            "/source/secret_id",
            "The secret must allow hub_import.",
            "Pick a secret made for Hugging Face downloads.",
        ));
    }
    Ok(BuiltinGrant {
        secret: id,
        storage_org: None,
        allowed_use: "hub_import".into(),
        name: "HF_TOKEN".into(),
    })
}

/// The training sets' leakage hashes as `against_<n>` inputs, and the name → version map.
pub async fn against(db: &Db, owner: (Uuid, Uuid)) -> Result<(Value, Vec<InputFile>), EvalsError> {
    let mut map = serde_json::Map::new();
    let mut files = Vec::new();
    for (i, (id, key, sha, size)) in super::store::training_hashes(db, owner)
        .await?
        .into_iter()
        .enumerate()
    {
        let name = format!("against_{i}");
        map.insert(name.clone(), json!(DatasetVersionId::from_uuid(id)));
        files.push(input(
            &name,
            "content_hashes.txt",
            key,
            spec::hex(&sha),
            u64::try_from(size).unwrap_or_default(),
        ));
    }
    Ok((Value::Object(map), files))
}

/// The import task's `source` input.
pub fn source_input(source: &Source, grant: bool) -> Value {
    let token = |mut v: Value| {
        if grant {
            v["token_env"] = json!("MRL_CREDENTIAL_HF_TOKEN");
        }
        v
    };
    match source {
        Source::File { .. } => json!({"kind": "file"}),
        Source::Folder { .. } => json!({"kind": "folder"}),
        Source::Hf {
            repo,
            revision,
            config,
            split,
            ..
        } => token(json!({"kind": "hf", "repo": repo, "revision": revision,
                          "config": config, "split": split})),
        Source::LmevalYaml { yaml, revision, .. } => {
            token(json!({"kind": "lmeval_yaml", "yaml": yaml, "revision": revision}))
        }
    }
}

fn mapping_input(m: &Mapping) -> Value {
    let mut v = json!({"input": m.input});
    if let Some(r) = &m.reference {
        v["reference"] = json!(r);
    }
    if let Some(c) = &m.choices {
        v["choices"] = c.clone();
    }
    if let Some(i) = &m.id {
        v["id"] = json!(i);
    }
    if !m.meta.is_empty() {
        v["meta"] = json!(m.meta);
    }
    v
}

/// The import task's inputs (`mode`: `preview` or `import`).
pub fn import_inputs(spec: &Spec, mode: &str, grant: bool, against: Value) -> Value {
    let mut v = json!({
        "mode": mode,
        "source": source_input(&spec.source, grant),
        "max_rows": spec.max_rows.unwrap_or(super::MAX_ROWS),
    });
    if let Some(m) = &spec.mapping {
        v["mapping"] = mapping_input(m);
    }
    if mode == "import" {
        v["against"] = against;
    }
    v
}

fn stage_artifact(error: artifacts::Error) -> StageError {
    if error.status().is_client_error() && error.status() != StatusCode::CONFLICT {
        StageError::Gone(error.to_string())
    } else {
        StageError::Storage(error.to_string())
    }
}

/// The committed artifact `id` of `org`, or a plain reason it can't be used.
async fn committed(
    store: &ArtifactStore,
    org: &str,
    id: Uuid,
) -> Result<artifacts::Artifact, StageError> {
    store
        .get(org, id)
        .await
        .map_err(stage_artifact)?
        .filter(|a| a.state == "COMMITTED")
        .ok_or_else(|| StageError::Gone("the benchmark's files are no longer stored".into()))
}

/// A benchmark version's dataset folder as the folder input `name` (`dataset.json` and the
/// shards: what `DatasetAdapter` reads).
pub async fn folder(
    store: &ArtifactStore,
    org: &str,
    v: &VersionRow,
    name: &str,
) -> Result<Vec<InputFile>, StageError> {
    let id = v
        .artifact_id
        .ok_or_else(|| StageError::Gone("the benchmark version has no files yet".into()))?;
    let found = committed(store, org, id).await?;
    let mut out = Vec::new();
    for f in found.manifest["files"]
        .as_array()
        .cloned()
        .unwrap_or_default()
    {
        let path = f["path"].as_str().unwrap_or_default();
        if path != "dataset.json" && !path.starts_with("shards/") {
            continue;
        }
        let (key, file) = store
            .download_source(org, &found, path)
            .await
            .map_err(stage_artifact)?;
        out.push(input(name, path, key, file.sha256, file.size));
    }
    if !out.iter().any(|f| f.local_path.ends_with("/dataset.json")) {
        return Err(StageError::Gone(
            "the benchmark's folder has no dataset.json".into(),
        ));
    }
    Ok(out)
}

/// A benchmark version's scoring script as the input `name` (`<name>/score.py`).
pub async fn script(
    store: &ArtifactStore,
    org: &str,
    v: &VersionRow,
    name: &str,
) -> Result<InputFile, StageError> {
    let id = v
        .artifact_id
        .filter(|_| v.has_script)
        .ok_or_else(|| StageError::Gone("the benchmark version has no scoring script".into()))?;
    let found = committed(store, org, id).await?;
    let (key, file) = store
        .download_source(org, &found, SCRIPT)
        .await
        .map_err(stage_artifact)?;
    Ok(input(name, SCRIPT, key, file.sha256, file.size))
}

/// A sandboxed metric to score: its scoring-task input and the files it needs.
pub struct Scorer {
    /// The `metrics` entry of the scoring task.
    pub input: Value,
    /// Staged files (a script, a reward's code).
    pub files: Vec<InputFile>,
}

/// The scorer of sandboxed metric `m` (number `i`) of `task`, which reads benchmark version
/// `bench` when it has one. Reward versions must be PUBLISHED (or DEPRECATED, for runs made
/// before) in the project.
pub async fn scorer(
    db: &Db,
    store: &ArtifactStore,
    (org, project): (Uuid, Uuid),
    i: usize,
    task: &str,
    m: &Metric,
    bench: Option<&VersionRow>,
) -> Result<Scorer, StageError> {
    let storage_org = storage_org(org);
    match m.name.as_str() {
        "script" => {
            let bench = bench
                .ok_or_else(|| StageError::Gone("a script metric needs a benchmark".into()))?;
            let resolved = bench
                .resolved()
                .ok_or_else(|| StageError::Gone("the benchmark version isn't ready".into()))?;
            let name = format!("script_{i}");
            let file = script(store, &storage_org, bench, &name).await?;
            let [lo, hi] = resolved.scoring.range();
            Ok(Scorer {
                input: json!({"task": task, "metric": "script", "kind": "script", "code": name,
                              "range": [lo, hi]}),
                files: vec![file],
            })
        }
        "pass_at_k" => Ok(Scorer {
            input: json!({"task": task, "metric": "pass_at_k", "kind": "pass_at_k",
                "k": m.params.get("k").and_then(Value::as_u64).unwrap_or(1)}),
            files: Vec::new(),
        }),
        "reward" => {
            let id = m
                .params
                .get("reward_version_id")
                .and_then(Value::as_str)
                .and_then(|s| s.parse::<RewardVersionId>().ok())
                .ok_or_else(|| {
                    StageError::Gone("the reward metric names no reward version".into())
                })?;
            let v = crate::modules::rewards::store::version(db, id.as_uuid())
                .await
                .map_err(|e| StageError::Storage(e.to_string()))?
                .filter(|v| v.org_id == org && v.project_id == project)
                .ok_or_else(|| {
                    StageError::Gone(format!("reward version {id} isn't in this project"))
                })?;
            if !matches!(v.state.as_str(), "PUBLISHED" | "DEPRECATED") {
                return Err(StageError::Gone(format!(
                    "reward version {id} is {}; only published versions score",
                    v.state
                )));
            }
            let prefix = format!("reward_{i}");
            let files = crate::modules::rewards::launch::code_inputs(
                store,
                &storage_org,
                &v,
                &format!("{prefix}.code"),
                &format!("{prefix}/code"),
            )
            .await?;
            let entry =
                crate::modules::rewards::launch::spec_entry_at(&v, &format!("{prefix}/code"));
            Ok(Scorer {
                input: json!({"task": task, "metric": "reward", "kind": "reward",
                              "prefix": prefix, "reward": entry}),
                files,
            })
        }
        other => Err(StageError::Gone(format!(
            "{other} is not scored in the sandbox"
        ))),
    }
}

/// The dry-run job's inputs and files for READY-to-be version `v` with `resolved` scoring.
pub async fn dry_run(
    db: &Db,
    store: &ArtifactStore,
    v: &VersionRow,
    resolved: &Resolved,
) -> Result<(Value, Vec<InputFile>), StageError> {
    let org = storage_org(v.org_id);
    let mut files = folder(store, &org, v, "benchmark").await?;
    let mut metrics = Vec::new();
    for (i, m) in resolved.scoring.task_metrics().iter().enumerate() {
        if spec::is_sandboxed(m) {
            let s = scorer(
                db,
                store,
                (v.org_id, v.project_id),
                i,
                "benchmark",
                m,
                Some(v),
            )
            .await?;
            metrics.push(s.input);
            files.extend(s.files);
        } else {
            metrics.push(
                json!({"task": "benchmark", "metric": m.name, "kind": "builtin",
                                "params": m.params}),
            );
        }
    }
    let inputs = json!({"mode": "dry_run", "items": "benchmark", "dry_run_items": 5,
                        "metrics": metrics});
    Ok((inputs, files))
}

/// The staged name of a suite's `n`-th benchmark version.
pub fn staged_name(n: usize) -> String {
    format!("{INPUT_PREFIX}{n}")
}

/// A refusal for requests whose source can't be staged.
pub fn unavailable(why: impl Into<String>) -> EvalsError {
    EvalsError::Jobs(JobsError::Api(ApiError::new(
        ErrorCode::Unavailable,
        why.into(),
    )))
}
