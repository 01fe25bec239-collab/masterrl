//! Results of standalone HTTP provider jobs. Feedback owns runs and judge_label jobs.

use crate::db::Db;
use crate::modules::artifacts::{ArtifactStore, ArtifactsModule, InputFile};
use crate::modules::checkpoints::service::storage_org;
use crate::modules::jobs::{CompletionVerifier, JobRow, Rejection, Verification};
use crate::seams::SeamError;
use mrl_domain::ids::{ProjectId, ProviderId};
use mrl_storage::{ArtifactManifest, StorageError, Store};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    ProviderTest,
    ProviderGeneration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Subject {
    kind: Kind,
    provider_id: ProviderId,
}

pub(crate) struct ProviderResults {
    db: Db,
    store: Arc<ArtifactStore>,
}

impl ProviderResults {
    pub(crate) fn new(db: &Db, config: &crate::Config) -> Self {
        Self {
            db: db.clone(),
            store: ArtifactsModule::new(db.clone(), config).store(),
        }
    }
}

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("providers", e.to_string())
}

#[async_trait::async_trait]
impl CompletionVerifier for ProviderResults {
    fn name(&self) -> &'static str {
        "provider_results"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        if job.kind != super::work::GENERATE || job.run_id.is_some() {
            return Ok(Verification::Abstain);
        }
        let Ok(subject) =
            serde_json::from_value::<Subject>(job.subject_ref.clone().unwrap_or_default())
        else {
            return Ok(Verification::Abstain);
        };
        let probe = matches!(subject.kind, Kind::ProviderTest);
        let failed = || {
            Verification::Failed(Rejection::new(
                super::codes::OUTPUTS_UNUSABLE,
                None,
                "The provider job's result is missing or incomplete.",
            ))
        };
        let org = storage_org(job.org_id);
        let row: Option<(sqlx::types::Json<Vec<InputFile>>, Value)> = sqlx::query_as(
            "SELECT b.files, a.manifest FROM builtin_jobs b
             JOIN artifacts a ON a.id = b.artifact_id AND a.org_id = $2 AND a.project_id = $3
             WHERE b.job_id = $1 AND b.task = 'generate' AND b.upload_attempt_id = $4
               AND b.inputs->'provider'->>'id' = $5 AND b.inputs->'probe' = to_jsonb($6::boolean)
               AND a.state = 'COMMITTED' AND a.files_checked AND a.kind = 'dataset'",
        )
        .bind(job.id)
        .bind(&org)
        .bind(ProjectId::from_uuid(job.project_id).to_string())
        .bind(job.current_attempt_id)
        .bind(subject.provider_id.to_string())
        .bind(probe)
        .fetch_optional(self.db.pool())
        .await
        .map_err(seam)?;
        let Some((inputs, manifest)) = row else {
            return Ok(failed());
        };
        let Ok(manifest) = ArtifactManifest::from_json(manifest.to_string().as_bytes()) else {
            return Ok(failed());
        };
        let ([input], [file]) = (inputs.as_slice(), manifest.files.as_slice()) else {
            return Ok(failed());
        };
        if manifest.kind != mrl_storage::ArtifactKind::Dataset
            || input.name != "prompts"
            || file.path != "generations.jsonl"
            || file.role != "data"
            || file.format.as_deref().is_some_and(|f| f != "jsonl")
        {
            return Ok(failed());
        }
        let store = self.store.org_store(&org).await.map_err(seam)?;
        if input.key != store.keys().blob(&input.sha256).map_err(seam)? {
            return Ok(failed());
        }
        let mut ids = HashSet::new();
        if !checked_lines(&store, &input.sha256, input.size, |v| {
            let id = ids.len().to_string();
            ids.len() < 500 && v["id"] == id && ids.insert(id)
        })
        .await?
            || (probe && ids.len() != 1)
        {
            return Ok(failed());
        }
        let valid = checked_lines(&store, &file.sha256, file.size, |v| {
            if probe {
                return ids.remove("0") && v == serde_json::json!({"connected":true});
            }
            // Results arrive out of order. A failed call still has a slot in the file.
            v["sample"] == 0
                && v["id"].as_str().is_some_and(|id| ids.remove(id))
                && match (v.get("completion"), v.get("error")) {
                    (Some(Value::String(text)), None) => {
                        !text.trim().is_empty()
                            && ["tokens_in", "tokens_out"]
                                .iter()
                                .all(|key| v[key].is_null() || v[key].is_u64())
                    }
                    (None, Some(Value::String(code))) => matches!(
                        code.as_str(),
                        "MRL-LINK-390" | "MRL-QUOTA-390" | "MRL-VAL-390"
                    ),
                    _ => false,
                }
        })
        .await?;
        Ok(if valid && ids.is_empty() {
            Verification::Verified
        } else {
            failed()
        })
    }
}

// A batch can contain 500 responses of up to 4 MiB each. Check the committed
// content-addressed copy in chunks, bounding memory independently of batch size.
async fn checked_lines(
    store: &Store,
    sha: &str,
    size: u64,
    mut accept: impl FnMut(Value) -> bool,
) -> Result<bool, SeamError> {
    let key = store.keys().blob(sha).map_err(seam)?;
    match store.head(&key).await {
        Ok(info) if info.size == size && size > 0 => {}
        Ok(_) | Err(StorageError::NotFound { .. }) => return Ok(false),
        Err(e) => return Err(seam(e)),
    }
    let mut hash = Sha256::new();
    let mut line = Vec::new();
    let mut pos = 0;
    while pos < size {
        let end = size.min(pos + (4 << 20));
        let bytes = match store.get_range(&key, pos..end).await {
            Ok(bytes) => bytes,
            Err(StorageError::NotFound { .. }) => return Ok(false),
            Err(e) => return Err(seam(e)),
        };
        hash.update(&bytes);
        for part in bytes.split_inclusive(|&c| c == b'\n') {
            line.extend_from_slice(part);
            if line.len() > (5 << 20) {
                return Ok(false);
            }
            if part.ends_with(b"\n") {
                if !serde_json::from_slice(&line).is_ok_and(&mut accept) {
                    return Ok(false);
                }
                line.clear();
            }
        }
        pos = end;
    }
    Ok(
        (line.is_empty() || serde_json::from_slice(&line).is_ok_and(accept))
            && crate::modules::datasets::store::hex(&hash.finalize()) == sha,
    )
}
