//! Resolve only project-owned, checked files. The caller cannot supply paths or URLs.
use super::*;
use crate::modules::models::{gates, store};
use mrl_agent::attempts::spec::{safe_name, InputSpec};
use mrl_domain::ids::{CheckpointId, ModelVersionId};

struct File {
    path: String,
    key: String,
    sha: Vec<u8>,
    size: i64,
}

pub(super) struct Source {
    pub inputs: Vec<InputSpec>,
    pub training_template: Option<String>,
    pub versions: Vec<Uuid>,
    pub checkpoint: Option<Uuid>,
}

impl Source {
    pub async fn recheck(&self, tx: &mut Tx, (org, project): Scope) -> Result<()> {
        for id in &self.versions {
            let version = store::lock_version(tx, *id)
                .await?
                .filter(|v| {
                    v.org_id == org
                        && v.project_id == project
                        && v.state == "READY"
                        && v.code_approved()
                })
                .ok_or_else(|| JobsError::not_found("version"))?;
            if !gates::source_eligible(tx, &version).await? {
                return Err(JobsError::illegal("This version has a checkpoint on hold."));
            }
        }
        if let Some(id) = self.checkpoint {
            sqlx::query(
                "SELECT c.id FROM checkpoints c JOIN runs r ON c.run_id=r.id AND
                 c.org_id=r.org_id
                 WHERE c.id=$1 AND c.org_id=$2 AND r.project_id=$3 AND c.state='COMMITTED' AND
                 c.safety_status<>'SUSPECT' FOR SHARE OF c",
            )
            .bind(id)
            .bind(org)
            .bind(project)
            .fetch_optional(&mut **tx)
            .await?
            .ok_or_else(|| JobsError::not_found("checkpoint"))?;
        }
        Ok(())
    }
}

fn checkpoint_base(id: Uuid, kind: Option<&str>, base: Option<Uuid>) -> Result<Uuid> {
    if kind == Some("adapter") {
        base.ok_or_else(|| invalid("An adapter needs a base model."))
    } else {
        Ok(id)
    }
}

impl Core {
    async fn training_template(
        &self,
        (org, project): Scope,
        v: &store::VersionRow,
    ) -> Result<Option<Vec<u8>>> {
        let training = if let Some(run) = v.source_ref["run_id"]
            .as_str()
            .and_then(|s| s.parse::<mrl_domain::ids::RunId>().ok())
        {
            sqlx::query_scalar::<_, Option<Vec<u8>>>(
                "SELECT mv.chat_template_sha256 FROM runs r JOIN model_versions mv ON
                     mv.id=r.base_model_version_id AND mv.org_id=r.org_id AND
                     mv.project_id=r.project_id WHERE r.id=$1 AND r.org_id=$2 AND r.project_id=$3",
            )
            .bind(run.as_uuid())
            .bind(org)
            .bind(project)
            .fetch_optional(self.db.pool())
            .await?
            .flatten()
        } else {
            None
        };
        Ok(training.or_else(|| v.chat_template_sha256.clone()))
    }

    async fn version(&self, (org, project): Scope, id: Uuid) -> Result<store::VersionRow> {
        let v = gates::ready_in(&self.db, org, project, id)
            .await?
            .filter(|v| v.code_approved())
            .ok_or_else(|| JobsError::not_found("ready version"))?;
        let acknowledged = store::acknowledged(&self.db, project, v.model_id).await?;
        if !v
            .license_sha256
            .as_ref()
            .is_some_and(|h| acknowledged.contains(h))
        {
            return Err(JobsError::illegal(
                "Acknowledge the model license in Models first.",
            ));
        }
        Ok(v)
    }

    async fn files(&self, id: Uuid) -> Result<Vec<File>> {
        Ok(store::files(&self.db, id)
            .await?
            .into_iter()
            .map(|f| File {
                path: f.path,
                key: f.object_key,
                sha: f.sha256,
                size: f.size_bytes,
            })
            .collect())
    }

    /// A licensed GGUF version, or the most recently completed GGUF export of
    /// the selected full version. Bind the session to one checked blob.
    pub(super) async fn gguf_source(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        scope @ (org, project): Scope,
        subject: &str,
    ) -> Result<Source> {
        let mv: ModelVersionId = scope::parse_id(subject, "model version")?;
        let v = self.version(scope, mv.as_uuid()).await?;
        let project_id = ProjectId::from_uuid(project).to_string();
        let storage_org = crate::modules::checkpoints::service::storage_org(org);
        let mut caller = ctx.clone().with_project(project_id.clone());
        caller.org = Some(storage_org.clone());
        state
            .authorize(
                &caller,
                "models.read",
                &scope::resource(
                    "model",
                    Some(mrl_domain::ids::ModelId::from_uuid(v.model_id).to_string()),
                    org,
                    project,
                ),
            )
            .await?;
        let choose = || invalid("Choose a single GGUF model or export this version to GGUF first.");
        let files = store::files(&self.db, v.id).await?;
        let manifest = store::files_hash(files.iter());
        if v.manifest_sha256.as_ref() != Some(&manifest)
            || v.weights_sha256 != store::weights_hash(&files)
        {
            return Err(choose());
        }
        let (key, sha256, size) = match v.kind.as_deref() {
            Some("inference_only") => {
                let mut files = files.into_iter().filter(|f| f.format == "gguf");
                let file = files.next().ok_or_else(choose)?;
                if files.next().is_some() || !safe_name(&file.path) || !file.path.ends_with(".gguf")
                {
                    return Err(choose());
                }
                (
                    file.object_key,
                    store::hex(&file.sha256),
                    u64::try_from(file.size_bytes).map_err(unavailable)?,
                )
            }
            Some("full_weights") => {
                let id: Uuid = sqlx::query_scalar(
                    "SELECT b.artifact_id FROM jobs j JOIN builtin_jobs b ON j.id=b.job_id
                     JOIN lineage_edges e ON e.org_id=$1 AND e.from_kind='mv' AND e.from_id=$2
                       AND e.relation='exported_as' AND e.to_kind='art' AND e.to_id=b.artifact_id
                     WHERE j.org_id=$3 AND j.project_id=$4 AND j.state='COMPLETED'
                       AND j.subject_ref->>'kind'='gguf' AND j.subject_ref->>'model_version_id'=$5
                       AND j.subject_ref->>'source_sha256'=$6 AND b.task IN ('gguf','quantize')
                     ORDER BY j.finished_at DESC, j.id DESC LIMIT 1",
                )
                .bind(&storage_org)
                .bind(v.id)
                .bind(org)
                .bind(project)
                .bind(subject)
                .bind(store::hex(&manifest))
                .fetch_optional(self.db.pool())
                .await?
                .ok_or_else(choose)?;
                let artifact = self
                    .store
                    .get(&storage_org, id)
                    .await
                    .map_err(unavailable)?
                    .filter(|a| {
                        a.project_id.as_deref() == Some(project_id.as_str())
                            && a.kind == "model"
                            && a.state == "COMMITTED"
                    })
                    .ok_or_else(|| JobsError::not_found("artifact"))?;
                state
                    .authorize(
                        &caller,
                        crate::modules::artifacts::READ,
                        &artifact.resource(&storage_org),
                    )
                    .await?;
                let (key, file) = self
                    .store
                    .download_source(&storage_org, &artifact, "model.gguf")
                    .await
                    .map_err(unavailable)?;
                if file.role != "weights" || file.format.as_deref() != Some("gguf") {
                    return Err(choose());
                }
                (key, file.sha256, file.size)
            }
            _ => return Err(choose()),
        };
        if !(1..=2 << 30).contains(&size) {
            return Err(invalid("Choose a GGUF file up to 2 GiB."));
        }
        let ticket = self
            .store
            .agent_ticket(
                &state.seams,
                &caller,
                &key,
                mrl_storage::TicketMethod::Get,
                size,
            )
            .await
            .map_err(unavailable)?;
        Ok(Source {
            inputs: vec![InputSpec {
                name: "model".into(),
                local_path: "model/model.gguf".into(),
                sha256,
                size,
                url: Some(ticket.url),
                expires_at: Some(ticket.expires_at),
                file: None,
                headers: ticket.headers,
            }],
            training_template: self
                .training_template(scope, &v)
                .await?
                .as_deref()
                .map(store::hex),
            versions: vec![v.id],
            checkpoint: None,
        })
    }

    pub(super) async fn source(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        scope @ (org, project): Scope,
        subject: &str,
    ) -> Result<Source> {
        let mut versions = vec![];
        let mut checkpoint = None;
        let (files, base, mut training_template) = if let Ok(mv) = subject.parse::<ModelVersionId>()
        {
            let v = self.version(scope, mv.as_uuid()).await?;
            versions.push(v.id);
            let adapter = v.kind.as_deref() == Some("adapter");
            (
                self.files(v.id).await?,
                if adapter {
                    Some(
                        v.base_model_version_id
                            .ok_or_else(|| invalid("An adapter needs a base model."))?,
                    )
                } else {
                    None
                },
                self.training_template(scope, &v).await?,
            )
        } else {
            let ckpt: CheckpointId = scope::parse_id(subject, "checkpoint")?;
            state
                .authorize(
                    ctx,
                    "checkpoints.read",
                    &scope::resource("checkpoint", Some(subject.into()), org, project),
                )
                .await?;
            let base: Uuid = sqlx::query_scalar(
                "SELECT r.base_model_version_id FROM checkpoints c JOIN runs r ON r.id=c.run_id
                 AND r.org_id=c.org_id
                 WHERE c.id=$1 AND c.org_id=$2 AND r.project_id=$3 AND c.state='COMMITTED' AND
                 c.safety_status<>'SUSPECT'",
            )
            .bind(ckpt.as_uuid())
            .bind(org)
            .bind(project)
            .fetch_optional(self.db.pool())
            .await?
            .ok_or_else(|| JobsError::not_found("checkpoint"))?;
            let row = self
                .checkpoints
                .require_full_verification(ckpt.as_uuid())
                .await?;
            checkpoint = Some(row.id);
            let v = self.version(scope, base).await?;
            versions.push(base);
            let files: Vec<_> = self
                .checkpoints
                .files(row.id)
                .await?
                .into_iter()
                .filter(|f| {
                    !matches!(
                        f.role.as_str(),
                        "optimizer" | "scheduler" | "rng" | "trainer_state" | "manifest"
                    )
                })
                .map(|f| File {
                    path: f.path,
                    key: f.object_key,
                    sha: f.sha256,
                    size: f.size_bytes,
                })
                .collect();
            let adapter = files.iter().any(|f| f.path == "adapter_config.json");
            let full = if adapter {
                Some(checkpoint_base(
                    base,
                    v.kind.as_deref(),
                    v.base_model_version_id,
                )?)
            } else {
                None
            };
            (files, full, v.chat_template_sha256)
        };
        let groups = if let Some(base) = base {
            let v = self.version(scope, base).await?;
            if v.kind.as_deref() != Some("full_weights") || v.quantization.is_some() {
                return Err(invalid("Choose an adapter with a full base model."));
            }
            versions.push(base);
            training_template = v.chat_template_sha256.or(training_template);
            vec![("model", self.files(base).await?), ("adapter", files)]
        } else {
            vec![("model", files)]
        };
        let mut inputs = vec![];
        let mut caller = ctx
            .clone()
            .with_project(ProjectId::from_uuid(project).to_string());
        caller.org = Some(crate::modules::checkpoints::service::storage_org(org));
        for (folder, files) in groups {
            if !files
                .iter()
                .any(|f| safe_name(&f.path) && f.path.ends_with(".safetensors"))
            {
                return Err(invalid(
                    "Choose a model or checkpoint with safetensor weights.",
                ));
            }
            for f in files {
                if !safe_name(&f.path)
                    || !matches!(
                        f.path.rsplit('.').next(),
                        Some("json" | "txt" | "model" | "safetensors" | "jinja" | "tiktoken")
                    )
                {
                    continue;
                }
                let size = u64::try_from(f.size).map_err(unavailable)?;
                let ticket = self
                    .store
                    .agent_ticket(
                        &state.seams,
                        &caller,
                        &f.key,
                        mrl_storage::TicketMethod::Get,
                        size,
                    )
                    .await
                    .map_err(unavailable)?;
                inputs.push(InputSpec {
                    name: folder.into(),
                    local_path: format!("{folder}/{}", f.path),
                    sha256: store::hex(&f.sha),
                    size,
                    url: Some(ticket.url),
                    expires_at: Some(ticket.expires_at),
                    file: None,
                    headers: ticket.headers,
                });
            }
        }
        versions.sort_unstable();
        versions.dedup();
        Ok(Source {
            inputs,
            training_template: training_template.as_deref().map(store::hex),
            versions,
            checkpoint,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continued_lora_checkpoint_uses_the_original_full_model() {
        let model = Uuid::now_v7();
        let adapter = Uuid::now_v7();
        assert_eq!(
            checkpoint_base(adapter, Some("adapter"), Some(model)).unwrap(),
            model
        );
        assert!(checkpoint_base(adapter, Some("adapter"), None).is_err());
        assert_eq!(
            checkpoint_base(model, Some("full_weights"), None).unwrap(),
            model
        );
    }
}
