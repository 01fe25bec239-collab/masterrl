//! The same project, pin and notice checks apply at every use of a managed policy.
use crate::db::{Db, Tx};
use crate::error::{ErrorCode, FieldError};
use crate::modules::artifacts::{InputFile, LOCAL_ORG};
use crate::modules::jobs::{
    scope, AttemptRow, JobRow, JobsError, ResolveError, SubmissionResolver, SubmitScope,
};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::providers;
use crate::modules::rewards::{hash::sha256_hex, store::VersionRow};
use crate::modules::runs::api::RunSubmission;
use crate::modules::scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement};
use crate::seams::{RequestContext, SeamError};
use axum::http::StatusCode;
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{ArtifactId, JobId, ModelVersionId, RewardVersionId};
use mrl_domain::resources::{RoleRequest, WorkloadRole};
use serde::Deserialize;
use serde_json::Value;
use uuid::Uuid;

const RM: &str = "builtin/learned_rm@1";
const JUDGE: &str = "judge/ai_judge@1";
const PURPOSE: &str = "judge_rewards";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Criterion {
    description: String,
    weight: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rubric {
    provider_id: String,
    criteria: Vec<Criterion>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    model_version_id: ModelVersionId,
    manifest_sha256: String,
    clip: Option<f64>,
}

pub(crate) fn managed_component(
    reference: &str,
    params: &Value,
    code: bool,
) -> Option<Result<String, &'static str>> {
    let source = match reference {
        JUDGE => include_bytes!(
            "../../../../../../python/mrl-rewards/src/mrl_rewards/builtin/ai_judge.py"
        )
        .as_slice(),
        RM => include_bytes!(
            "../../../../../../python/mrl-rewards/src/mrl_rewards/builtin/learned_rm.py"
        )
        .as_slice(),
        _ => return None,
    };
    if code {
        return Some(Err("Keep custom code separate from managed scorers."));
    }
    let valid = if reference == RM {
        serde_json::from_value::<Model>(params.clone()).is_ok_and(|m| {
            m.model_version_id.to_string() == params["model_version_id"]
                && m.manifest_sha256.len() == 64
                && m.manifest_sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
                && params
                    .get("clip")
                    .is_none_or(|_| m.clip.is_some_and(|v| (1e-6..=100.).contains(&v)))
        })
    } else {
        serde_json::from_value::<Rubric>(params.clone()).is_ok_and(|r| {
            providers::parse_provider_id(&r.provider_id)
                .is_some_and(|id| providers::provider_id_text(id) == r.provider_id)
                && (1..=16).contains(&r.criteria.len())
                && r.criteria.iter().all(|c| {
                    !c.description.trim().is_empty()
                        && c.description.chars().count() <= 1024
                        && (1e-6..=1e6).contains(&c.weight)
                })
        })
    };
    Some(if valid {
        Ok(sha256_hex(source))
    } else {
        Err("The model pin or judge rubric is invalid.")
    })
}

fn parts(policy: &Value) -> impl Iterator<Item = &Value> {
    policy["spec"]["components"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["use"] == JUDGE || c["use"] == RM)
}

pub(crate) fn managed(policy: &Value) -> bool {
    parts(policy).next().is_some()
}

pub(crate) fn reward_role() -> RoleRequest {
    RoleRequest {
        role: WorkloadRole::Reward,
        replicas: 1,
        gpu_count: 0,
        gpu: Default::default(),
        node_ids: vec![],
        cpu_millis: 1000,
        mem_bytes: 4 << 30,
    }
}

fn judge(policy: &Value) -> bool {
    parts(policy).any(|c| c["use"] == JUDGE)
}

async fn allow_judge_data(tx: &mut Tx, versions: &[Uuid]) -> Result<(), JobsError> {
    let blocked: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM unnest($1::uuid[]) src(id)
        LEFT JOIN dataset_versions v ON v.id=src.id
        WHERE v.id IS NULL OR dataset_version_is_restricted(v.id))",
    )
    .bind(versions)
    .fetch_one(&mut **tx)
    .await?;
    if blocked {
        return Err(JobsError::domain(crate::modules::datasets::codes::EXPORT_REFUSED,StatusCode::FORBIDDEN,
        "Restricted data cannot be sent to a judge. Choose an unrestricted dataset or a local reward model."));
    }
    Ok(())
}

async fn check_preview_data(tx: &mut Tx, request: &Value) -> Result<(), JobsError> {
    let Some(raw) = request
        .get("dataset_artifact_id")
        .or_else(|| request.pointer("/samples/dataset_artifact_id"))
    else {
        return Ok(());
    };
    let artifact = raw
        .as_str()
        .and_then(|id| id.parse::<ArtifactId>().ok())
        .ok_or_else(|| JobsError::not_found("dataset artifact"))?
        .as_uuid();
    // A built-in job can commit the artifact before updating its receipt.
    let name: Option<String> = sqlx::query_scalar(
        "SELECT name FROM artifacts WHERE id=$1 AND created_by='system:builtin'",
    )
    .bind(artifact)
    .fetch_optional(&mut **tx)
    .await?;
    let job = name
        .as_deref()
        .and_then(|n| n.split_once('-'))
        .and_then(|(j, _)| j.parse::<JobId>().ok())
        .map(|j| j.as_uuid());
    let versions=sqlx::query_scalar("SELECT id FROM dataset_versions WHERE artifact_id=$1
        UNION SELECT version_id FROM dataset_work WHERE job_id=$2
        UNION SELECT w.version_id FROM builtin_jobs b JOIN dataset_work w ON w.job_id=b.job_id WHERE b.artifact_id=$1")
        .bind(artifact).bind(job).fetch_all(&mut **tx).await?;
    allow_judge_data(tx, &versions).await
}

enum Use {
    Validate,
    Admit(Uuid),
    Launch(Uuid),
}

/// Use before publishing, under the reward version lock. Never infer consent from its author.
pub async fn check_publish(tx: &mut Tx, v: &VersionRow, who: &str) -> Result<(), JobsError> {
    check(tx, (v.org_id, v.project_id), &v.policy, who, Use::Validate).await
}

/// Save the admitting actor and exact notice hashes after a job ID is assigned.
pub async fn record_use(
    tx: &mut Tx,
    scope: &SubmitScope,
    job: Uuid,
    who: &str,
) -> Result<(), JobsError> {
    if let Some(id) = scope.reward_version_id {
        let owner = (scope.org_id, scope.project_id);
        let doc = policy(tx, id, owner).await?;
        if judge(&doc) {
            allow_judge_data(tx, &scope.dataset_version_ids).await?;
        }
        check(tx, owner, &doc, who, Use::Admit(job)).await?;
    }
    Ok(())
}

/// Check preview or comparison data before recording the provider use.
pub async fn record_preview(
    tx: &mut Tx,
    v: &VersionRow,
    job: Uuid,
    who: &str,
    request: &Value,
) -> Result<(), JobsError> {
    if judge(&v.policy) {
        check_preview_data(tx, request).await?;
    }
    check(
        tx,
        (v.org_id, v.project_id),
        &v.policy,
        who,
        Use::Admit(job),
    )
    .await
}

async fn check(
    tx: &mut Tx,
    (org, project): (Uuid, Uuid),
    policy: &Value,
    who: &str,
    action: Use,
) -> Result<(), JobsError> {
    let mut provider = None;
    for component in parts(policy) {
        let p = &component["params"];
        if component["use"] == JUDGE {
            let missing = || JobsError::not_found("judge provider");
            let id = p["provider_id"]
                .as_str()
                .and_then(providers::parse_provider_id)
                .ok_or_else(missing)?;
            if provider == Some(id) {
                continue;
            }
            if provider.replace(id).is_some_and(|prior| prior != id) {
                return Err(JobsError::domain(
                    crate::modules::rewards::codes::PARAMS_INVALID,
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "Use one judge provider per version. Compare providers in separate versions.",
                ));
            }
            let row=sqlx::query_as::<_,providers::api::Row>(
                "SELECT * FROM ai_providers WHERE id=$1 AND org_id=$2 AND project_id=$3 AND deleted_at IS NULL FOR SHARE")
                .bind(id).bind(org).bind(project).fetch_optional(&mut **tx).await?.ok_or_else(missing)?;
            if row.kind == "custom_command" {
                const COMMAND: mrl_domain::errors::ErrorCode =
                    match mrl_domain::errors::ErrorCode::new(
                        mrl_domain::errors::ErrorFamily::Rwd,
                        461,
                    ) {
                        Some(code) => code,
                        None => unreachable!(),
                    };
                return Err(JobsError::domain(COMMAND,StatusCode::UNPROCESSABLE_ENTITY,"Choose a web provider for the judge. Custom commands run only on the Solo core."));
            }
            let admitted = if let Use::Launch(job) = action {
                Some(sqlx::query_as::<_,(String,Value,Value)>("SELECT used_by,provider,notices FROM provider_uses
                    WHERE org_id=$1 AND project_id=$2 AND job_id=$3 AND provider_id=$4 AND use_kind='judge_rewards'
                    ORDER BY created_at DESC,id DESC LIMIT 1")
                    .bind(org).bind(project).bind(job).bind(id).fetch_optional(&mut **tx).await?.ok_or_else(missing)?)
            } else {
                None
            };
            let actor = admitted.as_ref().map_or(who, |a| a.0.as_str());
            let notices =
                providers::notices::statuses(tx, (id, &row.kind, row.open_weight), PURPOSE, actor)
                    .await?;
            if notices.iter().any(|s| !s.acknowledged) {
                return Err(JobsError::domain(
                    providers::codes::NOTICE_REQUIRED,
                    StatusCode::CONFLICT,
                    "Read and accept this provider's current judge notice before using it.",
                ));
            }
            let accepted=Value::Array(notices.into_iter().map(|s|serde_json::json!({"notice":s.notice.id,"version":s.notice.version,"text_sha256":s.notice.text_sha256})).collect());
            if let Some((_, snapshot, hashes)) = admitted {
                if snapshot != providers::api::snapshot(&row) || hashes != accepted {
                    return Err(JobsError::domain(providers::codes::NOTICE_REQUIRED,StatusCode::CONFLICT,
                    "The judge settings or notices changed. Check the provider and submit the job again."));
                }
            }
            if let Use::Admit(job) = action {
                providers::api::record_use(tx, &row, PURPOSE, Some(job), None, &accepted, who)
                    .await?;
            }
        } else {
            let missing = || JobsError::not_found("ready reward model");
            let model: Model = serde_json::from_value(p.clone()).map_err(|_| missing())?;
            sqlx::query("SELECT 1 FROM model_versions m WHERE id=$1 AND org_id=$2 AND project_id=$3
                AND state='READY' AND kind='full_weights' AND NOT requires_remote_code
                AND EXISTS (SELECT 1 FROM license_acknowledgements l WHERE l.org_id=m.org_id
                  AND l.project_id=m.project_id AND l.model_id=m.model_id AND l.license_text_sha256=m.license_sha256)
                AND encode(manifest_sha256,'hex')=$4 AND EXISTS(SELECT 1 FROM model_files f
                  WHERE f.model_version_id=m.id AND f.org_id=m.org_id AND f.path='preference.json') FOR SHARE")
                .bind(model.model_version_id.as_uuid()).bind(org).bind(project).bind(model.manifest_sha256)
                .fetch_optional(&mut **tx).await?.ok_or_else(missing)?;
        }
    }
    Ok(())
}

/// Resolver and launch contributor for managed reward versions.
pub struct Managed(pub Db);

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("managed rewards", e.to_string())
}
fn invalid(message: &str) -> ResolveError {
    ResolveError::Invalid(vec![FieldError::new(
        "/reward_version_id",
        ErrorCode::FieldValue,
        message,
        "Check the model version and accept any current judge notices.",
    )])
}
async fn policy(tx: &mut Tx, id: Uuid, owner: (Uuid, Uuid)) -> Result<Value, JobsError> {
    find_policy(tx, id, owner)
        .await?
        .ok_or_else(|| JobsError::not_found("reward version"))
}

async fn find_policy(
    tx: &mut Tx,
    id: Uuid,
    owner: (Uuid, Uuid),
) -> Result<Option<Value>, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT policy FROM reward_versions WHERE id=$1 AND org_id=$2 AND project_id=$3",
    )
    .bind(id)
    .bind(owner.0)
    .bind(owner.1)
    .fetch_optional(&mut **tx)
    .await
}

#[async_trait::async_trait]
impl SubmissionResolver for Managed {
    fn name(&self) -> &'static str {
        "managed-rewards"
    }
    async fn authorize(
        &self,
        _: &crate::app::AppState,
        ctx: &RequestContext,
        owner: (Uuid, Uuid),
        sub: &RunSubmission,
    ) -> Result<(), JobsError> {
        if let Some(id) = sub.reward_version_id {
            let mut tx = self.0.begin().await?;
            // RewardVersions validates missing and out-of-scope pins as field errors.
            if let Some(doc) = find_policy(&mut tx, id.as_uuid(), owner).await? {
                check(&mut tx, owner, &doc, &ctx.principal.id, Use::Validate).await?;
            }
        }
        Ok(())
    }
    async fn resolve(
        &self,
        scope: &mut SubmitScope,
        _: &Value,
        resolved: Value,
    ) -> Result<Value, ResolveError> {
        if let Some(id) = scope.reward_version_id {
            let mut tx = self.0.begin().await.map_err(seam)?;
            let doc = policy(&mut tx, id, (scope.org_id, scope.project_id))
                .await
                .map_err(seam)?;
            if managed(&doc) {
                let roles = &mut scope.resources.roles;
                if let Some(role) = roles.iter_mut().find(|r| r.role == WorkloadRole::Reward) {
                    if role.replicas != 1 || role.gpu_count != 0 {
                        return Err(ResolveError::Invalid(vec![FieldError::new(
                            "/resources/roles",ErrorCode::FieldValue,
                            "Managed reward scorers run on CPU only.",
                            "Use one Reward replica with gpu_count set to zero, or omit the Reward role.",
                        )]));
                    }
                    role.mem_bytes = role.mem_bytes.max(4 << 30);
                    role.cpu_millis = role.cpu_millis.max(1000);
                } else {
                    roles.push(reward_role());
                }
            }
        }
        Ok(resolved)
    }
    async fn record(
        &self,
        tx: &mut Tx,
        run: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        let org = scope::org_text(scope.org_id);
        let storage = org.as_deref().unwrap_or(LOCAL_ORG);
        if scope.kind == "TRAIN" && matches!(scope.algorithm_id.as_str(), "reward_model" | "dpo") {
            // Use the dataset the submitter actually pinned, including after a restart.
            let sources = sqlx::query_scalar::<_, Uuid>(
                "SELECT DISTINCT e.dataset_version_id
                FROM feedback_exports e JOIN feedback_rounds f ON f.task_id=e.task_id
                JOIN feedback_tasks t ON t.id=e.task_id AND t.org_id=e.org_id
                WHERE t.org_id=$1 AND t.project_id=$2 AND e.dataset_version_id=ANY($3)",
            )
            .bind(scope.org_id)
            .bind(scope.project_id)
            .bind(&scope.dataset_version_ids)
            .fetch_all(&mut **tx)
            .await
            .map_err(seam)?;
            for source in sources {
                LineageWriter::link(
                    tx,
                    storage,
                    NodeRef::new("run", run),
                    Relation::TrainedOn,
                    NodeRef::new("dsv", source),
                )
                .await
                .map_err(seam)?;
            }
        }
        let Some(id) = scope.reward_version_id else {
            return Ok(());
        };
        let owner = (scope.org_id, scope.project_id);
        let doc = policy(tx, id, owner).await.map_err(seam)?;
        if parts(&doc).next().is_none() {
            return Ok(());
        }
        for c in parts(&doc) {
            let p = &c["params"];
            let target = if c["use"] == RM {
                p["model_version_id"]
                    .as_str()
                    .and_then(|s| s.parse::<ModelVersionId>().ok())
                    .map(|v| NodeRef::new("mv", v.as_uuid()))
            } else {
                p["provider_id"]
                    .as_str()
                    .and_then(providers::parse_provider_id)
                    .map(|v| NodeRef::new("prv", v))
            }
            .ok_or_else(|| invalid("The reward reference is invalid."))?;
            if target.kind == "mv" {
                // Only follow an existing, scoped P26 promotion edge.
                let promoted = sqlx::query_as::<_, (Uuid, Uuid)>(
                    "SELECT k.run_id,k.id
                    FROM lineage_edges e JOIN checkpoints k ON k.id=e.from_id
                    JOIN runs r ON r.id=k.run_id AND r.org_id=k.org_id
                    WHERE e.org_id=$1 AND e.from_kind='ckpt' AND e.relation='promoted_to'
                      AND e.to_kind='mv' AND e.to_id=$2 AND r.org_id=$3 AND r.project_id=$4",
                )
                .bind(storage)
                .bind(target.id)
                .bind(owner.0)
                .bind(owner.1)
                .fetch_all(&mut **tx)
                .await
                .map_err(seam)?;
                for (origin, checkpoint) in promoted {
                    LineageWriter::link(
                        tx,
                        storage,
                        NodeRef::new("run", origin),
                        Relation::Produced,
                        NodeRef::new("ckpt", checkpoint),
                    )
                    .await
                    .map_err(seam)?;
                }
            }
            LineageWriter::link(
                tx,
                storage,
                NodeRef::new("rwdv", id),
                Relation::DerivedFrom,
                target,
            )
            .await
            .map_err(seam)?;
        }
        Ok(())
    }
}

/// Checks the actual stored pin before staging models or issuing grants.
pub(crate) struct ManagedLaunch {
    db: Db,
    grants: providers::admission::JudgeGrants,
}
impl ManagedLaunch {
    pub(crate) fn new(db: &Db, cfg: &crate::Config) -> Self {
        Self {
            db: db.clone(),
            grants: providers::admission::JudgeGrants::new(db, cfg),
        }
    }
}

#[async_trait::async_trait]
impl LaunchContributor for ManagedLaunch {
    fn name(&self) -> &'static str {
        "managed-reward-inputs"
    }
    async fn contribute(
        &self,
        job: &JobRow,
        attempt: &AttemptRow,
        placement: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if !matches!(job.kind.as_str(), "TRAIN" | "REWARD_PREVIEW")
            || plan.launch.job_spec_json.is_empty()
        {
            return Ok(());
        }
        let transient = |e: String| LaunchError::Transient(e);
        let bad = |why: &str| LaunchError::Fail(FailureClass::UserConfig, why.into());
        let mut spec: Value = serde_json::from_str(&plan.launch.job_spec_json)
            .map_err(|_| bad("Cannot read reward inputs."))?;
        let preview = job.kind == "REWARD_PREVIEW";
        let probe = crate::modules::submission::probe::probe_estimate(job);
        let allowed = if let Some(run) = job.run_id {
            sqlx::query_scalar::<_, bool>("SELECT rollout_archive_allowed($1,$2)")
                .bind(job.org_id)
                .bind(run)
                .fetch_one(self.db.pool())
                .await
                .map_err(|e| transient(e.to_string()))?
        } else {
            false
        };
        if !preview {
            spec["allow_reward_samples"] = serde_json::json!(allowed);
        }
        for slot in ["A", "B"] {
            let path = match (preview, slot) {
                (true, "A") => "/inputs/reward",
                (true, _) => "/inputs/other",
                (false, "A") => "/reward",
                _ => continue,
            };
            let Some(reward) = spec.pointer_mut(path) else {
                continue;
            };
            let name = if slot == "A" {
                "reward_model"
            } else {
                "reward_model_b"
            };
            if !managed(&reward["policy"]) {
                continue;
            }
            if preview {
                for role in &mut plan.launch.roles {
                    role.primary = role.kind == "service";
                }
            }
            if probe.is_none()
                && !plan
                    .launch
                    .roles
                    .iter()
                    .any(|role| role.kind == "reward" && !role.primary && role.count == 1)
            {
                return Err(bad("Reserve one Reward role beside the primary worker."));
            }
            let id = reward["version_id"]
                .as_str()
                .and_then(|s| s.parse::<RewardVersionId>().ok())
                .ok_or_else(|| bad("Choose a reward version."))?;
            let mut tx = self
                .db
                .begin()
                .await
                .map_err(|e| transient(e.to_string()))?;
            let owner = (job.org_id, job.project_id);
            let stored = policy(&mut tx, id.as_uuid(), owner)
                .await
                .map_err(|_| bad("Choose a reward from this project."))?;
            if let Some(estimate) = probe {
                let bound:bool=sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM resource_estimates
                    WHERE id=$1 AND job_id=$2 AND org_id=$3 AND project_id=$4 AND probe_spec->>'reward_version_id'=$5)")
                    .bind(estimate).bind(job.id).bind(owner.0).bind(owner.1).bind(id.to_string()).fetch_one(&mut *tx).await.map_err(|e|transient(e.to_string()))?;
                if preview
                    || job.run_id.is_some()
                    || !plan.launch.dry_run
                    || !bound
                    || stored != reward["policy"]
                {
                    return Err(bad("The settings check lost its reward version."));
                }
                check(&mut tx, owner, &stored, &job.created_by, Use::Validate)
                    .await
                    .map_err(|_| bad("Check the reward model or judge notices."))?;
                spec["managed_reward_probe"] = serde_json::json!(true);
                continue;
            }
            let bound:bool=sqlx::query_scalar("SELECT EXISTS (
                SELECT 1 FROM runs WHERE id=$1 AND org_id=$2 AND project_id=$3 AND reward_version_id=$4 AND NOT $5
                UNION ALL SELECT 1 FROM reward_reports WHERE job_id=$6 AND org_id=$2 AND project_id=$3
                    AND $5 AND CASE WHEN $7 THEN version_id ELSE other_version_id END=$4)")
                .bind(job.run_id).bind(owner.0).bind(owner.1).bind(id.as_uuid()).bind(preview)
                .bind(job.id).bind(slot=="A").fetch_one(&mut *tx).await.map_err(|e|transient(e.to_string()))?;
            if !bound || stored != reward["policy"] {
                return Err(bad("The reward policy changed."));
            }
            if judge(&stored) {
                let restricted = || {
                    bad("Restricted data cannot be sent to a judge. Choose an unrestricted dataset or a local reward model.")
                };
                if preview {
                    let request:Value=sqlx::query_scalar("SELECT request FROM reward_reports WHERE job_id=$1 AND org_id=$2 AND project_id=$3")
                        .bind(job.id).bind(owner.0).bind(owner.1).fetch_one(&mut *tx).await.map_err(|e|transient(e.to_string()))?;
                    check_preview_data(&mut tx, &request)
                        .await
                        .map_err(|_| restricted())?;
                } else if !allowed {
                    return Err(restricted());
                }
            }
            check(
                &mut tx,
                owner,
                &stored,
                &job.created_by,
                Use::Launch(job.id),
            )
            .await
            .map_err(|_| {
                bad("Check the reward model, judge settings and notices, then resubmit the job.")
            })?;
            if let Some(judge) = parts(&stored).find(|c| c["use"] == JUDGE) {
                let provider = judge["params"]["provider_id"]
                    .as_str()
                    .and_then(providers::parse_provider_id)
                    .ok_or_else(|| bad("Select a registered judge."))?;
                reward["judge_provider"] = self
                    .grants
                    .issue(job, attempt, placement, plan, slot, provider)
                    .await?;
            }
            drop(tx);
            for component in parts(&stored).filter(|c| c["use"] == RM) {
                let model: Model = serde_json::from_value(component["params"].clone())
                    .map_err(|_| bad("Invalid reward model."))?;
                let files = crate::modules::models::store::files(
                    &self.db,
                    model.model_version_id.as_uuid(),
                )
                .await
                .map_err(|e| transient(e.to_string()))?;
                for file in files {
                    plan.inputs.push(InputFile {
                        name: name.into(),
                        key: file.object_key,
                        sha256: crate::modules::models::store::hex(&file.sha256),
                        size: file.size_bytes.unsigned_abs(),
                        local_path: format!("{name}/{}", file.path),
                    });
                }
            }
        }
        plan.launch.job_spec_json = spec.to_string();
        Ok(())
    }
}
