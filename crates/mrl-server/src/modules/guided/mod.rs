//! Turns a training goal and project data into machine-specific training plans.

use crate::app::{AppState, ServerModule};
use crate::db::Db;
use crate::error::{ApiError, ErrorCode};
use crate::modules::engines::CapabilityValidator;
use crate::modules::estimates::Verdict;
use crate::modules::jobs::{scope, Chains, JobsError, Projects};
use crate::modules::preflight::{self, MachineFacts};
use crate::modules::runs::{api::default_resources, experiments::project_scope};
use crate::modules::submission::{api::check_for_ranking, resolve::methods, Ctx};
use crate::seams::RequestContext;
use axum::body::Bytes;
use axum::extract::State;
use axum::{routing::post, Extension, Json, Router};
use mrl_domain::ids::{DatasetVersionId, ModelVersionId, NodeId};
use mrl_domain::resources::GpuVendor;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use utoipa::OpenApi;
use uuid::Uuid;

#[allow(clippy::all)]
#[rustfmt::skip]
#[path = "../../../../../guidance/build/catalog.rs"]
mod catalog;

/// The project, training goal and one source of examples.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct GuidedPlanRequest {
    /// Project that owns the training inputs.
    pub project_id: String,
    /// A goal from the guidance catalog.
    pub goal_id: String,
    /// How to find the examples for the run.
    pub data: GuidedPlanData,
    /// Use this ready model instead of the smallest ready model in the project.
    pub base_model_version_id: Option<String>,
}

/// Exactly one source of training examples.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum GuidedPlanData {
    /// An existing project dataset version.
    Dataset {
        /// Its version ID.
        dataset_version_id: String,
    },
    /// A bundled example prepared in this project.
    Sample {
        /// The bundled sample ID.
        sample_id: String,
    },
    /// Examples prepared from a project template.
    Template {
        /// The template ID.
        template_id: String,
    },
}

/// An estimated range from the guidance catalog.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, utoipa::ToSchema)]
pub struct GuidedRange {
    /// Lower end of the estimate.
    pub min: f64,
    /// Upper end of the estimate.
    pub max: f64,
}

/// One recipe on one machine, or the machine to add if none is connected.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct GuidedPlan {
    /// Guidance recipe ID.
    pub recipe_id: String,
    /// Name of the recipe in plain words.
    pub title: String,
    /// Training algorithm ID.
    pub method: String,
    /// The engine that checked the plan, when available.
    pub engine: Option<String>,
    /// Machine this plan targets, if connected.
    pub node_id: Option<String>,
    /// Machine name or the kind of machine to add.
    pub machine: String,
    /// Recommended range in billions of parameters.
    pub model_size_billions: Option<GuidedRange>,
    /// Estimated runtime in minutes.
    pub minutes: Option<GuidedRange>,
    /// Estimated runtime setup download in GB.
    pub download_gb: Option<GuidedRange>,
    /// Whether the hardware profile was verified.
    pub verified: bool,
    /// Result of checking the inputs and machine.
    pub verdict: Verdict,
    /// What the plan does.
    pub explanation: String,
    /// How to address a problem, or what was checked.
    pub fix: String,
    /// The exact input to preflight and submit, when a model, data and machine are ready.
    #[schema(value_type = Option<crate::modules::runs::api::RunSubmission>)]
    pub submission: Option<Value>,
}

/// Ranked plans, best first. Compare the verdict for each machine before starting.
#[derive(Debug, Serialize, utoipa::ToSchema)]
pub struct GuidedPlanResponse {
    /// Plans in stable recommendation order.
    pub plans: Vec<GuidedPlan>,
}

/// The Guided planner, registered alongside run submission.
pub struct GuidedModule(Ctx);

impl GuidedModule {
    /// Reuses the same project directory, capability checks and submission rules as preflight.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        Self(Ctx {
            chains: Chains::registered(&db, config),
            projects: Projects::registered(&db),
            capability: Arc::new(CapabilityValidator::new(db.clone())),
            db,
            config: config.submission,
        })
    }
}

#[derive(OpenApi)]
#[openapi(
    paths(plan),
    components(schemas(
        GuidedPlanRequest,
        GuidedPlanData,
        GuidedPlanResponse,
        GuidedPlan,
        GuidedRange
    ))
)]
struct Doc;

impl ServerModule for GuidedModule {
    fn name(&self) -> &'static str {
        "guided"
    }

    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/guided/plan", post(plan))
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.0.clone()))
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
}

type CatalogValue = &'static catalog::Value;

fn value_error(path: &str, message: &str, hint: &str) -> JobsError {
    ApiError::validation(vec![crate::error::FieldError::new(
        path,
        ErrorCode::FieldValue,
        message,
        hint,
    )])
    .into()
}

#[utoipa::path(post, path = "/guided/plan", operation_id = "plan_guided", tag = "runs",
    request_body = GuidedPlanRequest,
    responses((status = 200, description = "Ranked training plans.", body = GuidedPlanResponse),
              (status = 403, description = "You cannot start runs in this project.", body = crate::error::Problem),
              (status = 404, description = "No such project or training input.", body = crate::error::Problem),
              (status = 422, description = "The goal or training input could not be used.", body = crate::error::Problem)))]
async fn plan(
    State(state): State<AppState>,
    Extension(ctx): Extension<Ctx>,
    req: RequestContext,
    bytes: Bytes,
) -> Result<Json<GuidedPlanResponse>, JobsError> {
    let body: GuidedPlanRequest = serde_json::from_slice(&bytes).map_err(|_| {
        ApiError::new(
            ErrorCode::BadBody,
            "Choose a training goal and one source of examples.",
        )
    })?;
    let (org, project) =
        project_scope(&state, &req, &ctx.projects, &body.project_id, "runs.submit").await?;
    let goal = catalog::goal(&body.goal_id).ok_or_else(|| {
        value_error(
            "/goal_id",
            "This training goal is unknown.",
            "Choose a goal from the list.",
        )
    })?;
    let dataset = dataset(&ctx.db, (org, project), body.data).await?;
    let model = model(&ctx.db, (org, project), body.base_model_version_id).await?;
    let machines = preflight::inventory(&ctx.db, org, None).await?;
    let mut plans = Vec::new();

    for recipe_id in goal
        .get("recipes")
        .into_iter()
        .flat_map(catalog::Value::as_list)
        .filter_map(catalog::Value::as_str)
    {
        let Some(recipe) = catalog::recipe(recipe_id) else {
            continue;
        };
        let Some(method) = recipe.str("method") else {
            continue;
        };
        let engines = methods(&ctx.db, Some(method), None, None).await?;
        let profiles = recipe
            .get("profiles")
            .map_or(&[][..], catalog::Value::as_list);
        if machines.is_empty() {
            let mut item = describe(recipe_id, recipe, profiles.first(), None, dataset.as_ref());
            item.fix = format!(
                "Connect a machine like this to check whether training fits on it. {}",
                item.fix
            )
            .trim_end()
            .into();
            plans.push(item);
            continue;
        }
        for (machine, runtime) in &machines {
            let capability = ctx.capability.on_machine(runtime);
            let candidate = Ctx {
                chains: ctx.chains.for_candidate(
                    &ctx.db,
                    &state.config,
                    capability.clone(),
                    machine,
                ),
                capability: Arc::new(capability),
                ..ctx.clone()
            };
            let hardware = hardware_options(machine);
            let mut found = false;
            for (family, gib, vendor) in hardware {
                let Some(profile) = best_profile(profiles, family, gib) else {
                    continue;
                };
                for engine in &engines {
                    if !engine.manifest["spec"]["runtime"]["environments"]
                        .as_array()
                        .is_some_and(|envs| {
                            envs.iter().any(|env| {
                                env.pointer("/accelerator/vendor")
                                    .and_then(Value::as_str)
                                    .unwrap_or("cpu")
                                    == family_vendor(family)
                            })
                        })
                    {
                        continue;
                    }
                    let mut item = describe(
                        recipe_id,
                        recipe,
                        Some(profile),
                        Some(machine),
                        dataset.as_ref(),
                    );
                    item.engine = Some(engine.engine_ref());
                    if let (Some(model), Some((dataset, _))) = (model, dataset) {
                        let mut resources = default_resources();
                        if let Some(role) = resources.roles.first_mut() {
                            role.node_ids = vec![NodeId::from_uuid(machine.node_id)];
                            role.gpu_count = u32::from(vendor.is_some());
                            role.gpu.vendor = vendor;
                            role.cpu_millis = 1000;
                            role.mem_bytes = 2 << 30;
                        }
                        let strategy = match recipe.str("peft") {
                            Some("lora") => "lora",
                            Some("qlora") => "qlora",
                            _ => "full",
                        };
                        let precision =
                            profile.str("precision").or_else(|| recipe.str("precision"));
                        let common = json!({
                            "engine": engine.engine_ref(),
                            "update_strategy": strategy,
                            "update": {"strategy": strategy},
                            "precision": precision.map(|setting| if setting == "nf4-bf16" { "bf16" } else { setting }),
                        });
                        let engine_settings =
                            recipe_settings(recipe, profile, engine.schema.as_ref());
                        let body = json!({
                            "name": goal.str("title").unwrap_or("Guided training"),
                            "algorithm_id": method,
                            "base_model_version_id": model,
                            "dataset_version_ids": [dataset],
                            "config": {"common": common, "engine": engine_settings},
                            "resources": resources,
                        });
                        let submission = serde_json::from_value(body.clone()).map_err(|e| {
                            crate::seams::SeamError::new(
                                "guided",
                                format!("could not read recipe settings: {e}"),
                            )
                        })?;
                        let checked = check_for_ranking(
                            &state,
                            &candidate,
                            &req,
                            (org, project),
                            &submission,
                            std::slice::from_ref(machine),
                        )
                        .await?;
                        if let Some(wall) = checked.estimate.wall_seconds {
                            item.minutes = Some(GuidedRange {
                                min: wall.lo / 60.0,
                                max: wall.hi / 60.0,
                            });
                        }
                        if let Some(issue) = checked.issues.iter().find(|i| {
                            matches!(
                                i.severity,
                                crate::modules::submission::api::IssueSeverity::Error
                            )
                        }) {
                            item.verdict = Verdict::DoesNotFit;
                            item.fix = format!("{} {}", issue.message, issue.hint)
                                .trim_end()
                                .into();
                        } else if let Some(preflight) = checked.preflight {
                            item.verdict = preflight.verdict;
                            item.fix = preflight.message;
                            item.submission = Some(body);
                        }
                    } else if model.is_none() {
                        item.fix =
                            "Import a ready model in Models, then check this plan again.".into();
                    } else {
                        item.fix =
                            "Prepare the examples in this project, then check this plan again."
                                .into();
                    }
                    found = true;
                    plans.push(item);
                }
            }
            if !found {
                let mut item = describe(
                    recipe_id,
                    recipe,
                    profiles.first(),
                    Some(machine),
                    dataset.as_ref(),
                );
                item.verdict = Verdict::DoesNotFit;
                item.fix = "No installed training engine offers this plan on this machine. Try another plan or add a machine like this one.".into();
                plans.push(item);
            }
        }
    }
    plans.sort_by_key(|p| rank(p.verdict));
    Ok(Json(GuidedPlanResponse { plans }))
}

fn rank(verdict: Verdict) -> u8 {
    match verdict {
        Verdict::Fits => 0,
        Verdict::Tight => 1,
        Verdict::Unknown => 2,
        Verdict::DoesNotFit => 3,
    }
}

fn catalog_range(range: &catalog::Value) -> Option<GuidedRange> {
    Some(GuidedRange {
        min: range.get("min")?.as_f64()?,
        max: range.get("max")?.as_f64()?,
    })
}

fn describe(
    recipe_id: &str,
    recipe: CatalogValue,
    profile: Option<&catalog::Value>,
    machine: Option<&MachineFacts>,
    dataset: Option<&(DatasetVersionId, Option<i64>)>,
) -> GuidedPlan {
    let hardware = profile.and_then(|p| catalog::hardware_profile(p.str("profile")?));
    let range = |key| {
        let r = profile?.get(key)?;
        Some(GuidedRange {
            min: r.get("min")?.as_f64()?,
            max: r.get("max")?.as_f64()?,
        })
    };
    let minutes = range("minutes_per_1k_samples")
        .zip(dataset.and_then(|d| d.1))
        .map(|(r, n)| {
            let thousands = n as f64 / 1000.0;
            GuidedRange {
                min: r.min * thousands,
                max: r.max * thousands,
            }
        });
    GuidedPlan {
        recipe_id: recipe_id.into(),
        title: recipe.str("name").unwrap_or(recipe_id).into(),
        method: recipe.str("method").unwrap_or(recipe_id).into(),
        engine: None,
        node_id: machine.map(|m| NodeId::from_uuid(m.node_id).to_string()),
        machine: machine
            .map(|m| m.hostname.as_str())
            .or_else(|| hardware.and_then(|h| h.str("name")))
            .unwrap_or("A training machine")
            .into(),
        model_size_billions: range("model_params_b"),
        minutes,
        download_gb: hardware
            .and_then(|h| match h.str("family")? {
                "nvidia" => Some("linux-nvidia"),
                "apple-silicon" => Some("macos-apple-silicon"),
                "cpu" => Some("cpu"),
                _ => None,
            })
            .and_then(|platform| {
                let task = if recipe.str("method") == Some("grpo") {
                    "grpo"
                } else {
                    recipe_id
                };
                catalog::requirement(task, platform)
            })
            .and_then(|r| r.get("download_gb"))
            .and_then(catalog_range),
        verified: hardware
            .and_then(|h| h.get("verified"))
            .and_then(catalog::Value::as_bool)
            .unwrap_or(false),
        verdict: Verdict::Unknown,
        explanation: recipe.str("summary").unwrap_or_default().into(),
        fix: hardware
            .and_then(|h| h.str("summary"))
            .unwrap_or_default()
            .into(),
        submission: None,
    }
}

fn hardware_options(machine: &MachineFacts) -> Vec<(&'static str, f64, Option<GpuVendor>)> {
    const GIB: f64 = (1_u64 << 30) as f64;
    let mut options = Vec::new();
    if let Some(vram) = machine
        .gpus
        .iter()
        .filter(|(vendor, _)| vendor == "nvidia")
        .map(|(_, vram)| *vram)
        .max()
    {
        options.push(("nvidia", vram as f64 / GIB, Some(GpuVendor::Nvidia)));
    }
    if let Some(unified) = machine.unified_bytes {
        options.push((
            "apple-silicon",
            unified as f64 / GIB,
            Some(GpuVendor::Apple),
        ));
    }
    options.push((
        "cpu",
        machine.ram_bytes.unwrap_or_default() as f64 / GIB,
        None,
    ));
    options
}

fn family_vendor(family: &str) -> &str {
    if family == "apple-silicon" {
        "apple"
    } else {
        family
    }
}

fn best_profile(
    profiles: &'static [catalog::Value],
    family: &str,
    gib: f64,
) -> Option<CatalogValue> {
    profiles
        .iter()
        .filter_map(|row| {
            let profile = catalog::hardware_profile(row.str("profile")?)?;
            let min = profile.get("memory_gb")?.get("min")?.as_f64()?;
            // The CPU profile describes a typical host. The dry run checks its actual RAM.
            (profile.str("family") == Some(family) && (family == "cpu" || gib >= min))
                .then_some((row, min))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(row, _)| row)
}

fn recipe_settings(
    recipe: CatalogValue,
    profile: CatalogValue,
    schema: Option<&Value>,
) -> Map<String, Value> {
    let mut settings = Map::new();
    let engine_schema = schema.and_then(|root| {
        let Some(engine) = root.pointer("/properties/engine") else {
            return Some(root);
        };
        engine["$ref"]
            .as_str()
            .and_then(|r| r.strip_prefix('#'))
            .and_then(|path| root.pointer(path))
            .or(Some(engine))
    });
    let accepts = |key: &str| {
        engine_schema
            .and_then(|s| s.get("properties"))
            .is_some_and(|p| p.get(key).is_some())
    };
    if let Some(catalog::Value::Map(entries)) = recipe.get("defaults") {
        for (name, value) in *entries {
            let key = match *name {
                "epochs" if !accepts(name) => "num_train_epochs",
                "max_seq_length" if !accepts(name) => "max_length",
                _ => name,
            };
            if accepts(key) {
                if let Some(number) = value.as_f64() {
                    let value = if number.fract() == 0.0 {
                        json!(number as i64)
                    } else {
                        json!(number)
                    };
                    settings.insert(key.into(), value);
                }
            }
        }
    }
    let batch = if accepts("per_device_batch_size") {
        "per_device_batch_size"
    } else {
        "per_device_train_batch_size"
    };
    if accepts("samples_every") {
        settings.insert("samples_every".into(), json!(10));
    }
    if accepts(batch) {
        if let Some(size) = profile
            .get("per_device_batch_size")
            .and_then(catalog::Value::as_f64)
        {
            settings.insert(batch.into(), json!(size as u32));
        }
    }
    settings
}

async fn dataset(
    db: &Db,
    (org, project): (Uuid, Uuid),
    data: GuidedPlanData,
) -> Result<Option<(DatasetVersionId, Option<i64>)>, JobsError> {
    let (id, name, explicit) = match data {
        GuidedPlanData::Dataset { dataset_version_id } => {
            let id: DatasetVersionId = scope::parse_id(&dataset_version_id, "dataset version")?;
            (Some(id.as_uuid()), None, true)
        }
        GuidedPlanData::Sample { sample_id } if sample_id == "example-chat" => {
            (None, Some("Guided sample chat"), false)
        }
        GuidedPlanData::Template { template_id } if template_id == "example-chat" => {
            (None, Some("Guided chat template"), false)
        }
        _ => {
            return Err(value_error(
                "/data",
                "The example set was not found.",
                "Choose a sample or template from the list.",
            ))
        }
    };
    let row: Option<(Uuid, Option<i64>)> = sqlx::query_as(
        "SELECT v.id, v.row_count FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id
         WHERE d.org_id = $1 AND d.project_id = $2 AND v.org_id = $1 AND d.deleted_at IS NULL
           AND v.state = 'READY' AND ($3::uuid IS NULL OR v.id = $3)
           AND ($4::text IS NULL OR (d.name = $4 AND v.schema_id = 'sft.messages.v1'))
         ORDER BY v.seq DESC, v.id LIMIT 1",
    )
    .bind(org)
    .bind(project)
    .bind(id)
    .bind(name)
    .fetch_optional(db.pool())
    .await?;
    if explicit && row.is_none() {
        return Err(JobsError::not_found("ready dataset version"));
    }
    Ok(row.map(|(id, n)| (DatasetVersionId::from_uuid(id), n)))
}

async fn model(
    db: &Db,
    (org, project): (Uuid, Uuid),
    id: Option<String>,
) -> Result<Option<ModelVersionId>, JobsError> {
    let id: Option<ModelVersionId> = id
        .as_deref()
        .map(|s| scope::parse_id(s, "model version"))
        .transpose()?;
    let row: Option<Uuid> = sqlx::query_scalar(
        "SELECT v.id FROM model_versions v
         WHERE v.org_id = $1 AND v.project_id = $2
           AND v.state = 'READY' AND v.kind = 'full_weights' AND ($3::uuid IS NULL OR v.id = $3)
         ORDER BY v.param_count NULLS LAST, v.id LIMIT 1",
    )
    .bind(org)
    .bind(project)
    .bind(id.map(|id| id.as_uuid()))
    .fetch_optional(db.pool())
    .await?;
    if id.is_some() && row.is_none() {
        return Err(JobsError::not_found("ready model version"));
    }
    Ok(row.map(ModelVersionId::from_uuid))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_uses_the_largest_profile_it_can_hold() {
        let recipe = catalog::recipe("sft-lora").unwrap();
        let profiles = recipe.get("profiles").unwrap().as_list();
        assert_eq!(
            best_profile(profiles, "nvidia", 11.5)
                .unwrap()
                .str("profile"),
            Some("nvidia-8gb")
        );
        assert!(best_profile(profiles, "nvidia", 2.0).is_none());
        assert_eq!(
            best_profile(profiles, "cpu", 7.0).unwrap().str("profile"),
            Some("cpu")
        );
        assert!(rank(Verdict::Fits) < rank(Verdict::Tight));
        assert!(rank(Verdict::Tight) < rank(Verdict::DoesNotFit));
    }
}
