//! The L0 capability matcher: engine × method × model × dataset × hardware × settings.
//!
//! [`check`] is a pure function of one engine version's manifest and a [`Request`]. It runs
//! the checks of Doc 05 §18 in order and collects every problem: method present → dataset
//! schema per role → required inputs → model family → update strategy, precision and
//! parallelism → hardware (engine environments, connected machines, probe results) → the
//! method's config schema and pinned fields → the manifest's `constraints[]`. Maturity policy
//! and resume compatibility are not checked here (no workspace policy or checkpoint input yet).
//!
//! The submitted config has two blocks: `common` (platform settings) and `engine` (the
//! engine's own block, checked against the method's config schema). From `common` the matcher
//! reads `update.strategy` (legacy `update_strategy`, default `full`), `precision`,
//! `parallelism` (default `single`),
//! `teacher_model_version_id` and `engine` (an engine name or `name@version`, used by the
//! caller to pick candidates).

use super::codes::CapabilityRejection as Cap;
use super::manifest::{EngineManifest, Environment, HardwareClass};
use crate::errors::ErrorCode;
use crate::ids::{GpuId, NodeId};
use crate::resources::{Platform, ResourceRequest, RoleRequest, WorkloadRole};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Codes this part adds (guidance/fragments/errors/p24.yaml).
pub mod codes {
    use crate::errors::{ErrorCode, ErrorFamily};

    /// The engine can't train with this update strategy, precision or parallelism.
    pub const SETTING_UNSUPPORTED: ErrorCode = ErrorCode::known(ErrorFamily::Cap, 240);
    /// The engine version has not passed a probe on this hardware class yet.
    pub const NOT_PROBED: ErrorCode = ErrorCode::known(ErrorFamily::Cap, 241);
    /// The method needs an input (reward, teacher) the run doesn't have.
    pub const INPUT_MISSING: ErrorCode = ErrorCode::known(ErrorFamily::Cap, 242);
    /// The dataset's schema is not one the method accepts.
    pub const DATASET_SCHEMA: ErrorCode = ErrorCode::known(ErrorFamily::Cap, 243);
    /// The model family is not one the method trains.
    pub const MODEL_FAMILY: ErrorCode = ErrorCode::known(ErrorFamily::Cap, 244);
    /// No connected machine has the requested hardware class.
    pub const NO_MACHINE: ErrorCode = ErrorCode::known(ErrorFamily::Cap, 245);
    /// No model version with this id is registered for the org.
    pub const MODEL_UNKNOWN: ErrorCode = ErrorCode::known(ErrorFamily::Model, 240);
    /// No dataset version with this id is registered for the org.
    pub const DATASET_UNKNOWN: ErrorCode = ErrorCode::known(ErrorFamily::Data, 240);
    /// A config value is not accepted (reused from the base catalog).
    pub const FIELD_VALUE: ErrorCode = ErrorCode::known(ErrorFamily::Val, 3);
}

/// What the model registry knows about a model version (Doc 05 §12.4, reduced `ModelInfo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelFacts {
    /// The selected model version is a trained adapter over its original base.
    #[serde(default)]
    pub is_adapter: bool,
    /// `decoder`, `decoder-moe`, `encoder`, `encoder-decoder` or `vlm`.
    pub family: String,
    /// Mixture of experts.
    #[serde(default)]
    pub is_moe: bool,
    /// Parameter count.
    #[serde(default)]
    pub params: Option<f64>,
    /// Ships a chat template.
    #[serde(default)]
    pub has_chat_template: bool,
    /// Needs custom code to load.
    #[serde(default)]
    pub requires_remote_code: bool,
    /// The workspace approved the custom code at this exact model revision.
    #[serde(default)]
    pub remote_code_approved: bool,
}

/// What the dataset registry knows about a dataset version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetFacts {
    /// Canonical schema id, like `sft.messages.v1`.
    pub schema: String,
    /// Row count, if known.
    #[serde(default)]
    pub rows: Option<u64>,
    /// Read as a stream (no known length).
    #[serde(default)]
    pub streaming: bool,
}

/// A record the request names: not named at all, named but unknown, or found.
#[derive(Debug, Clone, PartialEq)]
pub enum Lookup<T> {
    /// Not part of the request (capability listing without it).
    NotGiven,
    /// Named, but no such record exists for the caller.
    Missing,
    /// Found.
    Found(T),
}

/// Which hardware the run asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wanted {
    /// One class.
    Class(HardwareClass),
    /// Any GPU maker.
    AnyGpu,
    /// Anything (capability listing).
    Any,
}

/// The hardware part of a request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareRequest {
    /// Class.
    pub wanted: Wanted,
    /// GPUs per machine.
    pub gpus: u32,
    /// Machines.
    pub nodes: u32,
    /// Smallest GPU memory, in GiB.
    pub gpu_mem_gib: Option<f64>,
}

/// The eligible hardware on one connected node.
#[derive(Debug, Clone)]
pub struct Machine {
    /// The connected node, used for role pins and scheduler placement.
    pub node_id: NodeId,
    /// Node platform from inventory.
    pub platform: Option<Platform>,
    /// CPU architecture from inventory.
    pub arch: String,
    /// Present, healthy devices.
    pub devices: Vec<Device>,
}

/// A present, healthy accelerator.
#[derive(Debug, Clone)]
pub struct Device {
    /// The inventory device, also used by the scheduler.
    pub id: GpuId,
    /// Device class.
    pub class: HardwareClass,
    /// Available physical memory in bytes.
    pub memory: u64,
    /// Device architecture capability, such as 8.0.
    pub compute_capability: Option<String>,
    /// Driver version reported in inventory.
    pub driver: Option<String>,
}

/// The inventory a role may use after runtime, probe and constraint checks.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleFit {
    /// Matching machines, including CPU-only hosts.
    pub nodes: BTreeSet<NodeId>,
    /// Matching GPUs on those machines.
    pub devices: BTreeSet<GpuId>,
}

impl RoleFit {
    fn include(&mut self, fit: &Fit) {
        if let Some(node) = fit.node_id {
            self.nodes.insert(node);
            self.devices.extend(fit.devices.iter().map(|d| d.id));
        }
    }

    fn intersect(&mut self, other: &Self) {
        self.nodes.retain(|n| other.nodes.contains(n));
        self.devices.retain(|d| other.devices.contains(d));
    }
}

/// Kept separate from explicit pins, which also describe cross-node topology.
pub type Placement = BTreeMap<WorkloadRole, RoleFit>;

#[derive(Clone, Default)]
struct Fit {
    node_id: Option<NodeId>,
    devices: Vec<Device>,
    class: Option<HardwareClass>,
    accelerator: Option<String>,
    compute_capability: Option<String>,
    gpu_mem_gib: Option<f64>,
    gpus: u32,
}

fn version(s: &str) -> Option<Vec<u32>> {
    let mut parts = s
        .split('.')
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()
        .ok()?;
    while parts.last() == Some(&0) {
        parts.pop();
    }
    Some(parts)
}

impl Machine {
    /// Hardware classes on this machine.
    pub fn classes(&self) -> impl Iterator<Item = HardwareClass> + '_ {
        std::iter::once(HardwareClass::Cpu).chain(self.devices.iter().map(|d| d.class))
    }

    /// Whether this machine can host an engine runtime of this class.
    pub fn supports(&self, manifest: &EngineManifest, class: HardwareClass) -> bool {
        self.fits(manifest, class, None, None, None).is_some()
    }

    fn fits(
        &self,
        manifest: &EngineManifest,
        class: HardwareClass,
        gpus: Option<u32>,
        role: Option<&RoleRequest>,
        environment: Option<&str>,
    ) -> Option<Fit> {
        if role.is_some_and(|r| !r.node_ids.is_empty() && !r.node_ids.contains(&self.node_id)) {
            return None;
        }
        if role
            .and_then(|r| r.gpu.platform)
            .is_some_and(|p| Some(p) != self.platform)
        {
            return None;
        }
        let hw = manifest.spec.hardware.as_ref();
        // A GPU runtime needs the machine's exact OS and CPU; a processor-only one does not
        // (its uv lock resolves on the machine), so an unknown platform still runs on CPU.
        let target = match self.platform {
            Some(p) => Some(p),
            None if class == HardwareClass::Cpu => None,
            None => return None,
        };
        if let Some(p) = target {
            let os = match p {
                Platform::Linux | Platform::Wsl2 => "linux",
                Platform::Windows => "windows",
                Platform::AppleSilicon => "macos",
            };
            if hw.is_some_and(|h| {
                h.os.as_ref()
                    .is_some_and(|allowed| !allowed.iter().any(|o| o == os))
                    || (p == Platform::Wsl2 && h.wsl2 == Some(false))
                    || (p == Platform::AppleSilicon && h.apple_silicon == Some(false))
            }) {
                return None;
            }
        }
        let arch = match self.arch.as_str() {
            "x86_64" => "amd64",
            "aarch64" => "arm64",
            other => other,
        };
        let platform = target.map(|p| {
            let target_os = match p {
                Platform::Linux | Platform::Wsl2 => "linux",
                Platform::Windows => "windows",
                Platform::AppleSilicon => "darwin",
            };
            format!("{target_os}/{arch}")
        });
        manifest
            .spec
            .runtime
            .environments
            .iter()
            .filter(|e| {
                (class == HardwareClass::Cpu || platform.as_deref() == Some(e.platform.as_str()))
                    && environment.is_none_or(|id| id == e.id)
                    && e.accelerator
                        .as_ref()
                        .map_or(HardwareClass::Cpu, |a| a.vendor)
                        == class
            })
            .find_map(|e| {
                self.fit_environment(
                    e,
                    class,
                    gpus,
                    role,
                    hw.and_then(|h| h.min_gpus)
                        .unwrap_or(1)
                        .max(1)
                        .max(role.map_or(0, |r| r.gpu_count)),
                )
            })
    }

    fn fit_environment(
        &self,
        env: &Environment,
        class: HardwareClass,
        gpus: Option<u32>,
        role: Option<&RoleRequest>,
        minimum: u32,
    ) -> Option<Fit> {
        if class == HardwareClass::Cpu {
            return Some(Fit {
                node_id: Some(self.node_id),
                class: Some(class),
                accelerator: Some(class.as_str().into()),
                ..Fit::default()
            });
        }
        let accelerator = env.accelerator.as_ref()?;
        let gpus = gpus.unwrap_or(minimum);
        let enough = |observed: Option<&str>, required: Option<&str>| {
            required.is_none_or(|needed| {
                version(needed).is_some_and(|needed| {
                    observed
                        .and_then(version)
                        .is_some_and(|observed| observed >= needed)
                })
            })
        };
        let mut devices: Vec<_> = self
            .devices
            .iter()
            .filter(|d| {
                d.class == class
                    && d.memory >= role.and_then(|r| r.gpu.min_vram_bytes).unwrap_or(0)
                    && enough(d.driver.as_deref(), accelerator.min_driver.as_deref())
                    && enough(
                        d.compute_capability.as_deref(),
                        accelerator.min_compute_capability.as_deref(),
                    )
            })
            .collect();
        devices.sort_by_key(|d| {
            std::cmp::Reverse((
                version(d.compute_capability.as_deref().unwrap_or_default()),
                d.memory,
            ))
        });
        let selected = devices.get(..usize::try_from(gpus).ok()?)?;
        let memory = selected.iter().map(|d| d.memory).min();
        let capability = selected.last().and_then(|d| d.compute_capability.clone());
        Some(Fit {
            node_id: Some(self.node_id),
            devices: devices.into_iter().cloned().collect(),
            class: Some(class),
            accelerator: Some(accelerator.runtime.as_ref().map_or_else(
                || class.as_str().to_owned(),
                |runtime| format!("{}-{runtime}", class.as_str()),
            )),
            compute_capability: capability,
            gpu_mem_gib: memory.map(|v| v as f64 / (1u64 << 30) as f64),
            gpus,
        })
    }
}

/// One question for the matcher.
#[derive(Debug, Clone)]
pub struct Request {
    /// Method id.
    pub algorithm: String,
    /// The resolved config (`{common, engine}`); `None` checks no settings (capability listing).
    pub config: Option<Value>,
    /// The base model.
    pub model: Lookup<ModelFacts>,
    /// Datasets in submission order: the first trains, the rest evaluate.
    pub datasets: Vec<Lookup<DatasetFacts>>,
    /// A reward version is attached.
    pub reward_attached: bool,
    /// Scoped, published reward policy. Omitted for requests that only list capabilities.
    pub reward_policy: Option<Value>,
    /// Requested hardware.
    pub hardware: HardwareRequest,
    /// Hardware classes of the machines the run could use now.
    pub available: BTreeSet<HardwareClass>,
    /// Live machine inventory, when available.
    pub machines: Option<Vec<Machine>>,
    /// Full role requirements for submissions.
    pub resources: Option<ResourceRequest>,
    /// Explicit reference, critic and teacher lookups (omitted reference and critic use the base).
    pub model_signals: BTreeMap<String, Lookup<ModelFacts>>,
    /// Rollout engine settings were supplied.
    pub rollout: bool,
}

impl Request {
    /// The explicit rollout mode, when the submission names one.
    pub fn rollout_mode(&self) -> Option<&str> {
        self.config.as_ref()?.pointer("/rollout/mode")?.as_str()
    }
}

/// One engine version as the matcher sees it.
#[derive(Debug, Clone, Copy)]
pub struct Engine<'a> {
    /// Its manifest.
    pub manifest: &'a EngineManifest,
    /// Its inlined config schemas, by path.
    pub schemas: &'a BTreeMap<String, Value>,
    /// Hardware classes where a probe passed.
    pub enabled: &'a BTreeSet<HardwareClass>,
}

/// One problem found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Problem {
    /// Catalog code.
    pub code: ErrorCode,
    /// JSON Pointer into the submission, like `/config/common/update_strategy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// What is wrong, in plain words.
    pub message: String,
    /// What to do, when the manifest gave one (`constraints[].error.hint`); otherwise the
    /// catalog's steps for `code` apply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl Problem {
    fn new(code: ErrorCode, path: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            code,
            path: path.map(str::to_owned),
            message: message.into(),
            hint: None,
        }
    }
}

/// The settings the matcher reads from `config.common`.
struct Settings<'a> {
    update: &'a str,
    precision: Option<&'a str>,
    parallelism: &'a str,
}

fn text(value: Option<&Value>) -> Result<Option<&str>, ()> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(()),
    }
}

/// Check explicit aliases before a preset or schema can supply a strategy.
pub fn strategy_conflict(config: &Value) -> Option<Problem> {
    let legacy = config
        .pointer("/common/update_strategy")
        .filter(|v| !v.is_null())?;
    let update = config.pointer("/common/update").filter(|v| !v.is_null())?;
    (!update.is_object() || update.get("strategy").is_some_and(|v| !v.is_null() && v != legacy))
        .then(|| Problem::new(
            codes::FIELD_VALUE,
            Some("/config/common/update_strategy"),
            "Use one update strategy. Set common.update.strategy and remove common.update_strategy.",
        ))
}

/// Whether the listing can offer QLoRA on its connected machines.
pub fn offers_qlora(engine: Engine<'_>, req: &Request) -> bool {
    !hardware_matches(engine, req, "qlora", &mut Vec::new()).is_empty()
}

/// What the matcher decides for `engine` and `req`: no problems means it can run.
pub fn check(engine: Engine<'_>, req: &Request) -> Vec<Problem> {
    check_with_placement(engine, req).err().unwrap_or_default()
}

/// Check once and keep every compatible placement for a resolved job.
pub fn check_with_placement(engine: Engine<'_>, req: &Request) -> Result<Placement, Vec<Problem>> {
    let m = engine.manifest;
    let name = &m.metadata.display_name;
    let Some(algo) = m.algorithm(&req.algorithm) else {
        // Doc 05 §18 row 1 has its own code.
        let code = if req.algorithm == "ppo" && m.metadata.name == "trl" {
            Cap::PpoUnavailableOnTrl.code()
        } else {
            Cap::NoEngineForMethod.code()
        };
        return Err(vec![Problem::new(
            code,
            Some("/algorithm_id"),
            format!("{name} has no method `{}`.", req.algorithm),
        )]);
    };
    let mut out = Vec::new();

    // Datasets, per role.
    for (i, d) in req.datasets.iter().enumerate() {
        let path = format!("/dataset_version_ids/{i}");
        match d {
            Lookup::NotGiven => {}
            Lookup::Missing => out.push(Problem::new(
                codes::DATASET_UNKNOWN,
                Some(&path),
                "The app has no record of this dataset version.",
            )),
            Lookup::Found(f) => {
                let schemas = &algo.requires.dataset_schemas;
                let (role, allowed) = if i == 0 || schemas.eval.is_empty() {
                    (
                        if i == 0 { "training" } else { "evaluation" },
                        &schemas.train,
                    )
                } else {
                    ("evaluation", &schemas.eval)
                };
                if !allowed.contains(&f.schema) {
                    // Doc 05 §18 row 2 has its own code.
                    let code = if algo.id == "dpo" && f.schema == "sft.messages.v1" {
                        Cap::DpoNeedsPreferencePairs.code()
                    } else {
                        codes::DATASET_SCHEMA
                    };
                    out.push(Problem::new(
                        code,
                        Some(&path),
                        format!(
                            "{} needs {role} data in {}, but this dataset is {}.",
                            algo.display_name,
                            allowed.join(" or "),
                            f.schema
                        ),
                    ));
                }
            }
        }
    }

    let inline_rollout = match req.rollout_mode() {
        Some("hf") => Some("hf-generate"),
        Some("colocate") => Some("vllm-colocate"),
        _ => None,
    }
    .is_some_and(|provider| {
        m.spec
            .capabilities
            .rollout
            .providers
            .iter()
            .any(|p| p == provider)
    });

    // Inputs the method needs.
    let common = req
        .config
        .as_ref()
        .and_then(|c| c.get("common"))
        .and_then(Value::as_object);
    if algo.requires.signals.reward == "required" && !req.reward_attached {
        // Doc 05 §18 row 3 has its own code.
        let code = if algo.id == "grpo" {
            Cap::GrpoNeedsReward.code()
        } else {
            codes::INPUT_MISSING
        };
        out.push(Problem::new(
            code,
            Some("/reward_version_id"),
            format!(
                "{} learns from a reward, but this run has none.",
                algo.display_name
            ),
        ));
    }
    if req.config.is_some() {
        let signals = &algo.requires.signals;
        for (signal, required, path, inherited) in [
            (
                "reference",
                &signals.reference,
                "/config/inputs/reference_model_version_id",
                true,
            ),
            (
                "critic",
                &signals.critic,
                "/config/inputs/critic_model_version_id",
                true,
            ),
            (
                "teacher",
                &signals.teacher,
                "/config/common/teacher_model_version_id",
                false,
            ),
        ] {
            match req.model_signals.get(signal) {
                Some(Lookup::Missing) => out.push(Problem::new(
                    codes::MODEL_UNKNOWN,
                    Some(path),
                    "The app has no record of this model version.",
                )),
                Some(Lookup::Found(f)) => check_model_policy(f, m, path, &mut out),
                _ if required == "required" && !inherited => out.push(Problem::new(
                    codes::INPUT_MISSING,
                    Some(path),
                    format!("{} needs a {signal} model.", algo.display_name),
                )),
                _ => {}
            }
        }
        let has_peer = req.resources.as_ref().is_some_and(|resources| {
            resources
                .roles
                .iter()
                .any(|r| r.role == WorkloadRole::Rollout)
        });
        if !inline_rollout
            && (signals.rollout_engine == "required" || req.rollout)
            && (!req.rollout || !has_peer)
        {
            out.push(Problem::new(
                codes::INPUT_MISSING,
                Some("/config/rollout"),
                "Give this run rollout settings and resources for its rollout role.",
            ));
        }
        if req
            .datasets
            .iter()
            .any(|d| matches!(d, Lookup::Found(f) if f.streaming))
            && !req
                .config
                .as_ref()
                .and_then(|c| {
                    c.pointer("/common/max_steps")
                        .or_else(|| c.pointer("/engine/max_steps"))
                })
                .and_then(Value::as_u64)
                .is_some_and(|n| n > 0)
        {
            out.push(Problem::new(
                Cap::StreamingNeedsStepLimit.code(),
                Some("/config/common/max_steps"),
                "Set a positive step limit for a streaming dataset.",
            ));
        }
    }

    // The model.
    match &req.model {
        Lookup::NotGiven => {}
        Lookup::Missing => out.push(Problem::new(
            codes::MODEL_UNKNOWN,
            Some("/base_model_version_id"),
            "The app has no record of this model version.",
        )),
        Lookup::Found(f) => {
            check_model_policy(f, m, "/base_model_version_id", &mut out);
            let families = &algo.requires.model_families;
            if !families.is_empty() && !families.contains(&f.family) {
                let code = if f.family == "encoder" {
                    Cap::EncoderOnlyModel.code()
                } else {
                    codes::MODEL_FAMILY
                };
                out.push(Problem::new(
                    code,
                    Some("/base_model_version_id"),
                    format!(
                        "{} trains {} models; this model is {}.",
                        algo.display_name,
                        families.join(" or "),
                        f.family
                    ),
                ));
            }
        }
    }

    // Update strategy, precision, parallelism.
    let caps = &m.spec.capabilities;
    let mut settings = Settings {
        update: "full",
        precision: None,
        parallelism: "single",
    };
    if let Some(config) = &req.config {
        out.extend(strategy_conflict(config));
        let field = |key| common.and_then(|c| c.get(key));
        let (update_key, update) = config
            .pointer("/common/update/strategy")
            .filter(|v| !v.is_null())
            .map_or(("update_strategy", field("update_strategy")), |v| {
                ("update/strategy", Some(v))
            });
        for (key, value, slot) in [
            (update_key, update, 0),
            ("precision", field("precision"), 1),
            ("parallelism", field("parallelism"), 2),
        ] {
            match text(value) {
                Err(()) => out.push(Problem::new(
                    codes::FIELD_VALUE,
                    Some(&format!("/config/common/{key}")),
                    format!("`{key}` must be text, like the names in the method's settings."),
                )),
                Ok(None) => {}
                Ok(Some(v)) => match slot {
                    0 => settings.update = v,
                    1 => settings.precision = Some(v),
                    _ => settings.parallelism = v,
                },
            }
        }
        let updates = algo
            .supports
            .update_strategies
            .as_ref()
            .unwrap_or(&caps.update_strategies);
        if !updates.iter().any(|u| u == settings.update) {
            out.push(Problem::new(
                codes::SETTING_UNSUPPORTED,
                Some(&format!("/config/common/{update_key}")),
                format!(
                    "{} with {name} can't use the `{}` update strategy. It can use: {}.",
                    algo.display_name,
                    settings.update,
                    updates.join(", ")
                ),
            ));
        } else if settings.update == "qlora"
            && !caps
                .quantized_training
                .iter()
                .any(|q| matches!(q.as_str(), "bnb-4bit" | "mlx-4bit"))
        {
            out.push(Problem::new(
                codes::SETTING_UNSUPPORTED,
                Some(&format!("/config/common/{update_key}")),
                format!("{name} lists QLoRA but does not declare bnb-4bit or mlx-4bit training."),
            ));
        }
        // `auto` lets the engine choose from its own list.
        if let Some(p) = settings.precision.filter(|p| *p != "auto") {
            if !caps.precision.iter().any(|x| x == p) {
                out.push(Problem::new(
                    codes::SETTING_UNSUPPORTED,
                    Some("/config/common/precision"),
                    format!(
                        "{name} can't train in `{p}`. It can use: {}.",
                        caps.precision.join(", ")
                    ),
                ));
            }
        }
        let parallel = algo
            .supports
            .parallelism
            .as_ref()
            .unwrap_or(&caps.parallelism);
        if !parallel.iter().any(|x| x == settings.parallelism) {
            out.push(Problem::new(
                codes::SETTING_UNSUPPORTED,
                Some("/config/common/parallelism"),
                format!(
                    "{} with {name} can't use `{}` parallelism. It can use: {}.",
                    algo.display_name,
                    settings.parallelism,
                    parallel.join(", ")
                ),
            ));
        }
    }
    if req.hardware.nodes > 1 {
        let parallel = algo
            .supports
            .parallelism
            .as_ref()
            .unwrap_or(&caps.parallelism);
        if !caps.multi_node
            || settings.parallelism == "single"
            || parallel.iter().all(|p| p == "single")
        {
            out.push(Problem::new(
                Cap::SingleMachineOnly.code(),
                Some("/resources"),
                format!(
                    "{} with {name} runs on one machine; this run asks for {}.",
                    algo.display_name, req.hardware.nodes
                ),
            ));
        }
    }

    // Hardware.
    let mut hardware = hardware_matches(engine, req, settings.update, &mut out);
    let mut placement = Placement::new();
    check_topology(m, req, inline_rollout, &mut placement, &mut out);

    // Config schema and pinned fields.
    if let Some(config) = &req.config {
        let block = config.get("engine").cloned().unwrap_or_else(|| json!({}));
        if let Some(form) = &algo.config {
            if let Some(schema) = engine.schemas.get(&form.schema) {
                // A schema for the whole config (`common` and `engine` blocks, like TRL's)
                // checks the config; one for the engine block alone checks `config.engine`.
                let whole = ["common", "engine"]
                    .iter()
                    .any(|k| schema["properties"].get(k).is_some());
                let (doc, at) = if whole {
                    (config.clone(), "/config")
                } else {
                    (block.clone(), "/config/engine")
                };
                match jsonschema::draft202012::new(schema) {
                    Ok(v) => out.extend(v.iter_errors(&doc).map(|e| {
                        Problem::new(
                            codes::FIELD_VALUE,
                            Some(&format!("{at}{}", e.instance_path().as_str())),
                            format!(
                                "This setting doesn't fit {}: {}.",
                                algo.display_name,
                                e.masked()
                            ),
                        )
                    })),
                    // Checked when the bundle was read; a schema that still fails can't
                    // vouch for any config.
                    Err(_) => out.push(Problem::new(
                        codes::FIELD_VALUE,
                        Some("/config/engine"),
                        format!(
                            "{name}'s settings form for {} can't be used.",
                            algo.display_name
                        ),
                    )),
                }
            }
        }
        for (key, pinned) in &algo.switch {
            if block.get(key).is_some_and(|v| v != pinned) {
                out.push(Problem::new(
                    Cap::FieldLocked.code(),
                    Some(&format!("/config/engine/{}", escape(key))),
                    format!(
                        "`{key}` is fixed to {pinned} for {}; it is what makes the method what it is.",
                        algo.display_name
                    ),
                ));
            }
        }

        // constraints[] over the validation document.
        let constraints: Vec<_> = m
            .spec
            .constraints
            .iter()
            .filter(|c| c.applies_to.iter().any(|a| a == &req.algorithm))
            .map(|c| (c, jsonschema::draft202012::new(&c.schema)))
            .collect();
        let mut best = None;
        // With no physical fit still report config errors, but never admit a
        // synthetic fit as an alternative to a machine that failed a constraint.
        if hardware.is_empty() {
            hardware.push(Fit::default());
        }
        hardware.retain_mut(|fit| {
            if constraints.is_empty() {
                return true;
            }
            let mut doc = document(req, config, fit);
            let mut problems = Vec::new();
            for (c, validator) in &constraints {
                let ok = validator.as_ref().is_ok_and(|v| v.is_valid(&doc));
                if !ok {
                    problems.push(Problem {
                        code: c.error.code,
                        path: None,
                        message: c.error.message.clone(),
                        hint: Some(c.error.hint.clone()),
                    });
                }
            }
            if problems.is_empty() {
                // The document describes the strongest requested set. A spare
                // GPU must also pass if it lowers either hardware minimum.
                let mut index = 0;
                fit.devices.retain(|d| {
                    index += 1;
                    if index <= fit.gpus {
                        return true;
                    }
                    let memory = d.memory as f64 / (1u64 << 30) as f64;
                    doc["hardware"]["gpu_mem_gib"] =
                        json!(fit.gpu_mem_gib.map_or(memory, |m| m.min(memory)));
                    doc["hardware"]["compute_capability"] = json!(d.compute_capability);
                    constraints
                        .iter()
                        .all(|(_, v)| v.as_ref().is_ok_and(|v| v.is_valid(&doc)))
                });
                return true;
            }
            if best
                .as_ref()
                .is_none_or(|previous: &Vec<Problem>| problems.len() < previous.len())
            {
                best = Some(problems);
            }
            false
        });
        if hardware.is_empty() {
            out.extend(best.unwrap_or_default());
        }
    }
    if out.is_empty() && req.machines.is_some() {
        if let Some(main) = main_role(req) {
            let mut eligible = RoleFit::default();
            for fit in &hardware {
                eligible.include(fit);
            }
            if let Some(host) = placement.get(&main.role) {
                eligible.intersect(host);
            }
            if eligible.nodes.len() < main.replicas as usize {
                out.push(Problem::new(
                    Cap::NoEngineForHardware.code(),
                    Some("/resources"),
                    "Too few machines meet all the requirements for this role.",
                ));
            }
            placement.insert(main.role, eligible);
        }
    }
    // <mrl:capability-rules P38> P38 rule calls (push to `out`) go right below this line.
    crate::capability::rl_rules::check(req, &mut out);
    if m.metadata.name == "trl" {
        crate::capability::rl_rules::check_trl_launch(req, &mut out);
        out.extend(crate::capability::rl_rules::check_trl_reward(req));
    }
    // <mrl:capability-rules P42> P42 rule calls (push to `out`) go right below this line.
    if m.metadata.name == "trl" {
        crate::capability::preference_rules::check(req, algo, &mut out);
    }
    // <mrl:capability-rules P46> P46 rule calls (push to `out`) go right below this line.
    // <mrl:capability-rules P47> P47 rule calls (push to `out`) go right below this line.
    if m.metadata.name == "verl"
        && req
            .config
            .as_ref()
            .and_then(|c| c.pointer("/inputs/critic_model_version_id"))
            .is_some_and(|v| !v.is_null())
    {
        out.push(Problem::new(
            codes::FIELD_VALUE,
            Some("/config/inputs/critic_model_version_id"),
            "Remove the separate critic model. CPU PPO trains its own value head.",
        ));
    }
    // Third-party versions receive their machine allowlist from the installation
    // service. The P24 host-class result alone is insufficient, even on retry.
    if m.metadata.name.starts_with("ext-") {
        let probed = |node: &crate::ids::NodeId| {
            engine
                .schemas
                .get("__mrl_nodes")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|ids| ids.iter().any(|id| id == &node.as_uuid().to_string()))
        };
        for fit in placement.values_mut() {
            fit.nodes.retain(probed);
        }
        if !hardware
            .iter()
            .any(|fit| fit.node_id.as_ref().is_some_and(probed))
            || placement.values().any(|fit| fit.nodes.is_empty())
        {
            out.push(Problem::new(
                Cap::NoEngineForHardware.code(),
                Some("/resources"),
                "This adapter has not passed its check on a matching machine.",
            ));
        }
    }
    // <mrl:capability-rules P48> P48 rule calls (push to `out`) go right below this line.
    if out.is_empty() {
        Ok(placement)
    } else {
        Err(out)
    }
}

fn main_role(req: &Request) -> Option<&RoleRequest> {
    let roles = &req.resources.as_ref()?.roles;
    roles
        .iter()
        .find(|r| r.role == WorkloadRole::Trainer)
        .or_else(|| roles.first())
}

/// The first Apple trainer environment on macOS, in the same order as launch.
fn mlx_trainer_environment(m: &EngineManifest) -> Option<&str> {
    let trainers: BTreeSet<_> = m
        .spec
        .runtimes
        .iter()
        .filter(|r| r.role == "trainer")
        .map(|r| r.runtime_ref.as_str())
        .collect();
    m.spec
        .runtime
        .environments
        .iter()
        .find(|e| {
            (trainers.is_empty() || trainers.contains(e.id.as_str()))
                && e.platform.starts_with("darwin/")
                && e.accelerator
                    .as_ref()
                    .is_some_and(|a| a.vendor == HardwareClass::Apple)
        })
        .filter(|e| {
            e.platform == "darwin/arm64"
                && e.accelerator
                    .as_ref()
                    .is_some_and(|a| a.runtime.as_deref() == Some("mlx"))
        })
        .map(|e| e.id.as_str())
}

/// Checks the hardware request and returns the eligible machine fits.
fn hardware_matches(
    engine: Engine<'_>,
    req: &Request,
    update: &str,
    out: &mut Vec<Problem>,
) -> Vec<Fit> {
    let m = engine.manifest;
    let name = &m.metadata.display_name;
    let hw = &req.hardware;
    let path = Some("/resources");
    let classes: Vec<HardwareClass> = match hw.wanted {
        Wanted::Class(c) => vec![c],
        Wanted::AnyGpu => vec![
            HardwareClass::Nvidia,
            HardwareClass::Amd,
            HardwareClass::Apple,
        ],
        Wanted::Any => HardwareClass::ALL.to_vec(),
    };
    let runnable = m.hardware_classes();
    let qlora = update == "qlora";
    let formats = &m.spec.capabilities.quantized_training;
    let bnb = qlora && formats.iter().any(|q| q == "bnb-4bit");
    let mlx = qlora && formats.iter().any(|q| q == "mlx-4bit");
    let mlx_environment = mlx.then(|| mlx_trainer_environment(m)).flatten();
    let fits: Vec<HardwareClass> = classes
        .iter()
        .copied()
        .filter(|c| {
            runnable.contains(c)
                && (!qlora
                    || (bnb && *c == HardwareClass::Nvidia)
                    || (mlx_environment.is_some() && *c == HardwareClass::Apple))
        })
        .collect();
    let wanted_words = match hw.wanted {
        Wanted::Class(c) => c.describe().to_owned(),
        Wanted::AnyGpu => "a GPU".to_owned(),
        Wanted::Any => "any machine".to_owned(),
    };
    if fits.is_empty() {
        let message = if mlx {
            let supported = if bnb {
                "an Apple Silicon Mac with an MLX trainer runtime or an NVIDIA GPU with bitsandbytes"
            } else {
                "an Apple Silicon Mac with an MLX trainer runtime"
            };
            format!("QLoRA with {name} needs {supported}; this run asks for {wanted_words}.")
        } else if qlora && classes.iter().any(|c| runnable.contains(c)) {
            format!("QLoRA trains with 4-bit bitsandbytes, which needs an NVIDIA GPU; this run asks for {wanted_words}.")
        } else {
            format!(
                "{name} has no setup for {wanted_words}. It runs on: {}.",
                runnable
                    .iter()
                    .map(|c| c.describe())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        out.push(Problem::new(Cap::NoEngineForHardware.code(), path, message));
        return Vec::new();
    }
    if let Some(h) = &m.spec.hardware {
        if hw.wanted != Wanted::Any && fits.iter().all(|c| *c != HardwareClass::Cpu) {
            if let Some(min) = h.min_gpus.filter(|min| hw.gpus < *min) {
                out.push(Problem::new(
                    Cap::NoEngineForHardware.code(),
                    path,
                    format!(
                        "{name} needs at least {min} GPU(s) per machine; this run asks for {}.",
                        hw.gpus
                    ),
                ));
            }
            if let Some(max) = h.max_gpus.filter(|max| hw.gpus > *max) {
                out.push(Problem::new(
                    Cap::NoEngineForHardware.code(),
                    path,
                    format!(
                        "{name} uses at most {max} GPU(s) per machine; this run asks for {}.",
                        hw.gpus
                    ),
                ));
            }
        }
    }
    let connected: Vec<HardwareClass> = fits
        .iter()
        .copied()
        .filter(|c| req.available.contains(c))
        .collect();
    if connected.is_empty() {
        out.push(Problem::new(
            codes::NO_MACHINE,
            path,
            format!("No connected machine has {wanted_words} for {name} to use."),
        ));
        return Vec::new();
    }
    let trainer = main_role(req);
    let mut physical = Vec::new();
    for class in &connected {
        let environment = mlx_environment.filter(|_| *class == HardwareClass::Apple);
        let matches = req.machines.as_ref().map_or_else(
            || {
                if environment.is_some() || trainer.is_some_and(|r| !r.node_ids.is_empty()) {
                    return Vec::new();
                }
                vec![Fit {
                    class: Some(*class),
                    accelerator: Some(class.as_str().into()),
                    gpus: hw.gpus,
                    gpu_mem_gib: hw.gpu_mem_gib,
                    ..Fit::default()
                }]
            },
            |machines| {
                machines
                    .iter()
                    .filter_map(|machine| {
                        machine.fits(
                            m,
                            *class,
                            (hw.wanted != Wanted::Any).then_some(hw.gpus),
                            trainer,
                            environment,
                        )
                    })
                    .collect()
            },
        );
        if matches.len() >= usize::try_from(hw.nodes).unwrap_or(usize::MAX)
            || req.machines.is_none()
        {
            physical.extend(matches);
        }
    }
    if physical.is_empty() {
        out.push(Problem::new(Cap::NoEngineForHardware.code(), path,
            format!("No connected machine setup meets {name}'s runtime and this run's hardware requirements.")));
        return Vec::new();
    }
    physical.retain(|f| f.class.is_some_and(|c| engine.enabled.contains(&c)));
    if physical.is_empty() {
        out.push(Problem::new(
            codes::NOT_PROBED,
            path,
            format!(
                "{name} hasn't passed its check on {} yet.",
                connected
                    .iter()
                    .map(|c| c.describe())
                    .collect::<Vec<_>>()
                    .join(" or ")
            ),
        ));
    }
    physical
}

fn check_model_policy(
    f: &ModelFacts,
    manifest: &EngineManifest,
    path: &str,
    out: &mut Vec<Problem>,
) {
    if f.requires_remote_code
        && (manifest.spec.capabilities.trust_remote_code == "never" || !f.remote_code_approved)
    {
        out.push(Problem::new(
            Cap::ModelBlockedByPolicy.code(),
            Some(path),
            format!(
                "{} cannot load a model that requires custom code.",
                manifest.metadata.display_name
            ),
        ));
    }
}

fn workload(kind: &str) -> WorkloadRole {
    match kind {
        "trainer" => WorkloadRole::Trainer,
        "rollout_server" => WorkloadRole::Rollout,
        "reward_exec" | "scorer" => WorkloadRole::Reward,
        "ray_head" => WorkloadRole::RayHead,
        "ray_worker" => WorkloadRole::RayWorker,
        _ => WorkloadRole::Service,
    }
}

fn check_topology(
    m: &EngineManifest,
    req: &Request,
    inline_rollout: bool,
    placement: &mut Placement,
    out: &mut Vec<Problem>,
) {
    let Some(resources) = &req.resources else {
        return;
    };
    let roles = &m.spec.topology.roles;
    let problem = |out: &mut Vec<Problem>, message| {
        out.push(Problem::new(
            Cap::NoEngineForHardware.code(),
            Some("/resources"),
            message,
        ));
    };
    for role in &resources.roles {
        if role.role == WorkloadRole::Rollout && inline_rollout {
            problem(
                out,
                "In-process rollout uses the trainer and needs no rollout role.".into(),
            );
            continue;
        }
        if !roles.iter().any(|r| workload(&r.kind) == role.role) {
            problem(
                out,
                format!("{} has no {} role.", m.metadata.display_name, role.role),
            );
        }
    }
    for declared in roles {
        let kind = workload(&declared.kind);
        let role = resources.roles.iter().find(|r| r.role == kind);
        let colocated = declared
            .colocated_with
            .as_ref()
            .and_then(|id| roles.iter().find(|r| &r.id == id));
        let host = role.or_else(|| {
            colocated.and_then(|r| resources.roles.iter().find(|v| v.role == workload(&r.kind)))
        });
        let Some(role) = host else {
            problem(
                out,
                format!(
                    "{} needs resources for its {kind} role.",
                    m.metadata.display_name
                ),
            );
            continue;
        };
        if role.replicas < declared.count || declared.gpus.is_some_and(|n| role.gpu_count < n) {
            problem(
                out,
                format!("This run asks for too few machines or GPUs for the {kind} role."),
            );
        }
        if kind == WorkloadRole::Trainer {
            continue;
        }
        if let Some(machines) = &req.machines {
            let vendor = role.gpu.vendor.map(|v| match v {
                crate::resources::GpuVendor::Nvidia => "nvidia",
                crate::resources::GpuVendor::Amd => "amd",
                crate::resources::GpuVendor::Apple => "apple",
                crate::resources::GpuVendor::Intel => "intel",
            });
            let mut eligible = RoleFit::default();
            for machine in machines {
                for class in machine.classes().collect::<BTreeSet<_>>() {
                    if vendor.is_none_or(|v| v == class.as_str())
                        && (role.gpu_count == 0) == (class == HardwareClass::Cpu)
                    {
                        if let Some(fit) = machine.fits(
                            m,
                            class,
                            Some(role.gpu_count),
                            Some(role),
                            Some(&declared.environment),
                        ) {
                            eligible.include(&fit);
                        }
                    }
                }
            }
            // A colocated role without its own request shares the host's limits.
            if let Some(host) = placement.get(&role.role) {
                eligible.intersect(host);
            }
            let count = eligible.nodes.len();
            placement.insert(role.role, eligible);
            if count < role.replicas as usize {
                problem(
                    out,
                    format!("No connected setup has the hardware for the {kind} role."),
                );
            }
        }
    }
}

/// The validation document `constraints[]` run against (Doc 05 §10.6).
fn document(req: &Request, config: &Value, fit: &Fit) -> Value {
    let model = match &req.model {
        Lookup::Found(f) => serde_json::to_value(f).unwrap_or(Value::Null),
        _ => Value::Null,
    };
    let datasets = |from: usize, to: Option<usize>| -> Value {
        req.datasets
            .iter()
            .enumerate()
            .filter(|(i, _)| *i >= from && to.is_none_or(|t| *i < t))
            .find_map(|(_, d)| match d {
                Lookup::Found(f) => serde_json::to_value(f).ok(),
                _ => None,
            })
            .unwrap_or(Value::Null)
    };
    json!({
        "algorithm": req.algorithm,
        "common": config.get("common").cloned().unwrap_or_else(|| json!({})),
        "engine": config.get("engine").cloned().unwrap_or_else(|| json!({})),
        "model": model,
        "datasets": { "train": datasets(0, Some(1)), "eval": datasets(1, None) },
        "signals": {
            "reward": req.reward_attached,
            "rewards": req.reward_attached.then_some(true).into_iter().collect::<Vec<_>>(),
            "rollout": config.get("rollout"),
            "reference": req.model_signals.get("reference").map_or_else(|| model.clone(), signal_facts),
            "critic": req.model_signals.get("critic").map_or_else(|| model.clone(), signal_facts),
            "teacher": req.model_signals.get("teacher").map(signal_facts),
        },
        "hardware": {
            "gpus": fit.class.map_or(req.hardware.gpus, |_| fit.gpus),
            "nodes": req.hardware.nodes,
            "gpu_mem_gib": fit.gpu_mem_gib.or(req.hardware.gpu_mem_gib),
            "compute_capability": fit.compute_capability,
            "accelerator": fit.accelerator,
            "class": fit.class.map(HardwareClass::as_str),
        },
    })
}

fn signal_facts(model: &Lookup<ModelFacts>) -> Value {
    match model {
        Lookup::Found(f) => json!(f),
        _ => Value::Null,
    }
}

/// JSON Pointer escaping for one key.
fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

#[cfg(test)]
mod tests;
