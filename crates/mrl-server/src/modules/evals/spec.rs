//! Suite spec `eval-suite/v1`: what an evaluation runs. Pure checks, no IO (the datasets the
//! tasks name are checked against the database by [`super::store`]).
//!
//! ```json
//! {"schema_version": "eval-suite/v1",
//!  "tasks": [{"id": "repeat", "provider": "custom", "dataset_version_id": "dsv_…",
//!             "metrics": [{"name": "loss"}, {"name": "exact_match"}], "primary_metric": "loss"},
//!            {"id": "quiz", "provider": "lmeval", "output": "multiple_choice",
//!             "dataset_version_id": "dsv_…", "metrics": [{"name": "acc"}]}],
//!  "generation": {"max_new_tokens": 64, "temperature": 0, "seed": 0},
//!  "limits": {"max_samples": 500, "batch_size": 8, "checkpoint_every": 200},
//!  "min_paired": 100}
//! ```
//!
//! Every task reads an `eval.v1` dataset version (`dataset_version_id`) or a READY
//! user-brought benchmark version (`benchmark_version_id`, see [`super::benchmarks`]).
//! `custom` tasks generate an answer per item (greedy unless `temperature` > 0) and score it
//! with built-in metrics; `loss` and `perplexity` score the reference itself (teacher forced).
//! `lmeval` tasks run lm-evaluation-harness: `multiple_choice` picks one of `meta.choices`
//! by likelihood (`acc`, `acc_norm`), `generate_until` compares the answer (`exact_match`).
//!
//! Two metrics run code in the reward sandbox after the run ([`SANDBOXED`]): `script` (the
//! benchmark's scoring script; `higher_is_better` defaults to true) and `reward`
//! (`reward_version_id`: a published reward version of the project). AI-judge metrics
//! (`judge`) are refused until BYO model providers exist (P39).

use super::codes;
use crate::error::{ErrorCode, FieldError};
use mrl_domain::ids::{DatasetVersionId, RewardVersionId};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// The only spec version.
pub const SCHEMA_VERSION: &str = "eval-suite/v1";

/// Who runs a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
#[schema(as = EvalTaskProvider)]
pub enum Provider {
    /// Built-in metrics over generated answers (or the reference's loss).
    Custom,
    /// lm-evaluation-harness.
    Lmeval,
}

/// How an `lmeval` task asks the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
#[schema(as = EvalTaskOutput)]
pub enum Output {
    /// Pick the most likely of `meta.choices`.
    MultipleChoice,
    /// Write an answer and compare it with the reference.
    GenerateUntil,
}

/// One metric of a task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvalMetricSpec)]
pub struct Metric {
    /// A built-in metric, like `exact_match`.
    pub name: String,
    /// Its options (see the metric list).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    #[schema(value_type = Object)]
    pub params: Map<String, Value>,
}

/// One task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvalTaskSpec)]
pub struct Task {
    /// Unique in the suite: lowercase letters, digits, `.`, `_`, `-` (1–64).
    pub id: String,
    /// `custom` or `lmeval`.
    pub provider: Provider,
    /// The `eval.v1` dataset version, `dsv_…` (or `benchmark_version_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_version_id: Option<String>,
    /// A READY benchmark version of the project, `bmv_…` (or `dataset_version_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub benchmark_version_id: Option<String>,
    /// `lmeval` only: `multiple_choice` or `generate_until`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Output>,
    /// 1–8 metrics.
    pub metrics: Vec<Metric>,
    /// The metric that decides comparisons; the first metric when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_metric: Option<String>,
    /// At most this many items (the first ones, in the dataset's order).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_samples: Option<u32>,
}

/// Generation settings. Deterministic by default (greedy, seed 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields, default)]
#[schema(as = EvalGeneration)]
pub struct Generation {
    /// Longest answer, in tokens (1–4096).
    pub max_new_tokens: u32,
    /// 0 is greedy (0–2).
    pub temperature: f64,
    /// Random seed for sampling and resampling.
    pub seed: u64,
    /// Wrap text inputs as a user message when the model has a chat template.
    pub use_chat_template: bool,
}

impl Default for Generation {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            temperature: 0.0,
            seed: 0,
            use_chat_template: true,
        }
    }
}

/// Size limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields, default)]
#[schema(as = EvalLimits)]
pub struct Limits {
    /// Most items per task unless the task says fewer.
    pub max_samples: u32,
    /// Items per batch (1–256).
    pub batch_size: u32,
    /// Save progress after this many items (1–100000), so a stopped run continues.
    pub checkpoint_every: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_samples: 500,
            batch_size: 8,
            checkpoint_every: 200,
        }
    }
}

/// A suite spec, as stored on a suite version (defaults filled in).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvalSuiteSpec)]
pub struct SuiteSpec {
    /// `eval-suite/v1`.
    #[serde(default = "schema_version")]
    pub schema_version: String,
    /// 1 or more tasks.
    pub tasks: Vec<Task>,
    /// Generation settings.
    #[serde(default)]
    pub generation: Generation,
    /// Size limits.
    #[serde(default)]
    pub limits: Limits,
    /// Fewest paired items for a comparison to call a difference better or worse.
    #[serde(default = "min_paired")]
    pub min_paired: u32,
}

fn schema_version() -> String {
    SCHEMA_VERSION.to_owned()
}

const fn min_paired() -> u32 {
    100
}

/// A built-in metric.
#[derive(Debug, Clone, Copy)]
pub struct MetricInfo {
    /// Name.
    pub name: &'static str,
    /// Higher values are better (false for losses).
    pub higher_is_better: bool,
    /// The providers and outputs that offer it.
    pub offered: fn(Provider, Option<Output>) -> bool,
    /// What it measures, in plain words.
    pub about: &'static str,
}

fn custom(p: Provider, _: Option<Output>) -> bool {
    p == Provider::Custom
}

fn choice(p: Provider, o: Option<Output>) -> bool {
    p == Provider::Lmeval && o == Some(Output::MultipleChoice)
}

fn generated(p: Provider, o: Option<Output>) -> bool {
    p == Provider::Custom || (p == Provider::Lmeval && o == Some(Output::GenerateUntil))
}

/// Every built-in metric (the Python side scores the same list:
/// `mrl_runtime.evals.metrics.METRICS`).
pub const METRICS: &[MetricInfo] = &[
    MetricInfo { name: "exact_match", higher_is_better: true, offered: generated,
        about: "1 when the answer equals the reference (options: ignore_case, strip)." },
    MetricInfo { name: "normalized_match", higher_is_better: true, offered: custom,
        about: "1 when the answers match after lowercasing and removing punctuation, articles and extra spaces." },
    MetricInfo { name: "contains", higher_is_better: true, offered: custom,
        about: "1 when the answer contains the reference (option: ignore_case)." },
    MetricInfo { name: "regex", higher_is_better: true, offered: custom,
        about: "1 when the answer matches `pattern`." },
    MetricInfo { name: "numeric_tolerance", higher_is_better: true, offered: custom,
        about: "1 when the last number in the answer is within `abs` or `rel` of the reference." },
    MetricInfo { name: "token_f1", higher_is_better: true, offered: custom,
        about: "Word overlap between answer and reference (F1, 0–1)." },
    MetricInfo { name: "bleu", higher_is_better: true, offered: custom,
        about: "Sentence BLEU with smoothing (0–1)." },
    MetricInfo { name: "rouge_l", higher_is_better: true, offered: custom,
        about: "Longest common word sequence (ROUGE-L F1, 0–1)." },
    MetricInfo { name: "loss", higher_is_better: false, offered: custom,
        about: "Average token loss of the reference given the input (lower is better)." },
    MetricInfo { name: "perplexity", higher_is_better: false, offered: custom,
        about: "exp(loss) of the reference (lower is better)." },
    MetricInfo { name: "acc", higher_is_better: true, offered: choice,
        about: "1 when the most likely choice is the reference." },
    MetricInfo { name: "acc_norm", higher_is_better: true, offered: choice,
        about: "As acc, with each choice's likelihood divided by its length." },
];

/// The metric called `name`.
pub fn metric(name: &str) -> Option<&'static MetricInfo> {
    METRICS.iter().find(|m| m.name == name)
}

/// Metrics scored after the run by code in the reward sandbox (an EVAL_SCORE step).
pub const SANDBOXED: &[&str] = &["script", "reward", "pass_at_k"];

/// The metric name AI-judge rubrics will use (refused until P39).
pub const JUDGE: &str = "judge";

/// True when `m` is scored in the sandbox after the run.
pub fn is_sandboxed(m: &Metric) -> bool {
    SANDBOXED.contains(&m.name.as_str())
}

/// Whether higher values of `m` are better: built-ins by their definition, `script` by its
/// `higher_is_better` option (default true), `reward` always.
pub fn higher_is_better(m: &Metric) -> bool {
    match m.name.as_str() {
        "script" => m
            .params
            .get("higher_is_better")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        "reward" => true,
        name => metric(name).is_none_or(|i| i.higher_is_better),
    }
}

fn is_slug(s: &str, max: usize) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= max
        && b[0].is_ascii_lowercase() | b[0].is_ascii_digit()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"._-".contains(c))
}

/// True for a suite or task name: lowercase letters, digits, `.`, `_`, `-`.
pub fn valid_name(s: &str, max: usize) -> bool {
    is_slug(s, max) && s.as_bytes().last().is_some_and(u8::is_ascii_alphanumeric)
}

fn bad(path: String, message: impl Into<String>, hint: impl Into<String>) -> FieldError {
    let mut e = FieldError::new(path, ErrorCode::FieldValue, message, hint);
    e.code = codes::SUITE_INVALID.to_string();
    e
}

fn check_params(m: &Metric, at: &str, out: &mut Vec<FieldError>) {
    let allowed: &[&str] = match m.name.as_str() {
        "exact_match" => &["ignore_case", "strip"],
        "contains" => &["ignore_case"],
        "regex" => &["pattern", "ignore_case"],
        "numeric_tolerance" => &["abs", "rel"],
        "script" => &["higher_is_better"],
        "pass_at_k" => &["k"],
        "reward" => &["reward_version_id"],
        _ => &[],
    };
    for key in m.params.keys() {
        if !allowed.contains(&key.as_str()) {
            out.push(bad(
                format!("{at}/params/{key}"),
                format!("`{}` has no option `{key}`.", m.name),
                if allowed.is_empty() {
                    "Remove the options; this metric has none.".to_owned()
                } else {
                    format!("Use one of: {}.", allowed.join(", "))
                },
            ));
        }
    }
    for flag in ["ignore_case", "strip", "higher_is_better"] {
        if m.params.get(flag).is_some_and(|v| !v.is_boolean()) {
            out.push(bad(
                format!("{at}/params/{flag}"),
                "Use true or false.",
                "Like `true`.",
            ));
        }
    }
    if m.name == "regex" {
        match m.params.get("pattern").and_then(Value::as_str) {
            None => out.push(bad(
                format!("{at}/params/pattern"),
                "The regex metric needs a `pattern`.",
                "Like `^(yes|no)$`.",
            )),
            Some(p) if p.chars().count() > 200 => out.push(bad(
                format!("{at}/params/pattern"),
                "Use a pattern of at most 200 characters.",
                "Shorten the pattern.",
            )),
            // The pattern must also be a plain regular expression without look-around or
            // back-references (Rust's `regex` accepts only those), so matching stays fast.
            Some(p) => {
                if let Err(e) = regex::Regex::new(p) {
                    out.push(bad(
                        format!("{at}/params/pattern"),
                        format!("The pattern can't be used: {e}"),
                        "Use a regular expression without look-around or back-references.",
                    ));
                }
            }
        }
    }
    if m.name == "pass_at_k"
        && m.params
            .get("k")
            .is_some_and(|k| !k.as_u64().is_some_and(|n| (1..=10).contains(&n)))
    {
        out.push(bad(
            format!("{at}/params/k"),
            "Use an integer from 1 to 10.",
            "Like 5.",
        ));
    }
    if m.name == "reward"
        && m.params
            .get("reward_version_id")
            .and_then(Value::as_str)
            .and_then(|v| v.parse::<RewardVersionId>().ok())
            .is_none()
    {
        out.push(bad(
            format!("{at}/params/reward_version_id"),
            "A reward metric names the published reward version that scores, `rwdv_…`.",
            "Pick a published reward version of this project.",
        ));
    }
    if m.name == "numeric_tolerance" {
        for key in ["abs", "rel"] {
            if let Some(v) = m.params.get(key) {
                if !v.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0) {
                    out.push(bad(
                        format!("{at}/params/{key}"),
                        "Use a number of 0 or more.",
                        "Like 0.01.",
                    ));
                }
            }
        }
    }
}

/// Every problem with `spec` (paths under `at`, like `/spec`), at most `max_tasks` tasks and
/// `max_samples` items per task.
pub fn problems(spec: &SuiteSpec, at: &str, max_tasks: u32, max_samples: u32) -> Vec<FieldError> {
    let mut out = Vec::new();
    if spec.schema_version != SCHEMA_VERSION {
        out.push(bad(
            format!("{at}/schema_version"),
            format!("Use `{SCHEMA_VERSION}`."),
            "Leave it out to get the current version.",
        ));
    }
    let max_tasks = max_tasks as usize;
    if spec.tasks.is_empty() || spec.tasks.len() > max_tasks {
        out.push(bad(
            format!("{at}/tasks"),
            format!("A suite has 1–{max_tasks} tasks."),
            "Add a task, or split the suite.",
        ));
    }
    let g = &spec.generation;
    if !(1..=4096).contains(&g.max_new_tokens) {
        out.push(bad(
            format!("{at}/generation/max_new_tokens"),
            "Use 1–4096.",
            "Like 64.",
        ));
    }
    if !(g.temperature.is_finite() && (0.0..=2.0).contains(&g.temperature)) {
        out.push(bad(
            format!("{at}/generation/temperature"),
            "Use 0–2 (0 always picks the most likely word).",
            "Keep 0 for results you can repeat.",
        ));
    }
    let l = &spec.limits;
    if !(1..=max_samples).contains(&l.max_samples) {
        out.push(bad(
            format!("{at}/limits/max_samples"),
            format!("Use 1–{max_samples}."),
            "Like 500.",
        ));
    }
    if !(1..=256).contains(&l.batch_size) {
        out.push(bad(
            format!("{at}/limits/batch_size"),
            "Use 1–256.",
            "Like 8.",
        ));
    }
    if !(1..=100_000).contains(&l.checkpoint_every) {
        out.push(bad(
            format!("{at}/limits/checkpoint_every"),
            "Use 1–100000.",
            "Like 200.",
        ));
    }
    if !(1..=100_000).contains(&spec.min_paired) {
        out.push(bad(
            format!("{at}/min_paired"),
            "Use 1–100000.",
            "Like 100.",
        ));
    }
    let mut ids = std::collections::HashSet::new();
    for (i, t) in spec.tasks.iter().enumerate().take(max_tasks) {
        let at = format!("{at}/tasks/{i}");
        if !is_slug(&t.id, 64) {
            out.push(bad(
                format!("{at}/id"),
                "Use 1–64 lowercase letters, digits, dots, dashes or underscores.",
                "Like `domain-qa`.",
            ));
        } else if !ids.insert(t.id.clone()) {
            out.push(bad(
                format!("{at}/id"),
                "Two tasks have this id.",
                "Give each task its own id.",
            ));
        }
        match (&t.dataset_version_id, &t.benchmark_version_id) {
            (Some(d), None) if d.parse::<DatasetVersionId>().is_err() => out.push(bad(
                format!("{at}/dataset_version_id"),
                "Use a dataset version id, `dsv_…`.",
                "Pick an eval.v1 dataset version of this project.",
            )),
            (None, Some(b)) if super::ids::parse(super::ids::BENCHMARK_VERSION, b).is_none() => out
                .push(bad(
                    format!("{at}/benchmark_version_id"),
                    "Use a benchmark version id, `bmv_…`.",
                    "Pick a ready benchmark version of this project.",
                )),
            (Some(_), Some(_)) | (None, None) => out.push(bad(
                format!("{at}/dataset_version_id"),
                "A task reads one dataset version or one benchmark version.",
                "Set dataset_version_id or benchmark_version_id, not both.",
            )),
            _ => {}
        }
        match (t.provider, t.output) {
            (Provider::Lmeval, None) => out.push(bad(
                format!("{at}/output"),
                "An lm-eval task needs `output`: `multiple_choice` or `generate_until`.",
                "Use `multiple_choice` when each item lists its choices in `meta.choices`.",
            )),
            (Provider::Custom, Some(_)) => out.push(bad(
                format!("{at}/output"),
                "Only lm-eval tasks take `output`.",
                "Remove it.",
            )),
            _ => {}
        }
        if let Some(n) = t.max_samples {
            if !(1..=max_samples).contains(&n) {
                out.push(bad(
                    format!("{at}/max_samples"),
                    format!("Use 1–{max_samples}."),
                    "Like 100.",
                ));
            }
        }
        if t.metrics.is_empty() || t.metrics.len() > 8 {
            out.push(bad(
                format!("{at}/metrics"),
                "A task has 1–8 metrics.",
                "Like `[{\"name\": \"exact_match\"}]`.",
            ));
        }
        let mut names = std::collections::HashSet::new();
        for (j, m) in t.metrics.iter().enumerate() {
            let at = format!("{at}/metrics/{j}");
            if m.name == JUDGE {
                let mut e = bad(
                    format!("{at}/name"),
                    "Judge metrics need a connected model provider, which this version doesn't have yet.",
                    "Use a built-in metric, a reward version (`reward`) or the benchmark's scoring script (`script`).",
                );
                e.code = codes::JUDGE_UNAVAILABLE.to_string();
                out.push(e);
                continue;
            }
            if is_sandboxed(m) {
                if t.provider != Provider::Custom {
                    out.push(bad(
                        format!("{at}/name"),
                        format!("Only custom tasks can score `{}`.", m.name),
                        "Use a custom task: it writes answers the sandbox then scores.",
                    ));
                } else if m.name == "script" && t.benchmark_version_id.is_none() {
                    out.push(bad(
                        format!("{at}/name"),
                        "`script` scores with a benchmark's scoring script, and this task reads a dataset.",
                        "Read a benchmark version that has a scoring script, or use another metric.",
                    ));
                }
                check_params(m, &at, &mut out);
                if !names.insert(m.name.clone()) {
                    out.push(bad(
                        format!("{at}/name"),
                        "This metric is listed twice.",
                        "Keep one.",
                    ));
                }
                continue;
            }
            match metric(&m.name) {
                None => out.push(bad(
                    format!("{at}/name"),
                    format!("There is no metric `{}`.", m.name),
                    format!(
                        "Use one of: {}.",
                        METRICS
                            .iter()
                            .map(|m| m.name)
                            .chain(SANDBOXED.iter().copied())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )),
                Some(info) if !(info.offered)(t.provider, t.output) => out.push(bad(
                    format!("{at}/name"),
                    format!("This kind of task can't score `{}`.", m.name),
                    format!(
                        "Use one of: {}.",
                        METRICS
                            .iter()
                            .filter(|i| (i.offered)(t.provider, t.output))
                            .map(|m| m.name)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )),
                Some(_) => check_params(m, &at, &mut out),
            }
            if !names.insert(m.name.clone()) {
                out.push(bad(
                    format!("{at}/name"),
                    "This metric is listed twice.",
                    "Keep one.",
                ));
            }
        }
        if let Some(p) = &t.primary_metric {
            if !t.metrics.iter().any(|m| &m.name == p) {
                out.push(bad(
                    format!("{at}/primary_metric"),
                    "The primary metric must be one of the task's metrics.",
                    "Name one of the metrics listed above.",
                ));
            }
        }
    }
    out
}

impl Task {
    /// The metric that decides comparisons.
    pub fn primary(&self) -> &str {
        self.primary_metric
            .as_deref()
            .or_else(|| self.metrics.first().map(|m| m.name.as_str()))
            .unwrap_or_default()
    }
}

impl SuiteSpec {
    /// The dataset versions the tasks read, without repeats, in first-use order: the run's
    /// `dataset_version_ids` (staged as `dataset_<n>`).
    pub fn datasets(&self) -> Vec<DatasetVersionId> {
        let mut out: Vec<DatasetVersionId> = Vec::new();
        for t in &self.tasks {
            if let Some(Ok(d)) = t
                .dataset_version_id
                .as_deref()
                .map(str::parse::<DatasetVersionId>)
            {
                if !out.contains(&d) {
                    out.push(d);
                }
            }
        }
        out
    }

    /// The benchmark versions the tasks read, without repeats, in first-use order (staged as
    /// `benchmark_<n>`).
    pub fn benchmarks(&self) -> Vec<Uuid> {
        let mut out: Vec<Uuid> = Vec::new();
        for t in &self.tasks {
            if let Some(b) = t
                .benchmark_version_id
                .as_deref()
                .and_then(|b| super::ids::parse(super::ids::BENCHMARK_VERSION, b))
            {
                if !out.contains(&b) {
                    out.push(b);
                }
            }
        }
        out
    }

    /// The `(task, metric)` pairs scored in the sandbox after the run.
    pub fn sandboxed(&self) -> Vec<(&Task, &Metric)> {
        self.tasks
            .iter()
            .flat_map(|t| {
                t.metrics
                    .iter()
                    .filter(|m| is_sandboxed(m))
                    .map(move |m| (t, m))
            })
            .collect()
    }

    /// sha256 (hex) of the spec's canonical JSON (keys sorted, no spaces).
    pub fn sha256(&self) -> String {
        canonical_sha256(&serde_json::to_value(self).unwrap_or(Value::Null))
    }

    /// What the engine receives (`config.engine.suite`): the spec with each task's staged
    /// folder (`dataset_<n>` or `benchmark_<n>`) as `input`. Sandboxed metrics are left out
    /// (the engine only writes the answers they score: `generate: true`).
    pub fn for_engine(&self) -> Value {
        let datasets = self.datasets();
        let benchmarks = self.benchmarks();
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Some(tasks) = v.get_mut("tasks").and_then(Value::as_array_mut) {
            for (task, spec) in tasks.iter_mut().zip(&self.tasks) {
                let dataset = spec
                    .dataset_version_id
                    .as_deref()
                    .and_then(|d| d.parse::<DatasetVersionId>().ok())
                    .and_then(|d| datasets.iter().position(|x| *x == d));
                let benchmark = spec
                    .benchmark_version_id
                    .as_deref()
                    .and_then(|b| super::ids::parse(super::ids::BENCHMARK_VERSION, b))
                    .and_then(|b| benchmarks.iter().position(|x| *x == b));
                task["input"] = Value::String(match (dataset, benchmark) {
                    (_, Some(n)) => format!("{}{n}", super::benchmarks::INPUT_PREFIX),
                    (n, None) => format!("dataset_{}", n.unwrap_or_default()),
                });
                let kept: Vec<&Metric> = spec.metrics.iter().filter(|m| !is_sandboxed(m)).collect();
                task["metrics"] = serde_json::to_value(&kept).unwrap_or(Value::Null);
                task["generate"] = Value::Bool(kept.len() < spec.metrics.len());
                if let Some(pass) = spec.metrics.iter().find(|m| m.name == "pass_at_k") {
                    task["num_predictions"] = serde_json::json!(pass
                        .params
                        .get("k")
                        .and_then(Value::as_u64)
                        .unwrap_or(1));
                }
                let primary = spec.primary();
                let engine_primary = if kept.iter().any(|m| m.name == primary) {
                    primary
                } else {
                    kept.first().map_or("", |m| m.name.as_str())
                };
                task["primary_metric"] = Value::String(engine_primary.to_owned());
                task["higher_is_better"] = Value::Object(
                    kept.iter()
                        .map(|m| (m.name.clone(), Value::Bool(higher_is_better(m))))
                        .collect(),
                );
            }
        }
        v
    }
}

/// sha256 (hex) of `v`'s canonical JSON (keys sorted, no spaces).
pub fn canonical_sha256(v: &Value) -> String {
    let mut text = String::new();
    canonical(v, &mut text);
    hex(&Sha256::digest(text.as_bytes()))
}

/// Lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn canonical(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push(':');
                canonical(&m[k], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn dsv() -> String {
        DatasetVersionId::new().to_string()
    }

    fn spec(v: Value) -> SuiteSpec {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn defaults_are_deterministic_and_a_good_spec_passes() {
        let d = dsv();
        let s = spec(json!({"tasks": [
            {"id": "repeat", "provider": "custom", "dataset_version_id": d,
             "metrics": [{"name": "loss"}, {"name": "exact_match", "params": {"ignore_case": true}}]},
            {"id": "quiz", "provider": "lmeval", "output": "multiple_choice",
             "dataset_version_id": d, "metrics": [{"name": "acc"}, {"name": "acc_norm"}]}]}));
        assert!(
            problems(&s, "/spec", 50, 10_000).is_empty(),
            "{:?}",
            problems(&s, "/spec", 50, 10_000)
        );
        assert_eq!(s.generation.temperature, 0.0);
        assert_eq!(s.generation.seed, 0);
        assert_eq!(s.schema_version, SCHEMA_VERSION);
        assert_eq!(
            s.datasets().len(),
            1,
            "one dataset used twice is staged once"
        );
        let engine = s.for_engine();
        assert_eq!(engine["tasks"][1]["input"], "dataset_0");
        assert_eq!(engine["tasks"][0]["primary_metric"], "loss");
        assert_eq!(engine["tasks"][0]["higher_is_better"]["loss"], false);
        assert_eq!(engine["tasks"][1]["higher_is_better"]["acc"], true);
    }

    #[test]
    fn the_hash_ignores_key_order_and_sees_every_change() {
        let d = dsv();
        let a = spec(
            json!({"tasks": [{"id": "t", "provider": "custom", "dataset_version_id": d,
            "metrics": [{"name": "exact_match"}]}], "min_paired": 50}),
        );
        let b = spec(
            json!({"min_paired": 50, "tasks": [{"metrics": [{"name": "exact_match"}],
            "dataset_version_id": d, "provider": "custom", "id": "t"}]}),
        );
        assert_eq!(a.sha256(), b.sha256());
        let mut c = a.clone();
        c.generation.seed = 1;
        assert_ne!(a.sha256(), c.sha256());
    }

    #[test]
    fn every_problem_is_reported_with_its_path() {
        let s = spec(json!({"schema_version": "eval-suite/v9",
            "tasks": [
                {"id": "Bad Id", "provider": "lmeval", "dataset_version_id": "nope",
                 "metrics": [{"name": "loss"}, {"name": "bleu"}], "primary_metric": "acc"},
                {"id": "r", "provider": "custom", "dataset_version_id": dsv(), "output": "generate_until",
                 "metrics": [{"name": "regex", "params": {"pattern": "(a)\\1"}},
                             {"name": "regex"},
                             {"name": "numeric_tolerance", "params": {"abs": -1, "x": 1}},
                             {"name": "nope"}]}],
            "generation": {"temperature": 3.0, "max_new_tokens": 0},
            "limits": {"batch_size": 0}}));
        let p = problems(&s, "/spec", 50, 10_000);
        let paths: Vec<&str> = p.iter().map(|e| e.path.as_str()).collect();
        for want in [
            "/spec/schema_version",
            "/spec/generation/max_new_tokens",
            "/spec/generation/temperature",
            "/spec/limits/batch_size",
            "/spec/tasks/0/id",
            "/spec/tasks/0/dataset_version_id",
            "/spec/tasks/0/output",
            "/spec/tasks/0/metrics/0/name",
            "/spec/tasks/0/primary_metric",
            "/spec/tasks/1/output",
            "/spec/tasks/1/metrics/0/params/pattern",
            "/spec/tasks/1/metrics/1/params/pattern",
            "/spec/tasks/1/metrics/1/name",
            "/spec/tasks/1/metrics/2/params/abs",
            "/spec/tasks/1/metrics/2/params/x",
            "/spec/tasks/1/metrics/3/name",
        ] {
            assert!(paths.contains(&want), "{want} missing from {paths:?}");
        }
        assert!(p.iter().all(|e| e.code == "MRL-VAL-320"));
    }

    #[test]
    fn unknown_fields_are_refused() {
        let r: Result<SuiteSpec, _> = serde_json::from_value(json!({"tasks": [], "extra": 1}));
        assert!(r.is_err());
    }
}
