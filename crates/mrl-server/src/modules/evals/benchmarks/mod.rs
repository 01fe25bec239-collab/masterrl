//! User-brought benchmarks (Doc 26 B1): a **benchmark** (`bm_…`) names a test set in a
//! project; each **version** (`bmv_…`) is built once from a source and never changes.
//!
//! 1. `POST /projects/{prj}/benchmark-previews` reads the first rows of a source in a
//!    built-in job (the server never reads user files) and answers its columns, 10 rows, a
//!    suggested mapping and, for a mapping, the 10 mapped rows.
//! 2. `POST /benchmarks/{bm}/versions` checks the request ([`Spec`]), stages the uploads (or
//!    the pinned Hub source) and the project's training sets' leakage hashes, and starts the
//!    import: `benchmark_import` (job kind IMPORT, `fetch` sandbox) maps every row to `eval.v1`,
//!    checks the schema, counts contaminated items and writes the dataset folder.
//! 3. Its completion ([`verifier::BenchmarkSteps`]) records the result and starts the 5-item
//!    dry run: `eval_score` (job kind REWARD_PREVIEW, `code_exec` sandbox) scores each
//!    reference with every metric, running scoring scripts and reward versions in the reward
//!    sandbox's own jail. Passing makes the version READY; anything else INVALID, with the
//!    reason and its code.
//!
//! A READY version is used by suite tasks (`benchmark_version_id`): staged as the folder
//! `benchmark_<n>`, scored like a dataset, with `script` and `reward` metrics scored after
//! the run. Promotion decisions that used its results count up the benchmark's `reuse_count`.

pub mod api;
pub mod jobs;
pub mod store;
pub mod verifier;

use super::codes;
use super::spec::{self, Metric};
use crate::error::{ErrorCode, FieldError};
use mrl_domain::ids::{SecretId, UploadId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Staged folder names of a suite's benchmark versions: `benchmark_<n>`.
pub const INPUT_PREFIX: &str = "benchmark_";
/// The import task.
pub const IMPORT_TASK: &str = "benchmark_import";
/// The scoring task (dry runs and evaluation scoring).
pub const SCORE_TASK: &str = "eval_score";
/// The job kind serving [`IMPORT_TASK`] (`fetch` sandbox).
pub const IMPORT_KIND: &str = "IMPORT";
/// The job kind serving [`SCORE_TASK`] (`code_exec` sandbox).
pub const SCORE_KIND: &str = "REWARD_PREVIEW";
/// The import's report.
pub const IMPORT_REPORT: &str = "benchmark-report.json";
/// The scoring task's report and rows.
pub const SCORE_REPORT: &str = "score-report.json";
/// One line per scored item.
pub const SCORES: &str = "scores.jsonl";
/// The scoring script in a version's folder.
pub const SCRIPT: &str = "score.py";
/// Largest scoring script, in bytes.
pub const MAX_SCRIPT_BYTES: i64 = 256 << 10;
/// Most uploads in one source.
pub const MAX_UPLOADS: usize = 100;
/// Most rows one version imports.
pub const MAX_ROWS: u32 = 100_000;
/// Most training sets checked for contamination.
pub const MAX_AGAINST: i64 = 100;

/// Where the rows come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[schema(as = BenchmarkSource)]
pub enum Source {
    /// Completed uploads in this project: JSONL, JSON, CSV, TSV, Parquet or Arrow files.
    File {
        /// Upload ids, `upl_…` (1–100).
        upload_ids: Vec<String>,
    },
    /// A Hugging Face dataset at a pinned commit.
    Hf {
        /// `owner/name`.
        repo: String,
        /// The commit, 40 hex characters (a branch or tag would change under you).
        revision: String,
        /// Optional configuration.
        #[serde(default)]
        config: Option<String>,
        /// Optional split: train, validation or test.
        #[serde(default)]
        split: Option<String>,
        /// A project or org secret allowing `hub_import`, for private datasets.
        #[serde(default)]
        secret_id: Option<String>,
    },
    /// An lm-evaluation-harness task file and the commit of its Hub dataset.
    LmevalYaml {
        /// The task file's text (plain fields only: no `!function`, no Python hooks).
        yaml: String,
        /// The commit of its `dataset_path`, 40 hex characters.
        revision: String,
        /// A secret allowing `hub_import`, for private datasets.
        #[serde(default)]
        secret_id: Option<String>,
    },
    /// Uploads that include a `benchmark.yaml` (data files, mapping, scoring, script).
    Folder {
        /// Upload ids, `upl_…` (1–100).
        upload_ids: Vec<String>,
    },
}

/// How source columns become `eval.v1` items. Each field is a column name or a template with
/// `{{column}}`, `{{a.b}}` or `{{list[index]}}` placeholders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = BenchmarkMapping)]
pub struct Mapping {
    /// The prompt.
    pub input: String,
    /// The expected answer (a whole number with `choices` picks that choice).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// Multiple-choice options: a list column, a template, or a list of texts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(schema_with = benchmark_choices)]
    pub choices: Option<Value>,
    /// A unique item id (default: the row's position).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Columns kept as item metadata.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub meta: Vec<String>,
}

fn benchmark_choices() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
    use utoipa::openapi::schema::{ArrayBuilder, ObjectBuilder, OneOfBuilder, Type};
    let text = || ObjectBuilder::new().schema_type(Type::String);
    OneOfBuilder::new()
        .item(text())
        .item(ArrayBuilder::new().items(text()))
        .item(ObjectBuilder::new().schema_type(Type::Null))
        .into()
}

/// How answers are asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
#[schema(as = BenchmarkOutput)]
pub enum Output {
    /// The model writes an answer (custom tasks).
    Generate,
    /// The model picks one of `choices` (lm-eval multiple choice).
    MultipleChoice,
}

/// How answers are scored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = BenchmarkScoring)]
pub struct Scoring {
    /// 1–8 metrics: built-ins, `script` (the scoring script) or `reward`
    /// (`params.reward_version_id`). `judge` is refused until model providers exist.
    pub metrics: Vec<Metric>,
    /// The metric that decides comparisons (the first one when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_metric: Option<String>,
    /// The scoring script: a completed `.py` upload with `def score(prediction, reference, item)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_upload_id: Option<String>,
    /// The script's file name in a folder source (set by `benchmark.yaml`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
    /// The scores a script may return, `[low, high]` (default `[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[f64; 2]>,
    /// Whether higher script scores are better (default true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub higher_is_better: Option<bool>,
}

/// `benchmark/v1`: what a version is built from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = BenchmarkSpec)]
pub struct Spec {
    /// The source.
    pub source: Source,
    /// Column mapping (a folder's `benchmark.yaml` or an lm-eval task may bring their own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mapping: Option<Mapping>,
    /// Scoring (likewise optional for folder and lm-eval sources).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scoring: Option<Scoring>,
    /// `generate` (default) or `multiple_choice`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Output>,
    /// Most rows to import (default and most: 100000).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows: Option<u32>,
}

/// What a version settled to after its import: the mapping, scoring and output in effect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[schema(as = BenchmarkResolved)]
pub struct Resolved {
    /// The mapping used.
    #[serde(default)]
    pub mapping: Option<Value>,
    /// The scoring in effect.
    pub scoring: Scoring,
    /// How answers are asked for.
    pub output: Output,
}

impl Scoring {
    /// The default for a source that doesn't say: exact match for written answers, accuracy
    /// for multiple choice.
    pub fn default_for(output: Output) -> Self {
        Self {
            metrics: vec![Metric {
                name: if output == Output::MultipleChoice {
                    "acc".into()
                } else {
                    "exact_match".into()
                },
                params: serde_json::Map::new(),
            }],
            primary_metric: None,
            script_upload_id: None,
            script: None,
            range: None,
            higher_is_better: None,
        }
    }

    /// The suite task metrics: `script` gets the script's direction.
    pub fn task_metrics(&self) -> Vec<Metric> {
        self.metrics
            .iter()
            .map(|m| {
                let mut m = m.clone();
                if m.name == "script" && !m.params.contains_key("higher_is_better") {
                    m.params.insert(
                        "higher_is_better".into(),
                        Value::Bool(self.higher_is_better.unwrap_or(true)),
                    );
                }
                m
            })
            .collect()
    }

    /// The script's score range.
    pub fn range(&self) -> [f64; 2] {
        self.range.unwrap_or([0.0, 1.0])
    }

    /// True when a metric needs the scoring script.
    pub fn uses_script(&self) -> bool {
        self.metrics.iter().any(|m| m.name == "script")
    }
}

impl Output {
    /// The suite task provider and lm-eval output for this kind of answer.
    pub fn provider(self) -> (spec::Provider, Option<spec::Output>) {
        match self {
            Self::Generate => (spec::Provider::Custom, None),
            Self::MultipleChoice => (spec::Provider::Lmeval, Some(spec::Output::MultipleChoice)),
        }
    }
}

fn bad(path: &str, message: impl Into<String>, hint: impl Into<String>) -> FieldError {
    let mut e = FieldError::new(path, ErrorCode::FieldValue, message, hint);
    e.code = codes::BENCHMARK_INVALID.to_string();
    e
}

fn is_sha(s: &str) -> bool {
    s.len() == 40
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn is_repo(s: &str) -> bool {
    let mut parts = s.split('/');
    let ok = |p: Option<&str>| {
        p.is_some_and(|p| {
            !p.is_empty()
                && p.len() <= 96
                && p.as_bytes()[0].is_ascii_alphanumeric()
                && p.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
    };
    ok(parts.next()) && ok(parts.next()) && parts.next().is_none()
}

fn uploads(ids: &[String], at: &str, out: &mut Vec<FieldError>) {
    if ids.is_empty() || ids.len() > MAX_UPLOADS {
        out.push(bad(
            at,
            format!("Give 1–{MAX_UPLOADS} completed uploads."),
            "Upload the benchmark's files first.",
        ));
    }
    for (i, u) in ids.iter().enumerate() {
        if u.parse::<UploadId>().is_err() {
            out.push(bad(
                &format!("{at}/{i}"),
                "Use an upload id, `upl_…`.",
                "Upload the file first.",
            ));
        }
    }
}

fn secret(s: &Option<String>, out: &mut Vec<FieldError>) {
    if s.as_deref().is_some_and(|s| s.parse::<SecretId>().is_err()) {
        out.push(bad(
            "/source/secret_id",
            "Use a secret id, `sec_…`.",
            "Pick a secret that allows hub_import.",
        ));
    }
}

/// Problems with `scoring` for answers asked as `output` (paths under `at`).
pub fn scoring_problems(scoring: &Scoring, output: Output, at: &str) -> Vec<FieldError> {
    let (provider, lm_output) = output.provider();
    let task = spec::Task {
        id: "benchmark".into(),
        provider,
        dataset_version_id: None,
        benchmark_version_id: Some(super::ids::text(
            super::ids::BENCHMARK_VERSION,
            uuid::Uuid::nil(),
        )),
        output: lm_output,
        metrics: scoring.task_metrics(),
        primary_metric: scoring.primary_metric.clone(),
        max_samples: None,
    };
    let suite = spec::SuiteSpec {
        schema_version: spec::SCHEMA_VERSION.into(),
        tasks: vec![task],
        generation: spec::Generation::default(),
        limits: spec::Limits::default(),
        min_paired: 100,
    };
    let mut out: Vec<FieldError> = spec::problems(&suite, "", 1, MAX_ROWS)
        .into_iter()
        .map(|mut e| {
            e.path = e.path.replacen("/tasks/0", at, 1);
            if e.code == codes::SUITE_INVALID.to_string() {
                e.code = codes::BENCHMARK_INVALID.to_string();
            }
            e
        })
        .collect();
    if let Some([lo, hi]) = scoring.range {
        if !(lo.is_finite() && hi.is_finite() && lo < hi) {
            out.push(bad(
                &format!("{at}/range"),
                "Use [low, high] with low below high.",
                "Like [0, 1].",
            ));
        }
    }
    if scoring.uses_script() != (scoring.script_upload_id.is_some() || scoring.script.is_some()) {
        out.push(bad(
            &format!("{at}/script_upload_id"),
            if scoring.uses_script() {
                "The `script` metric needs a scoring script."
            } else {
                "A scoring script is given but no metric is `script`."
            },
            "Upload score.py and add the metric `script`, or remove both.",
        ));
    }
    if scoring
        .script_upload_id
        .as_deref()
        .is_some_and(|u| u.parse::<UploadId>().is_err())
    {
        out.push(bad(
            &format!("{at}/script_upload_id"),
            "Use an upload id, `upl_…`.",
            "Upload score.py first.",
        ));
    }
    out
}

/// Every problem with a version request (paths from the body's root).
pub fn problems(s: &Spec) -> Vec<FieldError> {
    let mut out = Vec::new();
    match &s.source {
        Source::File { upload_ids } | Source::Folder { upload_ids } => {
            uploads(upload_ids, "/source/upload_ids", &mut out);
        }
        Source::Hf {
            repo,
            revision,
            config,
            split,
            secret_id,
        } => {
            if !is_repo(repo) {
                out.push(bad(
                    "/source/repo",
                    "Name the Hub dataset as owner/name.",
                    "Like `openai/gsm8k`.",
                ));
            }
            if !is_sha(revision) {
                out.push(bad(
                    "/source/revision",
                    "Pin the dataset to a commit: 40 lowercase hex characters.",
                    "Copy the commit from the dataset's history on the Hub.",
                ));
            }
            if config
                .as_deref()
                .is_some_and(|c| c.is_empty() || c.len() > 96 || c.contains('/'))
            {
                out.push(bad(
                    "/source/config",
                    "Name one configuration of the dataset.",
                    "Like `main`.",
                ));
            }
            if split
                .as_deref()
                .is_some_and(|x| !matches!(x, "train" | "validation" | "test"))
            {
                out.push(bad(
                    "/source/split",
                    "Choose train, validation or test.",
                    "Test sets are usually `test`.",
                ));
            }
            secret(secret_id, &mut out);
        }
        Source::LmevalYaml {
            yaml,
            revision,
            secret_id,
        } => {
            if yaml.trim().is_empty() || yaml.len() > 64 << 10 {
                out.push(bad(
                    "/source/yaml",
                    "Give the task file's text (at most 64 KiB).",
                    "Paste the lm-eval task YAML.",
                ));
            }
            if !is_sha(revision) {
                out.push(bad(
                    "/source/revision",
                    "Pin the task's dataset to a commit: 40 lowercase hex characters.",
                    "Copy the commit from the dataset's history on the Hub.",
                ));
            }
            secret(secret_id, &mut out);
        }
    }
    let brings_own = matches!(s.source, Source::Folder { .. } | Source::LmevalYaml { .. });
    match &s.mapping {
        None if !brings_own => out.push(bad(
            "/mapping",
            "Map the source's columns: at least `input`.",
            "Use the preview to see the columns and a suggested mapping.",
        )),
        Some(m) => {
            if m.input.trim().is_empty() {
                out.push(bad(
                    "/mapping/input",
                    "Map `input` to a column or a template.",
                    "Like `question` or `Q: {{question}}`.",
                ));
            }
            if m.meta.len() > 32 || m.meta.iter().any(|c| c.is_empty() || c.len() > 128) {
                out.push(bad(
                    "/mapping/meta",
                    "Keep at most 32 metadata columns, each named.",
                    "Remove columns you don't need.",
                ));
            }
            if m.choices.as_ref().is_some_and(|c| {
                !(c.is_string() || c.as_array().is_some_and(|a| a.iter().all(Value::is_string)))
            }) {
                out.push(bad(
                    "/mapping/choices",
                    "Use a column, a template or a list of texts.",
                    "Like `choices`.",
                ));
            }
        }
        None => {}
    }
    let output = s.output.unwrap_or(Output::Generate);
    if let Some(scoring) = &s.scoring {
        if scoring.script.is_some() && !matches!(s.source, Source::Folder { .. }) {
            out.push(bad(
                "/scoring/script",
                "Only a folder's benchmark.yaml names a script by file name.",
                "Upload the script and use `script_upload_id`.",
            ));
        }
        out.extend(scoring_problems(scoring, output, "/scoring"));
    }
    if s.max_rows.is_some_and(|n| !(1..=MAX_ROWS).contains(&n)) {
        out.push(bad(
            "/max_rows",
            format!("Use 1–{MAX_ROWS}."),
            "Leave it out to import every row.",
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(v: Value) -> Spec {
        serde_json::from_value(v).unwrap()
    }

    fn upl() -> String {
        UploadId::new().to_string()
    }

    #[test]
    fn a_file_source_with_a_mapping_and_a_script_passes() {
        let s = spec(json!({"source": {"kind": "file", "upload_ids": [upl()]},
            "mapping": {"input": "{{question}}", "reference": "answer"},
            "scoring": {"metrics": [{"name": "exact_match"}, {"name": "script"}],
                        "script_upload_id": upl(), "range": [0, 1]}}));
        assert!(problems(&s).is_empty(), "{:?}", problems(&s));
        let m = s.scoring.unwrap().task_metrics();
        assert_eq!(m[1].params["higher_is_better"], true);
    }

    #[test]
    fn every_problem_is_reported_with_its_path_and_code() {
        let s = spec(
            json!({"source": {"kind": "hf", "repo": "nope", "revision": "main",
                                       "split": "dev", "secret_id": "x"},
            "scoring": {"metrics": [{"name": "judge"}, {"name": "script"}, {"name": "acc"}],
                        "range": [1, 0]},
            "max_rows": 0}),
        );
        let p = problems(&s);
        let paths: Vec<&str> = p.iter().map(|e| e.path.as_str()).collect();
        for want in [
            "/source/repo",
            "/source/revision",
            "/source/split",
            "/source/secret_id",
            "/mapping",
            "/scoring/metrics/0/name",
            "/scoring/metrics/2/name",
            "/scoring/range",
            "/scoring/script_upload_id",
            "/max_rows",
        ] {
            assert!(paths.contains(&want), "{want} missing from {paths:?}");
        }
        let judge = p
            .iter()
            .find(|e| e.path == "/scoring/metrics/0/name")
            .unwrap();
        assert_eq!(judge.code, "MRL-VAL-321");
        assert!(p
            .iter()
            .filter(|e| e.path != "/scoring/metrics/0/name")
            .all(|e| e.code == "MRL-VAL-322"));
    }

    #[test]
    fn folder_and_lmeval_sources_may_bring_their_own_mapping() {
        let f = spec(json!({"source": {"kind": "folder", "upload_ids": [upl()]}}));
        assert!(problems(&f).is_empty(), "{:?}", problems(&f));
        let l = spec(json!({"source": {"kind": "lmeval_yaml", "yaml": "task: x",
                                       "revision": "a".repeat(40)}}));
        assert!(problems(&l).is_empty(), "{:?}", problems(&l));
        let r: Result<Spec, _> = serde_json::from_value(json!({"source": {"kind": "ftp"}}));
        assert!(r.is_err());
    }

    #[test]
    fn reward_metrics_name_their_version() {
        let s = Scoring {
            metrics: vec![Metric {
                name: "reward".into(),
                params: serde_json::Map::new(),
            }],
            ..Scoring::default_for(Output::Generate)
        };
        let p = scoring_problems(&s, Output::Generate, "/scoring");
        assert_eq!(p[0].path, "/scoring/metrics/0/params/reward_version_id");
        let mc = scoring_problems(
            &Scoring::default_for(Output::MultipleChoice),
            Output::MultipleChoice,
            "/s",
        );
        assert!(mc.is_empty(), "{mc:?}");
    }
}
