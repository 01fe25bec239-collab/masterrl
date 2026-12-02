//! `promotion-policy/v1`: what a model version must show before it is APPROVED.
//!
//! ```json
//! {"schema_version": "promotion-policy/v1",
//!  "gates": [{"suite_id": "evs_…", "task": "qa", "metric": "exact_match",
//!             "min_value": 0.6, "vs_baseline": {"max_drop": 0.0}}],
//!  "approvals": 1}
//! ```
//!
//! A gate reads the candidate's latest READY evaluation on the suite. `min_value` compares the
//! mean (at most, for lower-is-better metrics). `vs_baseline` compares it item by item with
//! the evaluation's baseline: the 95% interval of the change must not reach a drop larger than
//! `max_drop`. At least one gate that passes must score with something other than a reward
//! the model was trained on (Doc 06: an evaluator independent of the training signal).

use crate::error::{ErrorCode, FieldError};
use crate::modules::evals::{codes, ids};
use serde::{Deserialize, Serialize};

/// The only policy version.
pub const SCHEMA_VERSION: &str = "promotion-policy/v1";
/// Most gates in a policy.
pub const MAX_GATES: usize = 20;

/// How a candidate compares with its baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromotionBaselineRule)]
pub struct BaselineRule {
    /// The largest drop the interval may reach (0: no significant drop at all).
    #[serde(default)]
    pub max_drop: f64,
    /// A READY evaluation of this gate's suite version, selected by the policy author.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_evaluation_id: Option<String>,
}

/// One gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromotionGate)]
pub struct Gate {
    /// The suite, `evs_…`.
    pub suite_id: String,
    /// Immutable suite version selected by the policy author (the latest at save if omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite_version_id: Option<String>,
    /// A task of the suite.
    pub task: String,
    /// The metric (the task's primary metric when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    /// The mean must be at least this (at most, for lower-is-better metrics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_value: Option<f64>,
    /// Compare with the evaluation's baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vs_baseline: Option<BaselineRule>,
}

/// A project's promotion policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromotionPolicySpec)]
pub struct Policy {
    /// `promotion-policy/v1`.
    #[serde(default = "schema_version")]
    pub schema_version: String,
    /// 1–20 gates.
    pub gates: Vec<Gate>,
    /// Approvals needed (1–5).
    #[serde(default = "one")]
    pub approvals: u32,
}

fn schema_version() -> String {
    SCHEMA_VERSION.to_owned()
}

const fn one() -> u32 {
    1
}

fn bad(path: String, message: impl Into<String>, hint: impl Into<String>) -> FieldError {
    let mut e = FieldError::new(path, ErrorCode::FieldValue, message, hint);
    e.code = codes::POLICY_INVALID.to_string();
    e
}

/// Problems that need no database (paths from the body's root).
pub fn problems(p: &Policy) -> Vec<FieldError> {
    let mut out = Vec::new();
    if p.schema_version != SCHEMA_VERSION {
        out.push(bad(
            "/schema_version".into(),
            format!("Use `{SCHEMA_VERSION}`."),
            "Leave it out to get the current version.",
        ));
    }
    if p.gates.is_empty() || p.gates.len() > MAX_GATES {
        out.push(bad(
            "/gates".into(),
            format!("A policy has 1–{MAX_GATES} gates."),
            "Add a gate on a suite that doesn't use the training reward.",
        ));
    }
    if !(1..=5).contains(&p.approvals) {
        out.push(bad(
            "/approvals".into(),
            "Ask for 1–5 approvals.",
            "Like 1.",
        ));
    }
    for (i, g) in p.gates.iter().enumerate() {
        let at = format!("/gates/{i}");
        if ids::parse(ids::SUITE, &g.suite_id).is_none() {
            out.push(bad(
                format!("{at}/suite_id"),
                "Use a suite id, `evs_…`.",
                "Pick a suite of this project.",
            ));
        }
        if g.min_value.is_none() && g.vs_baseline.is_none() {
            out.push(bad(
                at.clone(),
                "A gate needs `min_value`, `vs_baseline` or both.",
                "Like `{\"min_value\": 0.6}`.",
            ));
        }
        if g.min_value.is_some_and(|v| !v.is_finite()) {
            out.push(bad(format!("{at}/min_value"), "Use a number.", "Like 0.6."));
        }
        if g.vs_baseline
            .as_ref()
            .is_some_and(|b| !(b.max_drop.is_finite() && b.max_drop >= 0.0))
        {
            out.push(bad(
                format!("{at}/vs_baseline/max_drop"),
                "Use a number of 0 or more.",
                "0 allows no significant drop.",
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_policy_is_checked_and_defaults_apply() {
        let suite = ids::text(ids::SUITE, uuid::Uuid::now_v7());
        let p: Policy = serde_json::from_value(json!({"gates": [
            {"suite_id": suite, "task": "qa", "min_value": 0.5}]}))
        .unwrap();
        assert!(problems(&p).is_empty());
        assert_eq!(
            (p.approvals, p.schema_version.as_str()),
            (1, SCHEMA_VERSION)
        );
        let bad: Policy = serde_json::from_value(json!({"approvals": 9, "gates": [
            {"suite_id": "nope", "task": "qa"},
            {"suite_id": suite, "task": "qa", "vs_baseline": {"max_drop": -1}}]}))
        .unwrap();
        let paths: Vec<String> = problems(&bad).into_iter().map(|e| e.path).collect();
        assert_eq!(
            paths,
            [
                "/approvals",
                "/gates/0/suite_id",
                "/gates/0",
                "/gates/1/vs_baseline/max_drop"
            ]
        );
        let empty: Policy = serde_json::from_value(json!({"gates": []})).unwrap();
        assert!(problems(&empty).iter().all(|e| e.code == "MRL-VAL-323"));
    }
}
