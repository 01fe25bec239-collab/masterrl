//! Feedback task settings, items and label values, and their checks (MRL-VAL-391).

use crate::error::FieldError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use utoipa::ToSchema;

/// Task kinds.
pub const KINDS: [&str; 4] = ["thumbs", "rating", "pairwise", "correction"];

/// Most items one request adds.
pub const MAX_ITEMS_PER_REQUEST: usize = 2000;
/// Most characters in a prompt or an answer.
pub const MAX_TEXT: usize = 65_536;

const CODE: &str = "MRL-VAL-391";

fn problem(path: impl Into<String>, message: &str, hint: &str) -> FieldError {
    FieldError {
        path: path.into(),
        code: CODE.into(),
        message: message.into(),
        hint: hint.into(),
    }
}

/// How a task hands out and checks work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields, default)]
#[schema(as = FeedbackTaskConfig)]
pub struct TaskConfig {
    /// Ratings: the lowest score (0–10).
    pub scale_min: i64,
    /// Ratings: the highest score (scale_min+1 to 10).
    pub scale_max: i64,
    /// How many people label each item (1–10).
    pub overlap: u32,
    /// Target share of gold assignments per person (0–0.5) while both pools have items.
    pub gold_ratio: f64,
    /// Seconds a person has for an assigned item before it goes back to the queue (60–86400).
    pub assignment_ttl_seconds: u32,
    /// People never label items whose answers they made (`origin.made_by`).
    pub no_self_review: bool,
    /// People below this gold accuracy (with at least 3 gold labels) are left out of
    /// exports when asked.
    pub min_gold_accuracy: f64,
    /// The export gate: Krippendorff's alpha must reach this (when at least 2 people labelled
    /// the same items). 0 turns the gate off.
    pub min_agreement: f64,
}

impl Default for TaskConfig {
    fn default() -> Self {
        Self {
            scale_min: 1,
            scale_max: 5,
            overlap: 1,
            gold_ratio: 0.0,
            assignment_ttl_seconds: 1800,
            no_self_review: true,
            min_gold_accuracy: 0.7,
            min_agreement: 0.0,
        }
    }
}

/// One item to label.
#[derive(Debug, Clone, Default, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackItemInput)]
pub struct ItemInput {
    /// The request the answers respond to.
    pub prompt: String,
    /// The answer (thumbs, rating, correction) or the first of two (pairwise).
    pub response_a: String,
    /// Pairwise: the second answer.
    #[serde(default)]
    pub response_b: Option<String>,
    /// A gold item's expected label, in the task's label shape.
    #[serde(default)]
    pub gold: Option<Value>,
    /// Set `sensitivity` to `restricted-pii` for prompts that require queue clearance.
    /// Where the answers came from, like `{"model_a": "mv_…", "made_by": "usr_…"}`.
    #[serde(default)]
    #[schema(value_type = Option<std::collections::BTreeMap<String, Value>>)]
    pub origin: Option<Value>,
}

/// `POST /projects/{prj}/feedback/tasks`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackTaskInput)]
pub struct TaskInput {
    /// Unique in the project: lowercase letters, digits, `.`, `_` and `-` (1–64).
    pub name: String,
    /// `thumbs`, `rating`, `pairwise` or `correction`.
    pub kind: String,
    /// What labellers read first (Markdown, up to 64 KiB).
    #[serde(default)]
    pub guidelines: String,
    /// Settings; defaults fill missing fields.
    #[serde(default)]
    pub config: Option<TaskConfig>,
    /// Items to label (up to 2000; more can be added later).
    #[serde(default)]
    pub items: Vec<ItemInput>,
    /// Generate answers offline instead of supplying manual items.
    #[serde(default)]
    pub generate: Option<super::generate::GenerationInput>,
}

/// Checks a task name.
pub fn name_ok(name: &str) -> bool {
    let b = name.as_bytes();
    (1..=64).contains(&b.len())
        && b.iter().all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'-')
        })
        && b[0].is_ascii_alphanumeric()
        && b[b.len() - 1].is_ascii_alphanumeric()
}

/// Checks settings.
pub fn check_config(c: &TaskConfig, kind: &str, out: &mut Vec<FieldError>) {
    if kind == "rating" && !(0 <= c.scale_min && c.scale_min < c.scale_max && c.scale_max <= 10) {
        out.push(problem(
            "/config/scale_max",
            "The rating scale must go from a lower to a higher whole number, within 0 to 10.",
            "For example 1 to 5.",
        ));
    }
    if !(1..=10).contains(&c.overlap) {
        out.push(problem(
            "/config/overlap",
            "Each item needs 1 to 10 people.",
            "Use 3 to measure agreement.",
        ));
    }
    if !(0.0..=0.5).contains(&c.gold_ratio) {
        out.push(problem(
            "/config/gold_ratio",
            "The gold share must be 0 to 0.5.",
            "For example 0.1.",
        ));
    }
    if !(60..=86_400).contains(&c.assignment_ttl_seconds) {
        out.push(problem(
            "/config/assignment_ttl_seconds",
            "The time for one item must be 60 to 86400 seconds.",
            "For example 1800 (30 minutes).",
        ));
    }
    for (path, v) in [
        ("/config/min_gold_accuracy", c.min_gold_accuracy),
        ("/config/min_agreement", c.min_agreement),
    ] {
        if !(0.0..=1.0).contains(&v) {
            out.push(problem(
                path,
                "Use a number from 0 to 1.",
                "For example 0.7.",
            ));
        }
    }
}

/// Checks one item for a task of `kind` (path prefix `at`).
pub fn check_item(
    kind: &str,
    config: &TaskConfig,
    at: &str,
    item: &ItemInput,
    out: &mut Vec<FieldError>,
) {
    let text_ok =
        |s: &str| !s.trim().is_empty() && s.chars().count() <= MAX_TEXT && !s.contains('\0');
    if !text_ok(&item.prompt) {
        out.push(problem(
            format!("{at}/prompt"),
            "Each item needs a prompt of at most 65536 characters.",
            "Give the request the answers respond to.",
        ));
    }
    if !text_ok(&item.response_a) {
        out.push(problem(
            format!("{at}/response_a"),
            "Each item needs an answer of at most 65536 characters.",
            "Give the answer to label.",
        ));
    }
    match (kind, item.response_b.as_deref()) {
        ("pairwise", Some(b)) if text_ok(b) => {}
        ("pairwise", _) => out.push(problem(
            format!("{at}/response_b"),
            "Pairwise items need a second answer.",
            "Give the answer to compare with the first.",
        )),
        (_, Some(_)) => out.push(problem(
            format!("{at}/response_b"),
            "Only pairwise items have a second answer.",
            "Leave it out.",
        )),
        (_, None) => {}
    }
    if let Some(g) = &item.gold {
        if kind == "correction" || canonical(kind, config, g).is_err() {
            out.push(problem(
                format!("{at}/gold"),
                "The gold label doesn't fit this task.",
                "Use the task's label shape, like {\"choice\": \"a\"}. Corrections have no gold.",
            ));
        }
    }
    if let Some(o) = &item.origin {
        if !o.is_object() || o.to_string().len() > 4096 {
            out.push(problem(
                format!("{at}/origin"),
                "The origin must be a small object.",
                "For example {\"model_a\": \"mv_…\"}.",
            ));
        }
    }
}

/// Checks a whole task request.
pub fn check_task(input: &TaskInput) -> Result<TaskConfig, Vec<FieldError>> {
    let mut out = Vec::new();
    if !name_ok(&input.name) {
        out.push(problem(
            "/name",
            "Use 1 to 64 lowercase letters, digits, dots, dashes or underscores.",
            "For example support-replies-round-1.",
        ));
    }
    if !KINDS.contains(&input.kind.as_str()) {
        out.push(problem(
            "/kind",
            "This kind of task isn't known.",
            "Use thumbs, rating, pairwise or correction.",
        ));
    }
    if input.guidelines.chars().count() > MAX_TEXT || input.guidelines.contains('\0') {
        out.push(problem(
            "/guidelines",
            "Guidelines are at most 65536 characters.",
            "Shorten them or link to a longer page.",
        ));
    }
    if input.generate.is_some() && !input.items.is_empty() {
        out.push(problem(
            "/generate",
            "Choose generation or manual items.",
            "Leave items empty to generate answers.",
        ));
    }
    let config = input.config.clone().unwrap_or_default();
    check_config(&config, &input.kind, &mut out);
    check_items(&input.kind, &config, &input.items, &mut out);
    if out.is_empty() {
        Ok(config)
    } else {
        Err(out)
    }
}

/// Checks items to add.
pub fn check_items(
    kind: &str,
    config: &TaskConfig,
    items: &[ItemInput],
    out: &mut Vec<FieldError>,
) {
    if items.len() > MAX_ITEMS_PER_REQUEST {
        out.push(problem(
            "/items",
            "At most 2000 items can be added at once.",
            "Add the rest in more requests.",
        ));
        return;
    }
    for (i, item) in items.iter().enumerate() {
        check_item(kind, config, &format!("/items/{i}"), item, out);
        if out.len() >= 20 {
            break;
        }
    }
}

/// The stored label for a submitted `value` (pairwise sides are mapped back by the caller).
/// `Err` says what's wrong in plain words.
pub fn canonical(kind: &str, config: &TaskConfig, value: &Value) -> Result<Value, &'static str> {
    let obj = value.as_object().ok_or("The label must be an object.")?;
    match kind {
        "thumbs" => match (obj.len(), obj.get("thumb").and_then(Value::as_str)) {
            (1, Some(t @ ("up" | "down"))) => Ok(json!({"thumb": t})),
            _ => Err("Thumbs labels are {\"thumb\": \"up\"} or {\"thumb\": \"down\"}."),
        },
        "rating" => match (obj.len(), obj.get("rating").and_then(Value::as_i64)) {
            (1, Some(r)) if (config.scale_min..=config.scale_max).contains(&r) => {
                Ok(json!({"rating": r}))
            }
            _ => Err("Ratings are {\"rating\": n}, a whole number on the task's scale."),
        },
        "pairwise" => match (obj.len(), obj.get("choice").and_then(Value::as_str)) {
            (1, Some(c @ ("a" | "b" | "tie"))) => Ok(json!({"choice": c})),
            _ => Err("Pairwise labels are {\"choice\": \"a\"}, \"b\" or \"tie\"."),
        },
        "correction" => match (obj.len(), obj.get("text").and_then(Value::as_str)) {
            (1, Some(t)) if !t.trim().is_empty() && t.chars().count() <= MAX_TEXT => {
                Ok(json!({"text": t}))
            }
            _ => Err("Corrections are {\"text\": \"…\"}, at most 65536 characters."),
        },
        _ => Err("This kind of task isn't known."),
    }
}

/// A person's pairwise answer in screen terms (`left`, `right`, `tie`) as the stored choice,
/// given whether the item's second answer was shown on the left.
pub fn from_screen(choice: &str, swapped: bool) -> Option<&'static str> {
    match (choice, swapped) {
        ("tie", _) => Some("tie"),
        ("left", false) | ("right", true) => Some("a"),
        ("right", false) | ("left", true) => Some("b"),
        _ => None,
    }
}

/// The label as a category for agreement (`None` for corrections).
pub fn category(value: &Value) -> Option<String> {
    if let Some(t) = value.get("thumb").and_then(Value::as_str) {
        return Some(t.to_owned());
    }
    if let Some(c) = value.get("choice").and_then(Value::as_str) {
        return Some(c.to_owned());
    }
    value
        .get("rating")
        .and_then(Value::as_i64)
        .map(|r| r.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(kind: &str) -> TaskInput {
        TaskInput {
            name: "round-1".into(),
            kind: kind.into(),
            items: vec![ItemInput {
                prompt: "p".into(),
                response_a: "a".into(),
                response_b: (kind == "pairwise").then(|| "b".into()),
                ..ItemInput::default()
            }],
            ..TaskInput::default()
        }
    }

    #[test]
    fn each_kind_checks_its_items_and_labels() {
        for k in KINDS {
            assert!(check_task(&task(k)).is_ok(), "{k}");
        }
        let mut bad = task("pairwise");
        bad.items[0].response_b = None;
        bad.items.push(ItemInput {
            prompt: " ".into(),
            response_a: "x".into(),
            response_b: Some("y".into()),
            gold: Some(json!({"choice": "left"})),
            origin: None,
        });
        let paths: Vec<String> = check_task(&bad)
            .unwrap_err()
            .into_iter()
            .map(|e| e.path)
            .collect();
        assert_eq!(
            paths,
            ["/items/0/response_b", "/items/1/prompt", "/items/1/gold"]
        );
        let c = TaskConfig::default();
        assert_eq!(
            canonical("rating", &c, &json!({"rating": 5})).unwrap(),
            json!({"rating": 5})
        );
        assert!(canonical("rating", &c, &json!({"rating": 6})).is_err());
        assert!(canonical("thumbs", &c, &json!({"thumb": "up", "x": 1})).is_err());
        assert!(canonical("correction", &c, &json!({"text": ""})).is_err());
    }

    #[test]
    fn screen_sides_map_back_through_the_hidden_swap() {
        assert_eq!(from_screen("left", false), Some("a"));
        assert_eq!(from_screen("left", true), Some("b"));
        assert_eq!(from_screen("right", true), Some("a"));
        assert_eq!(from_screen("tie", true), Some("tie"));
        assert_eq!(from_screen("a", false), None);
    }

    #[test]
    fn settings_have_ranges() {
        let mut i = task("rating");
        i.config = Some(TaskConfig {
            scale_min: 5,
            scale_max: 5,
            overlap: 0,
            gold_ratio: 0.9,
            assignment_ttl_seconds: 1,
            min_agreement: 2.0,
            ..TaskConfig::default()
        });
        assert_eq!(check_task(&i).unwrap_err().len(), 5);
        i.name = "Bad Name".into();
        assert_eq!(check_task(&i).unwrap_err()[0].path, "/name");
    }
}
