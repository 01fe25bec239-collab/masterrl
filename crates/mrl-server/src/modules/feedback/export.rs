//! Feedback export (15b S13-T06): the only path from labels to training data.
//!
//! - Mapping: pairwise → `pref.pairwise.v1`, thumbs → `pref.unpaired.v1`, ratings →
//!   `rm.pointwise.v1`, corrections → `sft.messages.v1`.
//! - Per item: a maintainer's decision wins (or drops it); otherwise the majority of the
//!   labels from the chosen source (more than half; ties and pairwise "tie" are dropped),
//!   or the mean for ratings. Gold items are quality probes and never exported.
//! - Sources are never mixed silently: `human` takes people's labels, `ai` the AI judge's,
//!   `both` takes people's labels where an item has them and the AI's otherwise, and each row
//!   says which in `meta.source`.
//! - People are pseudonymous in the data (`ann_` + a hash of the task and the person).
//! - The rows become a new dataset version (P27 checks it like an upload). Labels added
//!   later never change it: they go into the next export.

use super::quality::Label;
use super::spec::category;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use utoipa::ToSchema;
use uuid::Uuid;

/// `POST /feedback/tasks/{ft}:export`.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackExportInput)]
pub struct ExportInput {
    /// The dataset that gets the new version, `ds_…` (same project).
    pub dataset_id: String,
    /// DATA_PREP MinHash similarity cutoff in (0, 1]. Defaults to 0.85.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minhash_threshold: Option<f64>,
    /// `human`, `ai` or `both`.
    #[serde(default = "human")]
    pub source: String,
    /// Leave out people below the task's gold minimum.
    #[serde(default = "yes")]
    pub exclude_failing_gold: bool,
    /// Export below the task's agreement or overlap minimum (maintainers; recorded in the
    /// audit log).
    #[serde(default)]
    pub override_gate: bool,
}

fn human() -> String {
    "human".into()
}

fn yes() -> bool {
    true
}

/// The dataset schema of a task kind.
pub fn schema_of(kind: &str) -> &'static str {
    match kind {
        "pairwise" => "pref.pairwise.v1",
        "thumbs" => "pref.unpaired.v1",
        "rating" => "rm.pointwise.v1",
        _ => "sft.messages.v1",
    }
}

/// An item as export reads it.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct Item {
    /// Id.
    pub id: Uuid,
    /// Request.
    pub prompt: String,
    /// First answer.
    pub response_a: String,
    /// Second answer.
    pub response_b: Option<String>,
    /// Gold label (gold items are not exported).
    pub gold: Option<Value>,
}

/// Why items were left out.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize, ToSchema)]
#[schema(as = FeedbackExportDropped)]
pub struct Dropped {
    /// Gold items.
    pub gold: u64,
    /// No labels from the chosen source.
    pub unlabelled: u64,
    /// Fewer usable votes than the task requires.
    #[serde(default)]
    pub insufficient_overlap: u64,
    /// No majority, or a pairwise tie.
    pub no_majority: u64,
    /// Dropped by a maintainer's decision.
    pub discarded: u64,
    /// Labels left out because their person failed gold.
    pub failing_gold_labels: u64,
}

/// `ann_` + 12 hex characters: the same person gets the same name within a task only.
pub fn pseudonym(task: Uuid, who: &str) -> String {
    let mut h = Sha256::new();
    h.update(task.as_bytes());
    h.update(who.as_bytes());
    let hex = crate::modules::datasets::store::hex(&h.finalize());
    format!("ann_{}", &hex[..12])
}

/// The rows of an export, in item order.
#[allow(clippy::too_many_arguments)]
pub fn rows(
    task: Uuid,
    kind: &str,
    items: &[Item],
    labels: &[Label],
    resolutions: &BTreeMap<Uuid, Option<Value>>,
    source: &str,
    failing: &BTreeSet<String>,
    required_votes: u32,
) -> (Vec<Value>, Dropped, BTreeSet<Uuid>) {
    let mut dropped = Dropped::default();
    let mut by_item: BTreeMap<Uuid, (Vec<&Label>, Vec<&Label>)> = BTreeMap::new();
    for l in labels.iter().filter(|l| l.value.is_some()) {
        let e = by_item.entry(l.item_id).or_default();
        if l.annotator_kind == "human" {
            if failing.contains(&l.annotator) {
                dropped.failing_gold_labels += 1;
                continue;
            }
            e.0.push(l);
        } else {
            e.1.push(l);
        }
    }
    let task_text = mrl_domain::ids::FeedbackTaskId::from_uuid(task).to_string();
    let mut out = Vec::new();
    let mut providers = BTreeSet::new();
    for item in items {
        if item.gold.is_some() {
            dropped.gold += 1;
            continue;
        }
        let (people, ai) = by_item.remove(&item.id).unwrap_or_default();
        let (votes, tag) = match source {
            "ai" => (ai, "ai_pref"),
            "both" if people.is_empty() => (ai, "ai_pref"),
            _ => (people, "human_pref"),
        };
        let decided = resolutions.get(&item.id);
        if let Some(None) = decided {
            dropped.discarded += 1;
            continue;
        }
        if votes.is_empty() && decided.is_none() {
            dropped.unlabelled += 1;
            continue;
        }
        if decided.is_none() && votes.len() < required_votes as usize {
            dropped.insufficient_overlap += 1;
            continue;
        }
        let versions: BTreeSet<i32> = votes
            .iter()
            .filter(|_| decided.is_none())
            .map(|l| l.guideline_version)
            .collect();
        let annotators: Vec<String> = votes
            .iter()
            .filter(|_| decided.is_none())
            .map(|l| pseudonym(task, &l.annotator))
            .collect();
        let meta = json!({
            "source": if decided.is_some() { "resolution" } else { tag },
            "feedback_task": task_text,
            "item": super::item_id_text(item.id),
            "votes": annotators.len(),
            "guideline_versions": versions,
            "annotators": annotators,
        });
        let decided = decided.and_then(Option::as_ref);
        match kind {
            "correction" => {
                let texts: Vec<&str> = match decided {
                    Some(v) => v["text"].as_str().into_iter().collect(),
                    None => votes
                        .iter()
                        .filter_map(|l| l.value.as_ref()?.get("text")?.as_str())
                        .collect(),
                };
                for t in texts {
                    out.push(json!({"messages": [
                        {"role": "user", "content": item.prompt},
                        {"role": "assistant", "content": t}],
                        "meta": meta}));
                }
            }
            "rating" => {
                let scores: Vec<f64> = match decided {
                    Some(v) => v["rating"].as_f64().into_iter().collect(),
                    None => votes
                        .iter()
                        .filter_map(|l| l.value.as_ref()?.get("rating")?.as_f64())
                        .collect(),
                };
                if scores.is_empty() {
                    dropped.unlabelled += 1;
                    continue;
                }
                let score = scores.iter().sum::<f64>() / scores.len() as f64;
                out.push(json!({"prompt": item.prompt, "completion": item.response_a,
                    "score": score, "meta": meta}));
            }
            _ => {
                let winner = match decided {
                    Some(v) => category(v),
                    None => {
                        let cats: Vec<(String, String)> = votes
                            .iter()
                            .filter_map(|l| {
                                Some((l.annotator.clone(), category(l.value.as_ref()?)?))
                            })
                            .collect();
                        super::quality::majority(&cats)
                    }
                };
                match (kind, winner.as_deref(), item.response_b.as_deref()) {
                    ("pairwise", Some(w @ ("a" | "b")), Some(b)) => {
                        let (chosen, rejected) = if w == "a" {
                            (&item.response_a[..], b)
                        } else {
                            (b, &item.response_a[..])
                        };
                        if decided.is_none() && tag == "ai_pref" {
                            providers.extend(votes.iter().filter_map(|label| {
                                (label.value.as_ref().and_then(category).as_deref() == Some(w))
                                    .then_some(label.provider_id)
                                    .flatten()
                            }));
                        }
                        out.push(json!({"prompt": item.prompt, "chosen": chosen,
                            "rejected": rejected, "annotator_ids": meta["annotators"],
                            "meta": meta}));
                    }
                    ("thumbs", Some(t @ ("up" | "down")), _) => {
                        out.push(json!({"prompt": item.prompt, "completion": item.response_a,
                            "label": t == "up", "meta": meta}));
                    }
                    _ => dropped.no_majority += 1,
                }
            }
        }
    }
    (out, dropped, providers)
}

/// The JSONL bytes of `rows`.
pub fn jsonl(rows: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in rows {
        out.extend_from_slice(r.to_string().as_bytes());
        out.push(b'\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use time::OffsetDateTime;

    fn item(n: u128, gold: bool) -> Item {
        Item {
            id: Uuid::from_u128(n),
            prompt: format!("p{n}"),
            response_a: format!("a{n}"),
            response_b: Some(format!("b{n}")),
            gold: gold.then(|| json!({"choice": "a"})),
        }
    }

    fn vote(n: u128, who: &str, kind: &str, choice: &str) -> Label {
        Label {
            item_id: Uuid::from_u128(n),
            guideline_version: 1,
            annotator: who.into(),
            annotator_kind: kind.into(),
            provider_id: (kind == "ai_judge").then(Uuid::nil),
            value: Some(json!({"choice": choice})),
            skip_reason: None,
            time_ms: None,
            gold: None,
            created_at: OffsetDateTime::UNIX_EPOCH,
        }
    }

    #[test]
    fn pairwise_rows_follow_majority_decisions_and_sources() {
        let task = Uuid::from_u128(7);
        let items: Vec<Item> = (1..=5).map(|n| item(n, n == 5)).collect();
        let labels = vec![
            vote(1, "usr_1", "human", "b"),
            vote(1, "usr_2", "human", "b"),
            vote(1, "usr_3", "human", "a"),
            vote(2, "usr_1", "human", "a"),
            vote(2, "usr_2", "human", "b"),
            vote(3, "ai:x", "ai_judge", "a"),
            Label {
                provider_id: Some(Uuid::from_u128(10)),
                ..vote(3, "ai:y", "ai_judge", "a")
            },
            Label {
                provider_id: Some(Uuid::from_u128(11)),
                ..vote(3, "ai:z", "ai_judge", "b")
            },
            Label {
                provider_id: Some(Uuid::from_u128(12)),
                ..vote(1, "ai:w", "ai_judge", "b")
            },
            Label {
                provider_id: Some(Uuid::from_u128(13)),
                ..vote(5, "ai:m", "ai_judge", "a")
            },
            vote(4, "usr_bad", "human", "a"),
        ];
        let failing = BTreeSet::from(["usr_bad".to_owned()]);
        let decisions = BTreeMap::from([(Uuid::from_u128(2), Some(json!({"choice": "a"})))]);
        let (rows, dropped, providers) = rows(
            task, "pairwise", &items, &labels, &decisions, "human", &failing, 1,
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(
            (rows[0]["chosen"].as_str(), rows[0]["rejected"].as_str()),
            (Some("b1"), Some("a1"))
        );
        assert!(providers.is_empty());
        assert_eq!(rows[0]["meta"]["source"], "human_pref");
        assert_eq!(rows[1]["meta"]["source"], "resolution");
        assert_eq!(rows[1]["chosen"], "a2");
        let names = rows[0]["annotator_ids"].to_string();
        assert!(names.contains("ann_") && !names.contains("usr_"), "{names}");
        assert_eq!(
            dropped,
            Dropped {
                gold: 1,
                unlabelled: 2,
                no_majority: 0,
                insufficient_overlap: 0,
                discarded: 0,
                failing_gold_labels: 1
            }
        );
        // `both` fills in AI labels where people gave none, and says so.
        let (rows, _, providers) = super::rows(
            task,
            "pairwise",
            &items,
            &labels,
            &BTreeMap::new(),
            "both",
            &failing,
            1,
        );
        let ai: Vec<&Value> = rows
            .iter()
            .filter(|r| r["meta"]["source"] == "ai_pref")
            .collect();
        assert_eq!(
            providers,
            BTreeSet::from([Uuid::nil(), Uuid::from_u128(10)])
        );
        assert_eq!(ai.len(), 1);
        assert_eq!(ai[0]["prompt"], "p3");
        // A discarded item is gone even with labels.
        let gone = BTreeMap::from([(Uuid::from_u128(1), None)]);
        let (rows, d, _) = super::rows(
            task, "pairwise", &items, &labels, &gone, "human", &failing, 1,
        );
        assert_eq!((rows.len(), d.discarded, d.no_majority), (0, 1, 1));
    }

    #[test]
    fn overlap_is_checked_after_excluding_failed_gold_unless_resolved() {
        let items = [item(1, false), item(2, false)];
        let labels = [
            vote(1, "usr_1", "human", "a"),
            vote(1, "usr_bad", "human", "a"),
            vote(2, "usr_1", "human", "b"),
        ];
        let decisions = BTreeMap::from([(items[1].id, Some(json!({"choice":"a"})))]);
        let (out, dropped, _) = rows(
            Uuid::nil(),
            "pairwise",
            &items,
            &labels,
            &decisions,
            "human",
            &BTreeSet::from(["usr_bad".into()]),
            2,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["meta"]["source"], "resolution");
        assert_eq!(dropped.insufficient_overlap, 1);
        assert_eq!(dropped.failing_gold_labels, 1);
    }

    #[test]
    fn other_kinds_map_to_their_schemas() {
        let task = Uuid::nil();
        let mut it = item(1, false);
        it.response_b = None;
        let mut l = vote(1, "usr_1", "human", "x");
        for (kind, value, field) in [
            ("thumbs", json!({"thumb": "up"}), "label"),
            ("rating", json!({"rating": 4}), "score"),
            ("correction", json!({"text": "better"}), "messages"),
        ] {
            l.value = Some(value);
            let (rows, _, _) = rows(
                task,
                kind,
                std::slice::from_ref(&it),
                std::slice::from_ref(&l),
                &BTreeMap::new(),
                "human",
                &BTreeSet::new(),
                1,
            );
            assert!(rows[0].get(field).is_some(), "{kind}: {}", rows[0]);
        }
        assert_eq!(schema_of("thumbs"), "pref.unpaired.v1");
        assert_ne!(
            pseudonym(Uuid::nil(), "a"),
            pseudonym(Uuid::from_u128(1), "a")
        );
        assert_eq!(jsonl(&[json!({"a": 1})]), b"{\"a\":1}\n");
    }
}
