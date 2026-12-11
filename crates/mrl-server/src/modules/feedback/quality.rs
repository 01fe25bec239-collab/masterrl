//! Label quality (15b S13-T05): gold accuracy per person, agreement (Cohen's κ between two
//! people, Krippendorff's α across everyone), disputed items and unusually fast labellers.

use super::spec::{self, TaskConfig};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use time::OffsetDateTime;
use utoipa::ToSchema;
use uuid::Uuid;

/// How distances between labels are measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Categories: equal or not (thumbs, pairwise).
    Nominal,
    /// Numbers: squared difference (ratings).
    Interval,
}

fn delta2(metric: Metric, a: &str, b: &str) -> f64 {
    match metric {
        Metric::Nominal => f64::from(u8::from(a != b)),
        Metric::Interval => match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => (x - y).powi(2),
            _ => f64::from(u8::from(a != b)),
        },
    }
}

/// Krippendorff's α over `units` (each unit: the labels it got; units with fewer than two
/// are skipped). `None` when there is nothing to compare or no variation at all.
pub fn krippendorff_alpha(units: &[Vec<String>], metric: Metric) -> Option<f64> {
    let mut o: BTreeMap<(&str, &str), f64> = BTreeMap::new();
    for u in units.iter().filter(|u| u.len() >= 2) {
        let w = 1.0 / (u.len() as f64 - 1.0);
        for (i, a) in u.iter().enumerate() {
            for (j, b) in u.iter().enumerate() {
                if i != j {
                    *o.entry((a.as_str(), b.as_str())).or_default() += w;
                }
            }
        }
    }
    let mut n_c: BTreeMap<&str, f64> = BTreeMap::new();
    for ((c, _), v) in &o {
        *n_c.entry(c).or_default() += v;
    }
    let n: f64 = n_c.values().sum();
    if n < 2.0 {
        return None;
    }
    let d_o: f64 = o
        .iter()
        .map(|((c, k), v)| v * delta2(metric, c, k))
        .sum::<f64>()
        / n;
    let mut d_e = 0.0;
    for (c, nc) in &n_c {
        for (k, nk) in &n_c {
            d_e += nc * nk * delta2(metric, c, k);
        }
    }
    d_e /= n * (n - 1.0);
    (d_e > 0.0).then(|| 1.0 - d_o / d_e)
}

/// Cohen's κ for two people's labels of the same items. `None` without items or when
/// chance agreement is certain.
pub fn cohen_kappa(pairs: &[(String, String)]) -> Option<f64> {
    if pairs.is_empty() {
        return None;
    }
    let n = pairs.len() as f64;
    let agree = pairs.iter().filter(|(a, b)| a == b).count() as f64 / n;
    let mut first: HashMap<&str, f64> = HashMap::new();
    let mut second: HashMap<&str, f64> = HashMap::new();
    for (a, b) in pairs {
        *first.entry(a).or_default() += 1.0 / n;
        *second.entry(b).or_default() += 1.0 / n;
    }
    let chance: f64 = first
        .iter()
        .map(|(c, p)| p * second.get(c).copied().unwrap_or(0.0))
        .sum();
    (chance < 1.0).then(|| (agree - chance) / (1.0 - chance))
}

/// One person's numbers.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackAnnotatorQuality)]
pub struct Annotator {
    /// The person's id when you manage feedback; otherwise "Labeller N".
    pub annotator: String,
    /// Labels given (skips not counted).
    pub labels: u64,
    /// Items skipped.
    pub skipped: u64,
    /// Gold items labelled, and how many matched.
    pub gold_labelled: u64,
    /// Share of gold items matched (none before the first gold label).
    pub gold_accuracy: Option<f64>,
    /// Below the task's minimum with at least 3 gold labels.
    pub fails_gold: bool,
    /// Median seconds per label.
    pub median_seconds: Option<f64>,
    /// Much faster than everyone else (median under a quarter of the task's).
    pub too_fast: bool,
}

/// `GET /feedback/tasks/{ft}/agreement`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = FeedbackAgreement)]
pub struct Report {
    /// Items in the task.
    pub items: u64,
    /// Items with at least `overlap` labels from people.
    pub complete: u64,
    /// Krippendorff's alpha over people's labels (none for corrections or without overlap).
    pub alpha: Option<f64>,
    /// Mean Cohen's κ over pairs of people who share at least 5 items.
    pub kappa: Option<f64>,
    /// Pairs of people that κ averages.
    pub kappa_pairs: u64,
    /// People.
    pub annotators: Vec<Annotator>,
    /// Items with no clear majority and no decision yet (`fbi_…`, at most 200).
    pub disputed: Vec<String>,
    /// AI labels: labelled, and dropped as inconsistent or unreadable.
    pub ai: AiCounts,
}

/// AI labels of the task.
#[derive(Debug, Clone, Default, Serialize, ToSchema)]
#[schema(as = FeedbackAiCounts)]
pub struct AiCounts {
    /// Usable labels.
    pub labelled: u64,
    /// Dropped: the two orders disagreed.
    pub inconsistent: u64,
    /// Dropped: the answer couldn't be read.
    pub invalid: u64,
}

/// A record as quality and export read it: the latest of each person per item.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct Label {
    /// Item.
    pub item_id: Uuid,
    /// Person or AI judge.
    pub annotator: String,
    /// `human` or `ai_judge`.
    pub annotator_kind: String,
    /// The provider of an AI label.
    pub provider_id: Option<Uuid>,
    /// The label (none when skipped).
    pub value: Option<Value>,
    /// Why it was skipped.
    pub skip_reason: Option<String>,
    /// Milliseconds spent.
    pub time_ms: Option<i32>,
    /// The item's gold label.
    pub gold: Option<Value>,
    /// When.
    pub created_at: OffsetDateTime,
}

/// The current labels of `task` (records later superseded are left out), up to `until`.
pub async fn labels(
    conn: &mut sqlx::PgConnection,
    task: Uuid,
    until: Option<OffsetDateTime>,
) -> Result<Vec<Label>, sqlx::Error> {
    sqlx::query_as(
        "SELECT DISTINCT ON (r.item_id, r.annotator) r.item_id, r.annotator, r.annotator_kind,
                r.provider_id, r.value, r.skip_reason, r.time_ms, i.gold, r.created_at
           FROM feedback_records r JOIN feedback_items i ON i.id = r.item_id
          WHERE r.task_id = $1 AND ($2::timestamptz IS NULL OR r.created_at <= $2)
            AND NOT EXISTS (SELECT 1 FROM feedback_records s
                             WHERE s.supersedes_id = r.id
                               AND ($2::timestamptz IS NULL OR s.created_at <= $2))
          ORDER BY r.item_id, r.annotator, r.created_at DESC, r.id DESC",
    )
    .bind(task)
    .bind(until)
    .fetch_all(conn)
    .await
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    Some(if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    })
}

/// The categories of people's labels per item (gold items included: agreement on them
/// counts too).
pub fn human_units(labels: &[Label]) -> BTreeMap<Uuid, Vec<(String, String)>> {
    let mut by_item: BTreeMap<Uuid, Vec<(String, String)>> = BTreeMap::new();
    for l in labels.iter().filter(|l| l.annotator_kind == "human") {
        if let Some(c) = l.value.as_ref().and_then(spec::category) {
            by_item
                .entry(l.item_id)
                .or_default()
                .push((l.annotator.clone(), c));
        }
    }
    by_item
}

/// The majority label of an item's people, when more than half agree.
pub fn majority(votes: &[(String, String)]) -> Option<String> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, c) in votes {
        *counts.entry(c).or_default() += 1;
    }
    counts
        .into_iter()
        .find(|(_, n)| 2 * n > votes.len())
        .map(|(c, _)| c.to_owned())
}

/// The people below the gold minimum (at least 3 gold labels).
pub fn failing_gold(labels: &[Label], config: &TaskConfig) -> BTreeSet<String> {
    gold_stats(labels)
        .into_iter()
        .filter(|(_, (seen, hit))| {
            *seen >= 3 && (*hit as f64 / *seen as f64) < config.min_gold_accuracy
        })
        .map(|(a, _)| a)
        .collect()
}

fn gold_stats(labels: &[Label]) -> BTreeMap<String, (u64, u64)> {
    let mut out: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for l in labels.iter().filter(|l| l.annotator_kind == "human") {
        if let (Some(g), Some(v)) = (&l.gold, &l.value) {
            let e = out.entry(l.annotator.clone()).or_default();
            e.0 += 1;
            e.1 += u64::from(spec::category(g) == spec::category(v));
        }
    }
    out
}

/// The quality report of a task from its current labels.
pub fn report(
    kind: &str,
    config: &TaskConfig,
    items: u64,
    labels: &[Label],
    resolved: &BTreeSet<Uuid>,
    show_names: bool,
) -> Report {
    let metric = if kind == "rating" {
        Metric::Interval
    } else {
        Metric::Nominal
    };
    let units = human_units(labels);
    let alpha = (kind != "correction")
        .then(|| {
            let u: Vec<Vec<String>> = units
                .values()
                .map(|v| v.iter().map(|(_, c)| c.clone()).collect())
                .collect();
            krippendorff_alpha(&u, metric)
        })
        .flatten();
    // κ over each pair of people sharing at least 5 items.
    let mut pair_items: BTreeMap<(String, String), Vec<(String, String)>> = BTreeMap::new();
    for votes in units.values() {
        for (i, (a, ca)) in votes.iter().enumerate() {
            for (b, cb) in &votes[i + 1..] {
                let (key, pair) = if a < b {
                    ((a.clone(), b.clone()), (ca.clone(), cb.clone()))
                } else {
                    ((b.clone(), a.clone()), (cb.clone(), ca.clone()))
                };
                pair_items.entry(key).or_default().push(pair);
            }
        }
    }
    let kappas: Vec<f64> = pair_items
        .values()
        .filter(|p| p.len() >= 5)
        .filter_map(|p| cohen_kappa(p))
        .collect();
    let kappa = (!kappas.is_empty()).then(|| kappas.iter().sum::<f64>() / kappas.len() as f64);
    let complete = {
        let mut per_item: HashMap<Uuid, u32> = HashMap::new();
        for l in labels
            .iter()
            .filter(|l| l.annotator_kind == "human" && l.value.is_some())
        {
            *per_item.entry(l.item_id).or_default() += 1;
        }
        per_item.values().filter(|n| **n >= config.overlap).count() as u64
    };
    // Gold items have a known answer: a split there is a gold failure, not a dispute.
    let gold_items: BTreeSet<Uuid> = labels
        .iter()
        .filter(|l| l.gold.is_some())
        .map(|l| l.item_id)
        .collect();
    let disputed: Vec<String> = units
        .iter()
        .filter(|(id, v)| {
            v.len() >= 2
                && majority(v).is_none()
                && !resolved.contains(id)
                && !gold_items.contains(id)
        })
        .take(200)
        .map(|(id, _)| super::item_id_text(*id))
        .collect();
    // People, in first-label order, with their numbers.
    let gold = gold_stats(labels);
    let mut people: Vec<String> = Vec::new();
    let mut times: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut counts: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut ordered: Vec<&Label> = labels
        .iter()
        .filter(|l| l.annotator_kind == "human")
        .collect();
    ordered.sort_by_key(|l| l.created_at);
    for l in ordered {
        if !people.contains(&l.annotator) {
            people.push(l.annotator.clone());
        }
        let c = counts.entry(l.annotator.clone()).or_default();
        if l.value.is_some() {
            c.0 += 1;
            if let Some(ms) = l.time_ms {
                times
                    .entry(l.annotator.clone())
                    .or_default()
                    .push(f64::from(ms) / 1000.0);
            }
        } else {
            c.1 += 1;
        }
    }
    let task_median = median(times.values().flatten().copied().collect());
    let annotators = people
        .iter()
        .enumerate()
        .map(|(n, who)| {
            let (seen, hit) = gold.get(who).copied().unwrap_or_default();
            let accuracy = (seen > 0).then(|| hit as f64 / seen as f64);
            let mine = times.get(who).cloned().unwrap_or_default();
            let enough = mine.len() >= 5;
            let med = median(mine);
            Annotator {
                annotator: if show_names {
                    who.clone()
                } else {
                    format!("Labeller {}", n + 1)
                },
                labels: counts.get(who).map_or(0, |c| c.0),
                skipped: counts.get(who).map_or(0, |c| c.1),
                gold_labelled: seen,
                gold_accuracy: accuracy,
                fails_gold: seen >= 3 && accuracy.is_some_and(|a| a < config.min_gold_accuracy),
                median_seconds: med,
                too_fast: enough
                    && people.len() >= 2
                    && matches!((med, task_median), (Some(m), Some(t)) if m < 0.25 * t),
            }
        })
        .collect();
    let mut ai = AiCounts::default();
    for l in labels.iter().filter(|l| l.annotator_kind == "ai_judge") {
        match (l.value.is_some(), l.skip_reason.as_deref()) {
            (true, _) => ai.labelled += 1,
            (false, Some(super::judge::INCONSISTENT)) => ai.inconsistent += 1,
            (false, _) => ai.invalid += 1,
        }
    }
    Report {
        items,
        complete,
        alpha,
        kappa,
        kappa_pairs: kappas.len() as u64,
        annotators,
        disputed,
        ai,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_owned()).collect()
    }

    /// Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", the 4 coders × 12
    /// units example with missing values: nominal α = 0.743, interval α = 0.849.
    fn reference() -> Vec<Vec<String>> {
        let coders: [[&str; 12]; 4] = [
            ["1", "2", "3", "3", "2", "1", "4", "1", "2", "", "", ""],
            ["1", "2", "3", "3", "2", "2", "4", "1", "2", "5", "", "3"],
            ["", "3", "3", "3", "2", "3", "4", "2", "2", "5", "1", ""],
            ["1", "2", "3", "3", "2", "4", "4", "1", "2", "5", "1", ""],
        ];
        (0..12)
            .map(|u| {
                coders
                    .iter()
                    .map(|c| c[u])
                    .filter(|v| !v.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn alpha_matches_the_published_reference_values() {
        let units = reference();
        let nominal = krippendorff_alpha(&units, Metric::Nominal).unwrap();
        let interval = krippendorff_alpha(&units, Metric::Interval).unwrap();
        assert!((nominal - 0.743).abs() < 5e-4, "{nominal}");
        assert!((interval - 0.849).abs() < 5e-4, "{interval}");
        // Full agreement with variation is 1; nothing to compare is none.
        let same = vec![s(&["a", "a"]), s(&["b", "b"])];
        assert_eq!(krippendorff_alpha(&same, Metric::Nominal), Some(1.0));
        assert_eq!(krippendorff_alpha(&[s(&["a"])], Metric::Nominal), None);
        assert_eq!(krippendorff_alpha(&[s(&["a", "a"])], Metric::Nominal), None);
    }

    #[test]
    fn kappa_matches_the_textbook_example() {
        // 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15 → κ = 0.4.
        let mut pairs = Vec::new();
        for (a, b, n) in [
            ("y", "y", 20),
            ("y", "n", 5),
            ("n", "y", 10),
            ("n", "n", 15),
        ] {
            pairs.extend((0..n).map(|_| (a.to_owned(), b.to_owned())));
        }
        assert!((cohen_kappa(&pairs).unwrap() - 0.4).abs() < 1e-12);
        assert_eq!(cohen_kappa(&[]), None);
        assert_eq!(cohen_kappa(&[("a".into(), "a".into())]), None);
    }

    #[test]
    fn majority_needs_more_than_half() {
        let v = |c: &[&str]| -> Vec<(String, String)> {
            c.iter()
                .enumerate()
                .map(|(i, x)| (i.to_string(), (*x).to_owned()))
                .collect()
        };
        assert_eq!(majority(&v(&["a", "a", "b"])), Some("a".into()));
        assert_eq!(majority(&v(&["a", "b"])), None);
        assert_eq!(majority(&v(&["a", "b", "tie"])), None);
    }

    fn label(item: u128, who: &str, v: Value, gold: Option<Value>, ms: i32, at: i64) -> Label {
        Label {
            item_id: Uuid::from_u128(item),
            annotator: who.into(),
            annotator_kind: "human".into(),
            provider_id: None,
            value: Some(v),
            skip_reason: None,
            time_ms: Some(ms),
            gold,
            created_at: OffsetDateTime::from_unix_timestamp(at).unwrap(),
        }
    }

    #[test]
    fn the_report_finds_gold_failures_disputes_and_fast_labellers() {
        let a = |c: &str| serde_json::json!({"choice": c});
        let mut labels = Vec::new();
        for i in 0..6u128 {
            let gold = (i < 3).then(|| a("a"));
            labels.push(label(i, "usr_good", a("a"), gold.clone(), 20_000, i as i64));
            labels.push(label(
                i,
                "usr_fast",
                a(if i < 3 { "b" } else { "a" }),
                gold,
                1_000,
                10 + i as i64,
            ));
        }
        // Item 9: one each way, no majority.
        labels.push(label(9, "usr_good", a("a"), None, 20_000, 30));
        labels.push(label(9, "usr_fast", a("b"), None, 1_000, 31));
        labels.push(label(9, "usr_third", a("b"), None, 18_000, 32));
        labels.push(label(9, "usr_fourth", a("a"), None, 18_000, 33));
        let config = TaskConfig {
            overlap: 2,
            ..TaskConfig::default()
        };
        let r = report("pairwise", &config, 7, &labels, &BTreeSet::new(), true);
        assert_eq!(r.complete, 7);
        assert_eq!(
            r.disputed,
            vec![super::super::item_id_text(Uuid::from_u128(9))]
        );
        let fast = r
            .annotators
            .iter()
            .find(|x| x.annotator == "usr_fast")
            .unwrap();
        assert!(fast.fails_gold && fast.too_fast, "{fast:?}");
        let good = r
            .annotators
            .iter()
            .find(|x| x.annotator == "usr_good")
            .unwrap();
        assert_eq!(
            (good.gold_accuracy, good.fails_gold, good.too_fast),
            (Some(1.0), false, false)
        );
        assert!(r.alpha.is_some() && r.kappa.is_some());
        assert_eq!(
            failing_gold(&labels, &config),
            BTreeSet::from(["usr_fast".to_owned()])
        );
        // Names only for people who manage feedback; a decision clears the dispute.
        let hidden = report(
            "pairwise",
            &config,
            7,
            &labels,
            &BTreeSet::from([Uuid::from_u128(9)]),
            false,
        );
        assert!(hidden
            .annotators
            .iter()
            .all(|x| x.annotator.starts_with("Labeller ")));
        assert!(hidden.disputed.is_empty());
    }
}
