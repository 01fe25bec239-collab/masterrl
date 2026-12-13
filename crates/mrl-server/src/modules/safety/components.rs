//! Only a fixed, linear reward can be attributed from raw component means.

use super::detectors::{Component, History};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

const RAW: &str = "rl/reward/mean";
pub(super) const NORMALIZED: &str = "rl/reward/normalized_mean";
const MEAN: &str = "rl/reward/component/<id>/mean";
const SHARE: &str = "rl/reward/component/<id>/weight_share";
const PRIMARY: &str = "rl/reward/component/<id>/primary";
pub(super) const INPUTS: &[&str] = &[RAW, NORMALIZED, MEAN, SHARE, PRIMARY];

#[derive(Default)]
pub(super) struct Policy {
    total: f64,
    parts: Vec<Component>,
}

impl Policy {
    pub fn pinned(document: &Value) -> Option<Self> {
        let spec = &document["spec"];
        let aggregation = &spec["aggregation"];
        let components = spec["components"].as_array()?;
        if components.len() < 2
            || aggregation["where"] != "platform"
            || aggregation["method"] != "weighted_sum"
            || spec.get("clipping").is_some()
            || ["gates", "shaping"].iter().any(|key| {
                spec.get(key)
                    .is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty))
            })
            || spec.get("normalization").is_some_and(|n| {
                !n.as_object()
                    .is_some_and(|o| o.values().all(|v| v == "none"))
            })
        {
            return None;
        }
        let mut ids = HashSet::new();
        let mut policy = Self::default();
        for c in components {
            let id = c["id"].as_str()?;
            let weight = c["weight"].as_f64()?;
            if id.is_empty()
                || !ids.insert(id)
                || SHARE.replace("<id>", id).chars().count() > 200
                || c.get("when").is_some()
                || weight < 0.0
                || !weight.is_finite()
            {
                return None;
            }
            policy.total += weight;
            policy.parts.push(Component {
                id: id.to_owned(),
                metric: MEAN.replace("<id>", id),
                primary: c.get("primary").map_or(Some(false), Value::as_bool)?,
                weight_share: weight,
            });
        }
        if !policy.total.is_finite()
            || policy.total <= 0.0
            || policy.parts.iter().filter(|c| c.primary).count() != 1
        {
            return None;
        }
        for c in &mut policy.parts {
            c.weight_share /= policy.total;
        }
        Some(policy)
    }

    pub fn enabled(&self) -> bool {
        !self.parts.is_empty()
    }

    pub fn names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for &name in super::registry::DETECTORS.iter().flat_map(|d| d.inputs) {
            if name.contains("<id>") {
                names.extend(self.parts.iter().map(|c| name.replace("<id>", &c.id)));
            } else if name != NORMALIZED || self.enabled() {
                names.push(name.to_owned());
            }
        }
        names
    }

    // Only the winning reading of each metric is eligible. A partial update
    // must never borrow fields from a previous batch at the same step.
    pub fn populate(&self, history: &mut History, batches: &HashMap<i64, HashMap<String, i64>>) {
        let Some(mut normalized) = history.series.remove(NORMALIZED) else {
            return;
        };
        normalized.retain(|step, value| {
            batches
                .get(step)
                .is_some_and(|ids| self.validate(history, *step, *value, ids).is_some())
        });
        history.series.insert(NORMALIZED.into(), normalized);
        // The detector only needs validated means in each replay window.
        for c in &self.parts {
            history.series.remove(&PRIMARY.replace("<id>", &c.id));
            history.series.remove(&SHARE.replace("<id>", &c.id));
        }
        history.components.clone_from(&self.parts);
    }

    fn validate(
        &self,
        history: &History,
        step: i64,
        normalized: f64,
        batches: &HashMap<String, i64>,
    ) -> Option<()> {
        let batch = batches.get(NORMALIZED)?;
        let read = |name: &str| {
            if batches.get(name)? != batch {
                return None;
            }
            history
                .series
                .get(name)?
                .get(&step)
                .copied()
                .filter(|v| v.is_finite())
        };
        let mut sum = 0.0;
        let mut magnitude = 0.0;
        for c in &self.parts {
            if read(&PRIMARY.replace("<id>", &c.id))? != f64::from(c.primary)
                || !close(read(&SHARE.replace("<id>", &c.id))?, c.weight_share)
            {
                return None;
            }
            let weighted = c.weight_share * read(&c.metric)?;
            sum += weighted;
            magnitude += weighted.abs();
        }
        // Use the magnitude of the terms for cancellation near zero.
        (close(read(RAW)? / self.total, normalized)
            && magnitude.is_finite()
            && (sum - normalized).abs() <= 1e-12 * magnitude)
            .then_some(())
    }
}

// Python sums batch totals before averaging. Summing means instead can
// differ slightly after floating-point arithmetic and JSON decoding.
fn close(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_explicit_fixed_platform_sums_expand_component_metrics() {
        let policy = json!({"spec": {
            "components": [{"id":"first", "weight":9}, {"id":"main", "weight":1, "primary":true}],
            "aggregation":{"method":"weighted_sum", "where":"platform"},
            "normalization":{"per_component":"none", "final":"none"}, "gates":[], "shaping":[]
        }});
        let pinned = Policy::pinned(&policy).unwrap();
        assert!(pinned.parts[1].primary);
        assert_eq!(pinned.parts[1].weight_share, 0.1);
        assert!(pinned.names().iter().all(|name| !name.contains("<id>")));
        for (path, value) in [
            ("/components/0/primary", json!(true)),
            ("/components/1/primary", json!(false)),
            ("/components/0/id", json!("main")),
            ("/components/0/id", json!("a".repeat(169))),
            ("/components/0/weight", json!(-1)),
            ("/components/0/when", json!("sample.test")),
            ("/aggregation/method", json!("product")),
            ("/aggregation/where", json!("engine")),
            ("/normalization/final", json!("minmax")),
            ("/normalization/per_component", json!("rank_in_group")),
            ("/clipping", json!({"min":0, "max":1})),
            ("/gates", json!([{}])),
            ("/shaping", json!([{}])),
        ] {
            let mut invalid = policy.clone();
            let (parent, field) = path.rsplit_once('/').unwrap();
            invalid["spec"].pointer_mut(parent).unwrap()[field] = value;
            assert!(Policy::pinned(&invalid).is_none(), "{path}");
        }
    }
}
