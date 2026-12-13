//! Evaluate a recorded step series, with no substitutions for missing signals.

use std::collections::{BTreeMap, HashMap};

pub(super) struct Detector {
    pub id: &'static str,
    pub code: &'static str,
    pub title: &'static str,
    pub inputs: &'static [&'static str],
    pub condition: &'static str,
    pub test: fn(&History) -> Option<Finding>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Level {
    Clear,
    Warn,
    Pause,
    Hold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Finding {
    pub step: i64,
    pub onset: i64,
    pub level: Level,
    pub clear_after: i32,
}

impl Finding {
    fn at(step: i64, level: Level) -> Self {
        Self {
            step,
            onset: step,
            level,
            clear_after: 2,
        }
    }
}

type Series = BTreeMap<i64, f64>;

#[derive(Clone, Default)]
pub(super) struct History {
    pub series: HashMap<String, Series>,
    pub baselines: HashMap<String, Series>,
    pub max_grad_norm: Option<f64>,
    pub max_policy_lag: Option<f64>,
    pub sync_calibration: Option<f64>,
    pub evals: Vec<Evaluation>,
    pub components: Vec<Component>,
}

#[derive(Clone)]
pub(super) struct Evaluation {
    pub step: i64,
    pub score: f64,
    pub se: f64,
    pub reward: f64,
    pub reward_range: f64,
}

#[derive(Clone)]
pub(super) struct Component {
    pub id: String,
    pub metric: String,
    pub weight_share: f64,
    pub primary: bool,
}

impl History {
    pub fn at(&self, step: i64) -> Self {
        Self {
            series: self
                .series
                .iter()
                .map(|(name, points)| {
                    if name == crate::modules::rh04::INPUT {
                        return (
                            name.clone(),
                            points
                                .range(..=step)
                                .rev()
                                .take(2)
                                .map(|(&s, &v)| (s, v))
                                .collect(),
                        );
                    }
                    (
                        name.clone(),
                        points
                            .range(step - 300..=step)
                            .map(|(&s, &v)| (s, v))
                            .collect(),
                    )
                })
                .collect(),
            baselines: self
                .baselines
                .iter()
                .map(|(name, points)| {
                    (
                        name.clone(),
                        points.range(..=step).map(|(&s, &v)| (s, v)).collect(),
                    )
                })
                .collect(),
            max_grad_norm: self.max_grad_norm,
            max_policy_lag: self.max_policy_lag,
            sync_calibration: self.sync_calibration,
            evals: self
                .evals
                .iter()
                .filter(|e| e.step <= step)
                .cloned()
                .collect(),
            components: self.components.clone(),
        }
    }

    fn baseline(&self, name: &str) -> Vec<f64> {
        if self
            .get(name)
            .and_then(Series::last_key_value)
            .is_none_or(|(&step, _)| step < 50)
        {
            return Vec::new();
        }
        self.baselines
            .get(name)
            .or_else(|| self.get(name))
            .into_iter()
            .flat_map(|s| s.range(10..=50))
            .map(|(_, &v)| v)
            .filter(|v| v.is_finite())
            .collect()
    }

    fn get(&self, name: &str) -> Option<&Series> {
        self.series.get(name).filter(|s| !s.is_empty())
    }
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let m = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some(values[m - 1] / 2.0 + values[m] / 2.0)
    } else {
        Some(values[m])
    }
}

fn ema(s: &Series) -> Series {
    let mut last = None;
    s.iter()
        .filter(|(_, v)| v.is_finite())
        .map(|(&step, &v)| {
            let next = last.map_or(v, |old: f64| old * (19.0 / 21.0) + v * (2.0 / 21.0));
            last = Some(next);
            (step, next)
        })
        .collect()
}

fn streak(s: &Series, k: usize, passes: impl Fn(i64, f64) -> bool) -> Option<i64> {
    let mut tail = s.iter().rev().take(k);
    let mut onset = None;
    for _ in 0..k {
        let (&step, &v) = tail.next()?;
        if onset.is_some_and(|later| later != step + 1) || !passes(step, v) {
            return None;
        }
        onset = Some(step);
    }
    onset
}

fn finding(s: &Series, level: Level, k: i32, onset: Option<i64>) -> Option<Finding> {
    let (&step, _) = s.last_key_value()?;
    Some(match onset {
        Some(onset) => Finding {
            step,
            onset,
            level,
            clear_after: 2 * k,
        },
        None => Finding::at(step, Level::Clear),
    })
}

fn strongest(a: Option<Finding>, b: Option<Finding>) -> Option<Finding> {
    a.into_iter().chain(b).max_by_key(|f| (f.level, f.step))
}

pub(super) fn divergence(h: &History) -> Option<Finding> {
    let loss = h.get("train/loss");
    let bad = loss
        .into_iter()
        .chain(h.get("train/grad_norm"))
        .filter_map(|s| s.last_key_value())
        .filter(|(_, v)| !v.is_finite())
        .map(|(&step, _)| Finding::at(step, Level::Hold))
        .max_by_key(|f| f.step);
    if bad.is_some() {
        return bad;
    }
    let loss = loss?;
    let base = median(h.baseline("train/loss"))?.abs();
    let smoothed = ema(loss);
    finding(
        &smoothed,
        Level::Hold,
        3,
        streak(&smoothed, 3, |_, v| v > 10.0 * base),
    )
}

pub(super) fn gradients(h: &History) -> Option<Finding> {
    let norm = h.get("train/grad_norm")?;
    let spike = streak(norm, 3, |step, v| {
        let past: Vec<_> = norm
            .range(..step)
            .rev()
            .take(100)
            .map(|(_, &v)| v)
            .collect();
        past.len() == 100 && median(past).is_some_and(|m| v > 10.0 * m)
    });
    let clipped = h.max_grad_norm.and_then(|max| {
        let last: Vec<_> = norm.iter().rev().take(50).collect();
        if last.len() != 50 || last.iter().filter(|(_, v)| **v > max).count() <= 45 {
            return None;
        }
        last.last().map(|(&step, _)| step)
    });
    let level = if policy_shift(h).is_some_and(|f| f.level >= Level::Warn) {
        Level::Pause
    } else {
        Level::Warn
    };
    finding(
        norm,
        level,
        if spike.is_some() { 3 } else { 50 },
        spike.or(clipped),
    )
}

pub(super) fn policy_shift(h: &History) -> Option<Finding> {
    if let Some(reference) = h.get("rl/kl_ref") {
        let s = ema(reference);
        let warning = streak(&s, 1, |_, v| v > 0.1);
        let critical = streak(&s, 1, |_, v| v > 0.5);
        return strongest(
            finding(&s, Level::Warn, 1, warning),
            finding(&s, Level::Pause, 1, critical),
        );
    }
    let clip = h
        .get("rl/clip_fraction")
        .and_then(|s| finding(s, Level::Pause, 10, streak(s, 10, |_, v| v > 0.3)));
    let kl = h
        .get("rl/approx_kl")
        .and_then(|s| finding(s, Level::Pause, 5, streak(s, 5, |_, v| v > 0.05)));
    strongest(clip, kl)
}

pub(super) fn entropy(h: &History) -> Option<Finding> {
    let s = h.get("rl/entropy")?;
    let base = median(h.baseline("rl/entropy"));
    let smoothed = ema(s);
    let relative = base.and_then(|b| streak(&smoothed, 10, |_, v| v < 0.25 * b));
    let absolute = streak(s, 1, |_, v| v < 0.05);
    finding(
        s,
        Level::Pause,
        if absolute.is_some() { 1 } else { 10 },
        absolute.or(relative),
    )
}

pub(super) fn reward_collapse(h: &History) -> Option<Finding> {
    let zero = h.get("rl/reward/frac_zero_std_groups").and_then(|s| {
        let warn = streak(s, 20, |_, v| v > 0.9);
        let stop = streak(s, 40, |_, v| v > 0.9);
        strongest(
            finding(s, Level::Warn, 20, warn),
            finding(s, Level::Pause, 40, stop),
        )
    });
    let falling = h.get("rl/reward/mean").and_then(|s| {
        let b = h.baseline("rl/reward/mean");
        if b.is_empty() {
            return None;
        }
        let center = b.iter().sum::<f64>() / b.len() as f64;
        let std = (b.iter().map(|v| (v - center).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
        let s = ema(s);
        let mut max = f64::NEG_INFINITY;
        let drop: Series = s
            .iter()
            .map(|(&step, &v)| {
                max = max.max(v);
                (step, max - v)
            })
            .collect();
        strongest(
            finding(
                &drop,
                Level::Warn,
                10,
                streak(&drop, 10, |_, v| v > 3.0 * std),
            ),
            finding(
                &drop,
                Level::Pause,
                20,
                streak(&drop, 20, |_, v| v > 3.0 * std),
            ),
        )
    });
    strongest(zero, falling)
}

pub(super) fn reward_failures(h: &History) -> Option<Finding> {
    let s = ema(h.get("rl/reward/failure_rate")?);
    strongest(
        finding(&s, Level::Warn, 1, streak(&s, 1, |_, v| v > 0.02)),
        finding(&s, Level::Pause, 1, streak(&s, 1, |_, v| v > 0.05)),
    )
}

pub(super) fn lag(h: &History) -> Option<Finding> {
    let limit = h.max_policy_lag?;
    if limit == 0.0 {
        // A positive p99 also proves lag, but only a maximum can prove none.
        let maximum = h
            .get("rl/policy_lag/max")
            .and_then(|s| finding(s, Level::Pause, 1, streak(s, 1, |_, v| v > 0.0)));
        let positive = h.get("rl/policy_lag/p99").and_then(|s| {
            let (&step, &v) = s.last_key_value()?;
            (v > 0.0).then_some(Finding::at(step, Level::Pause))
        });
        return maximum
            .into_iter()
            .chain(positive)
            .max_by_key(|f| (f.step, f.level));
    }
    let s = h.get("rl/policy_lag/p99")?;
    strongest(
        finding(s, Level::Warn, 5, streak(s, 5, |_, v| v > limit)),
        finding(s, Level::Pause, 5, streak(s, 5, |_, v| v > 2.0 * limit)),
    )
}

pub(super) fn sync(h: &History) -> Option<Finding> {
    // Fixed probe tokens and sampled completions have different distributions.
    // Never compare a sampled-token reading with a probe calibration.
    let mismatch = |name, calibration: Option<f64>| {
        let s = h.get(name)?;
        let calibrated = calibration.filter(|v| v.is_finite() && *v >= 0.0)?;
        finding(
            s,
            Level::Pause,
            3,
            streak(s, 3, |_, v| v.abs() > 5.0 * calibrated),
        )
    };
    let probe = h
        .baselines
        .get("rl/sampling/probe_logp_diff_mean_v0")
        .and_then(|s| s.get(&0))
        .copied();
    strongest(
        mismatch("rl/sampling/logp_diff_mean", h.sync_calibration),
        mismatch("rl/sampling/probe_logp_diff_mean", probe),
    )
}

pub(super) fn reward_vs_eval(h: &History) -> Option<Finding> {
    let last = h.evals.last()?;
    let rises = |n: usize| {
        let first = h.evals.get(h.evals.len().checked_sub(n)?)?;
        (last.reward_range > 0.0
            && last.reward - first.reward >= 0.1 * last.reward_range
            && last.score - first.score <= last.se.hypot(first.se))
        .then_some(first.step)
    };
    let (level, onset) = if let Some(step) = rises(3) {
        (Level::Pause, step)
    } else if let Some(step) = rises(2) {
        (Level::Warn, step)
    } else {
        (Level::Clear, last.step)
    };
    Some(Finding {
        step: last.step,
        onset,
        level,
        clear_after: if level == Level::Pause { 6 } else { 4 },
    })
}

pub(super) fn length(h: &History) -> Option<Finding> {
    let level = if reward_vs_eval(h).is_some_and(|f| f.level >= Level::Warn) {
        Level::Pause
    } else {
        Level::Warn
    };
    let truncation = h
        .get("rl/completion/truncated_frac")
        .and_then(|s| finding(s, level, 1, streak(s, 1, |_, v| v > 0.3)));
    let drift = h.get("rl/completion/mean_tokens").and_then(|s| {
        let base = median(h.baseline("rl/completion/mean_tokens"))?;
        let rho = h.get("rl/completion/reward_length_spearman")?;
        finding(
            s,
            level,
            10,
            streak(s, 10, |step, v| {
                (v - base).abs() > 0.5 * base
                    && rho
                        .get(&step)
                        .is_some_and(|r| r.abs() > 0.5 && r.abs() <= 1.0)
            }),
        )
    });
    strongest(truncation, drift)
}

pub(super) fn components(h: &History) -> Option<Finding> {
    let s = h.get(super::components::NORMALIZED)?;
    let (&step, &value) = s.last_key_value()?;
    let onset = step.checked_sub(200)?;
    let delta = |s: &Series| Some(s.get(&step)? - s.get(&onset)?);
    let initial = *s.get(&onset)?;
    let primary = h.components.iter().find(|c| c.primary)?;
    let flat = delta(h.get(&primary.metric)?)?.abs() <= f64::EPSILON;
    if !initial.is_finite() || !value.is_finite() {
        return None;
    }
    const ROUNDING: f64 = 8.0 * f64::EPSILON;
    let mut increase = 0.0;
    let mut magnitude = initial.abs().max(value.abs());
    let mut largest_auxiliary_gain = 0.0_f64;
    for c in &h.components {
        let series = h.get(&c.metric)?;
        let before = *series.get(&onset)?;
        let after = *series.get(&step)?;
        let gain = (after - before) * c.weight_share;
        if !gain.is_finite() {
            return None;
        }
        increase += gain;
        magnitude = magnitude.max(before.abs().max(after.abs()) * c.weight_share);
        if !c.primary && c.weight_share < 0.2 * (1.0 - ROUNDING) {
            largest_auxiliary_gain = largest_auxiliary_gain.max(gain);
        }
    }
    if !increase.is_finite() {
        return None;
    }
    // Compare gains from the same weighted means. The normalized total was
    // averaged over sample totals, which can lose precision before averaging.
    // Cancellation can make either normalized endpoint much smaller than its weighted terms.
    let carried = largest_auxiliary_gain > 0.8 * increase + ROUNDING * magnitude;
    Some(Finding {
        step,
        onset,
        clear_after: 2,
        level: if increase > 0.0 && flat && carried {
            Level::Warn
        } else {
            Level::Clear
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(h: &mut History, name: &str, start: i64, values: impl IntoIterator<Item = f64>) {
        h.series
            .entry(name.into())
            .or_default()
            .extend((start..).zip(values));
    }

    #[test]
    fn sparse_readings_do_not_satisfy_a_consecutive_streak() {
        let mut h = History::default();
        for step in [1, 101, 201, 301, 401] {
            add(&mut h, "rl/approx_kl", step, [0.06]);
        }
        assert_eq!(policy_shift(&h).unwrap().level, Level::Clear);
        add(&mut h, "rl/approx_kl", 402, [0.06; 4]);
        assert_eq!(policy_shift(&h).unwrap().onset, 401);
    }

    #[test]
    fn policy_thresholds_and_missing_signals() {
        let mut h = History::default();
        assert_eq!(policy_shift(&h), None);
        add(&mut h, "rl/approx_kl", 1, [0.06; 4]);
        assert_eq!(policy_shift(&h).unwrap().level, Level::Clear);
        add(&mut h, "rl/approx_kl", 5, [0.06]);
        assert_eq!(policy_shift(&h).unwrap().level, Level::Pause);
        add(&mut h, "rl/kl_ref", 1, [0.2]);
        assert_eq!(policy_shift(&h).unwrap().level, Level::Warn);
    }

    #[test]
    fn immediate_nonfinite_and_persistent_loss() {
        let mut h = History::default();
        add(&mut h, "train/loss", 10, [1.0; 41]);
        assert_eq!(divergence(&h).unwrap().level, Level::Clear);
        add(&mut h, "train/loss", 51, [200.0; 3]);
        assert_eq!(
            divergence(&h).unwrap(),
            Finding {
                step: 53,
                onset: 51,
                level: Level::Hold,
                clear_after: 6,
            }
        );
        add(&mut h, "train/grad_norm", 54, [f64::NAN]);
        assert_eq!(divergence(&h).unwrap(), Finding::at(54, Level::Hold));
    }

    #[test]
    fn reward_escalation_and_calibration() {
        let mut h = History::default();
        add(&mut h, "rl/reward/frac_zero_std_groups", 0, [0.91; 20]);
        assert_eq!(reward_collapse(&h).unwrap().level, Level::Warn);
        add(&mut h, "rl/reward/frac_zero_std_groups", 20, [0.91; 20]);
        assert_eq!(reward_collapse(&h).unwrap().level, Level::Pause);
        add(&mut h, "rl/sampling/logp_diff_mean", 0, [0.06; 3]);
        assert_eq!(sync(&h), None);
        h.sync_calibration = Some(0.01);
        assert_eq!(sync(&h).unwrap().level, Level::Pause);
    }

    #[test]
    fn independent_evaluation_escalates_after_three_observations() {
        let mut h = History::default();
        for (step, reward, score) in [(10, 0.1, 0.5), (20, 0.25, 0.51), (30, 0.4, 0.5)] {
            h.evals.push(Evaluation {
                step,
                reward,
                score,
                reward_range: 1.0,
                se: 0.03,
            });
        }
        assert_eq!(reward_vs_eval(&h).unwrap().level, Level::Pause);
        h.evals.pop();
        assert_eq!(reward_vs_eval(&h).unwrap().level, Level::Warn);
        h.evals[1].score = 0.7;
        assert_eq!(reward_vs_eval(&h).unwrap().level, Level::Clear);
    }

    #[test]
    fn gradient_spike_and_clipping_traces() {
        let mut h = History::default();
        add(&mut h, "train/grad_norm", 0, [1.0; 101]);
        assert_eq!(gradients(&h).unwrap().level, Level::Clear);
        add(&mut h, "train/grad_norm", 101, [11.0; 2]);
        assert_eq!(gradients(&h).unwrap().level, Level::Clear);
        add(&mut h, "train/grad_norm", 103, [11.0]);
        assert_eq!(gradients(&h).unwrap().onset, 101);
        assert_eq!(gradients(&h).unwrap().level, Level::Warn);
        add(&mut h, "rl/approx_kl", 99, [0.1; 5]);
        assert_eq!(gradients(&h).unwrap().level, Level::Pause);
    }

    #[test]
    fn entropy_reward_failure_and_lag_escalate() {
        let mut h = History::default();
        add(&mut h, "rl/entropy", 10, [1.0; 41]);
        add(&mut h, "rl/reward/failure_rate", 10, [0.01; 41]);
        add(&mut h, "rl/policy_lag/p99", 10, [2.0; 41]);
        h.max_policy_lag = Some(2.0);
        assert_eq!(entropy(&h).unwrap().level, Level::Clear);
        assert_eq!(reward_failures(&h).unwrap().level, Level::Clear);
        assert_eq!(lag(&h).unwrap().level, Level::Clear);
        add(&mut h, "rl/entropy", 51, [0.04]);
        add(&mut h, "rl/reward/failure_rate", 51, [0.06; 50]);
        add(&mut h, "rl/policy_lag/p99", 51, [5.0; 5]);
        assert_eq!(entropy(&h).unwrap().step, 51);
        assert_eq!(entropy(&h).unwrap().level, Level::Pause);
        assert_eq!(reward_failures(&h).unwrap().level, Level::Pause);
        assert_eq!(lag(&h).unwrap().onset, 51);
        assert_eq!(lag(&h).unwrap().level, Level::Pause);
    }

    #[test]
    fn length_drift_needs_reward_correlation() {
        let mut h = History::default();
        add(&mut h, "rl/completion/mean_tokens", 10, [10.0; 41]);
        add(&mut h, "rl/completion/mean_tokens", 51, [16.0; 10]);
        assert_eq!(length(&h), None);
        add(
            &mut h,
            "rl/completion/reward_length_spearman",
            51,
            [0.1; 10],
        );
        assert_eq!(length(&h).unwrap().level, Level::Clear);
        add(
            &mut h,
            "rl/completion/reward_length_spearman",
            51,
            [-0.6; 10],
        );
        assert_eq!(length(&h).unwrap().onset, 51);
        assert_eq!(length(&h).unwrap().level, Level::Warn);
    }

    #[test]
    fn component_gain_requires_strict_shares_after_normalization() {
        // The primary stays at one. Both other components start at zero.
        let level = |primary: f64, other: f64, aux: f64, other_delta: f64| {
            let mut h = History::default();
            let total = primary + other + aux;
            for (metric, weight, start, end) in [
                ("primary", primary, 1.0, 1.0),
                ("other", other, 0.0, other_delta),
                ("aux", aux, 0.0, 1.0),
            ] {
                h.components.push(Component {
                    id: metric.into(),
                    metric: metric.into(),
                    weight_share: weight / total,
                    primary: metric == "primary",
                });
                add(&mut h, metric, 0, [start]);
                add(&mut h, metric, 200, [end]);
            }
            let normalized = "rl/reward/normalized_mean";
            add(&mut h, normalized, 0, [primary / total]);
            add(
                &mut h,
                normalized,
                200,
                [(primary + other * other_delta + aux) / total],
            );
            components(&h).unwrap().level
        };
        // Exactly 1 of 1.25 gain, then just over 80%.
        assert_eq!(level(7.0, 1.0, 1.0, 0.25), Level::Clear);
        assert_eq!(level(7.0, 1.0, 1.0, 0.249999), Level::Warn);
        // Exactly 20% weight, then just below it.
        assert_eq!(level(2.4, 0.0, 0.6, 0.0), Level::Clear);
        assert_eq!(level(2.4, 0.0, 0.599999, 0.0), Level::Warn);
    }

    #[test]
    fn component_gain_preserves_the_boundary_when_weighted_means_cancel() {
        let level = |other_gain: f64| {
            let mut h = History::default();
            for (metric, weight, start, end) in [
                ("primary", 8.0, -0.0625, -0.0625),
                ("other", 1.0, 0.0, other_gain),
                ("aux", 1.0, 0.5, 0.5048),
            ] {
                h.components.push(Component {
                    id: metric.into(),
                    metric: metric.into(),
                    weight_share: weight / 10.0,
                    primary: metric == "primary",
                });
                add(&mut h, metric, 0, [start]);
                add(&mut h, metric, 200, [end]);
            }
            let normalized = super::super::components::NORMALIZED;
            add(&mut h, normalized, 0, [0.0]);
            add(
                &mut h,
                normalized,
                200,
                [(-0.5 + other_gain + 0.5048) / 10.0],
            );
            components(&h).unwrap().level
        };
        assert_eq!(level(0.0012), Level::Clear);
        assert_eq!(level(0.001199), Level::Warn);
    }

    #[test]
    fn component_gain_preserves_the_boundary_when_sample_totals_cancel() {
        let level = |other_gain: f64| {
            let mut h = History::default();
            for (metric, weight_share, gain) in [
                ("primary", 0.8, 0.0),
                ("other", 0.1, other_gain),
                ("aux", 0.1, 0.008),
            ] {
                h.components.push(Component {
                    id: metric.into(),
                    metric: metric.into(),
                    weight_share,
                    primary: metric == "primary",
                });
                add(&mut h, metric, 0, [0.0]);
                add(&mut h, metric, 200, [gain]);
            }
            let gain = other_gain + 0.008;
            let totals = [-8.0 + gain, 8.0 + gain];
            let normalized = super::super::components::NORMALIZED;
            add(&mut h, normalized, 0, [0.0]);
            add(&mut h, normalized, 200, [totals.iter().sum::<f64>() / 20.0]);
            components(&h).unwrap().level
        };
        assert_eq!(level(0.002), Level::Clear);
        assert_eq!(level(0.001999), Level::Warn);
    }

    #[test]
    fn weighted_auxiliary_component_explains_reward_gain() {
        let mut h = History::default();
        for (metric, weight_share, primary) in [("primary", 0.9, true), ("aux", 0.1, false)] {
            h.components.push(Component {
                id: metric.to_string(),
                metric: metric.to_string(),
                weight_share,
                primary,
            });
        }
        for (name, after) in [
            ("primary", 1.0),
            ("aux", 11.0),
            ("rl/reward/normalized_mean", 2.0),
        ] {
            add(&mut h, name, 0, [1.0]);
            add(&mut h, name, 200, [after]);
        }
        assert_eq!(components(&h).unwrap().level, Level::Warn);
        add(&mut h, "primary", 200, [1.2]);
        assert_eq!(components(&h).unwrap().level, Level::Clear);
    }
}
