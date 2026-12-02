//! Evaluation statistics: 95% percentile-bootstrap intervals of a mean and paired
//! comparisons. Pure and seeded: the same values and seed always give the same interval.
//!
//! The resampler is splitmix64 and the arithmetic is plain sequential `f64` sums, so
//! `mrl_runtime.evals.stats` computes bit-identical numbers (both test against
//! `python/mrl-runtime/tests/evals/fixtures/stats.json`).

use serde::Serialize;

/// Largest `resamples × samples` one interval may cost; more samples get fewer resamples
/// (never under [`MIN_RESAMPLES`]).
pub const WORK_BUDGET: u64 = 20_000_000;
/// Fewest resamples an interval uses.
pub const MIN_RESAMPLES: u32 = 200;

/// splitmix64.
#[derive(Debug, Clone)]
pub struct SplitMix(u64);

impl SplitMix {
    /// Seeded generator.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next value.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// FNV-1a 64 of `text`: seeds derived from ids, so a rerun gives the same interval.
pub fn seed_of(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Resamples to use for `n` samples: `configured`, fewer when `n` is large.
pub fn resamples_for(n: usize, configured: u32) -> u32 {
    let n = n.max(1) as u64;
    let fit = u32::try_from(WORK_BUDGET / n).unwrap_or(u32::MAX);
    configured.min(fit).max(MIN_RESAMPLES)
}

/// A mean with its 95% interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Interval {
    /// Mean.
    pub mean: f64,
    /// 2.5th percentile of resampled means (never above `mean`).
    pub lo: f64,
    /// 97.5th percentile (never below `mean`).
    pub hi: f64,
}

fn mean(values: &[f64]) -> f64 {
    let mut s = 0.0;
    for v in values {
        s += v;
    }
    s / values.len() as f64
}

/// Percentile bootstrap of the mean of `values` with `resamples` resamples. `None` for no
/// values or a non-finite value.
pub fn bootstrap(values: &[f64], resamples: u32, seed: u64) -> Option<Interval> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let m = mean(values);
    let n = values.len();
    if n == 1 || resamples == 0 {
        return Some(Interval {
            mean: m,
            lo: m,
            hi: m,
        });
    }
    let mut rng = SplitMix::new(seed);
    let mut means = Vec::with_capacity(resamples as usize);
    for _ in 0..resamples {
        let mut s = 0.0;
        for _ in 0..n {
            // ponytail: n fits in u64 and the remainder is below n.
            s += values[(rng.next_u64() % n as u64) as usize];
        }
        means.push(s / n as f64);
    }
    means.sort_by(f64::total_cmp);
    let last = (resamples - 1) as f64;
    let lo = means[(0.025 * last).floor() as usize];
    let hi = means[(0.975 * last).ceil() as usize];
    Some(Interval {
        mean: m,
        lo: lo.min(m),
        hi: hi.max(m),
    })
}

/// better, worse or inconclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, utoipa::ToSchema)]
#[serde(rename_all = "snake_case")]
#[schema(as = EvalVerdict)]
pub enum Verdict {
    /// The candidate is better and the interval excludes no change.
    Better,
    /// The candidate is worse and the interval excludes no change.
    Worse,
    /// Too few paired items, or the interval includes no change.
    Inconclusive,
}

/// A paired comparison of one metric.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Paired {
    /// Items both evaluations scored.
    pub n_paired: usize,
    /// Items only the candidate scored.
    pub unpaired_candidate: usize,
    /// Items only the baseline scored.
    pub unpaired_baseline: usize,
    /// Candidate mean over paired items.
    pub candidate: f64,
    /// Baseline mean over paired items.
    pub baseline: f64,
    /// Mean of candidate − baseline, with its 95% interval.
    pub delta: Interval,
    /// The decision.
    pub verdict: Verdict,
    /// Why, in plain words.
    pub reason: String,
}

/// Compares `candidate` and `baseline` values keyed by item id; `higher_is_better` decides
/// the direction, `min_paired` the fewest paired items for a verdict.
pub fn paired(
    candidate: &[(String, f64)],
    baseline: &[(String, f64)],
    higher_is_better: bool,
    min_paired: usize,
    resamples: u32,
    seed: u64,
) -> Paired {
    let base: std::collections::HashMap<&str, f64> =
        baseline.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut cand = Vec::new();
    let mut basev = Vec::new();
    let mut diffs = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (k, v) in candidate {
        if let Some(b) = base.get(k.as_str()) {
            if v.is_finite() && b.is_finite() && seen.insert(k.as_str()) {
                cand.push(*v);
                basev.push(*b);
                diffs.push(v - b);
            }
        }
    }
    let n = diffs.len();
    let empty = Interval {
        mean: 0.0,
        lo: 0.0,
        hi: 0.0,
    };
    let delta = bootstrap(&diffs, resamples_for(n, resamples), seed).unwrap_or(empty);
    let (verdict, reason) = if n == 0 {
        (
            Verdict::Inconclusive,
            "The two evaluations have no items in common.".to_owned(),
        )
    } else if n < min_paired {
        (
            Verdict::Inconclusive,
            format!(
                "Only {n} items are in both evaluations; a verdict needs at least {min_paired}."
            ),
        )
    } else if delta.lo > 0.0 || delta.hi < 0.0 {
        let up = delta.lo > 0.0;
        if up == higher_is_better {
            (
                Verdict::Better,
                "The 95% interval of the change is entirely on the better side.".to_owned(),
            )
        } else {
            (
                Verdict::Worse,
                "The 95% interval of the change is entirely on the worse side.".to_owned(),
            )
        }
    } else {
        (
            Verdict::Inconclusive,
            "The 95% interval of the change includes no change.".to_owned(),
        )
    };
    Paired {
        n_paired: n,
        unpaired_candidate: candidate.len().saturating_sub(n),
        unpaired_baseline: baseline.len().saturating_sub(n),
        candidate: if n == 0 { 0.0 } else { mean(&cand) },
        baseline: if n == 0 { 0.0 } else { mean(&basev) },
        delta,
        verdict,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const FIXTURE: &str =
        include_str!("../../../../../python/mrl-runtime/tests/evals/fixtures/stats.json");

    #[test]
    fn matches_the_shared_fixture_exactly() {
        let doc: Value = serde_json::from_str(FIXTURE).unwrap();
        for case in doc["splitmix"].as_array().unwrap() {
            let mut r = SplitMix::new(case["seed"].as_u64().unwrap());
            let got: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
            let want: Vec<u64> = case["first"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().parse().unwrap())
                .collect();
            assert_eq!(got, want);
        }
        for case in doc["seeds"].as_array().unwrap() {
            assert_eq!(
                seed_of(case["text"].as_str().unwrap()).to_string(),
                case["seed"].as_str().unwrap()
            );
        }
        for case in doc["bootstrap"].as_array().unwrap() {
            let values: Vec<f64> = case["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let i = bootstrap(
                &values,
                case["resamples"].as_u64().unwrap() as u32,
                case["seed"].as_str().unwrap().parse().unwrap(),
            )
            .unwrap();
            assert_eq!(
                i.mean.to_bits(),
                case["mean"].as_f64().unwrap().to_bits(),
                "{case}"
            );
            assert_eq!(
                i.lo.to_bits(),
                case["lo"].as_f64().unwrap().to_bits(),
                "{case}"
            );
            assert_eq!(
                i.hi.to_bits(),
                case["hi"].as_f64().unwrap().to_bits(),
                "{case}"
            );
        }
    }

    #[test]
    fn intervals_cover_the_true_mean_about_95_percent_of_the_time() {
        // Bernoulli(0.3), n = 200: a 95% interval should contain 0.3 in roughly 95% of trials.
        let mut rng = SplitMix::new(11);
        let trials = 300;
        let mut covered = 0;
        for t in 0..trials {
            let values: Vec<f64> = (0..200)
                .map(|_| f64::from(u8::from((rng.next_u64() % 1000) < 300)))
                .collect();
            let i = bootstrap(&values, 400, seed_of(&format!("trial-{t}"))).unwrap();
            if i.lo <= 0.3 && 0.3 <= i.hi {
                covered += 1;
            }
        }
        let rate = f64::from(covered) / f64::from(trials);
        assert!((0.90..=0.99).contains(&rate), "coverage {rate}");
    }

    #[test]
    fn degenerate_inputs() {
        assert_eq!(bootstrap(&[], 100, 1), None);
        assert_eq!(bootstrap(&[1.0, f64::NAN], 100, 1), None);
        let one = bootstrap(&[0.5], 100, 1).unwrap();
        assert_eq!((one.lo, one.mean, one.hi), (0.5, 0.5, 0.5));
        let same = bootstrap(&[1.0; 50], 100, 1).unwrap();
        assert_eq!((same.lo, same.hi), (1.0, 1.0));
    }

    #[test]
    fn resamples_shrink_for_large_tasks_but_never_below_the_floor() {
        assert_eq!(resamples_for(100, 2000), 2000);
        assert_eq!(resamples_for(100_000, 2000), 200);
        assert_eq!(resamples_for(20_000, 2000), 1000);
    }

    #[test]
    fn paired_comparison_direction_and_min_n() {
        let ids = |vals: &[f64]| -> Vec<(String, f64)> {
            vals.iter()
                .enumerate()
                .map(|(i, v)| (format!("s{i}"), *v))
                .collect()
        };
        let base = ids(&[0.0; 150]);
        let better = ids(&[1.0; 150]);
        let p = paired(&better, &base, true, 100, 500, 7);
        assert_eq!((p.verdict, p.n_paired), (Verdict::Better, 150));
        assert_eq!(p.delta.mean, 1.0);
        // Lower loss is better: a drop of 1 is better, a rise worse.
        assert_eq!(
            paired(&base, &better, false, 100, 500, 7).verdict,
            Verdict::Better
        );
        assert_eq!(
            paired(&better, &base, false, 100, 500, 7).verdict,
            Verdict::Worse
        );
        let few = paired(&better[..10], &base, true, 100, 500, 7);
        assert_eq!(few.verdict, Verdict::Inconclusive);
        assert!(few.reason.contains("10 items"), "{}", few.reason);
        assert_eq!(few.unpaired_baseline, 140);
        let mixed: Vec<(String, f64)> = (0..200)
            .map(|i| (format!("s{i}"), f64::from(i % 2)))
            .collect();
        let half: Vec<(String, f64)> = (0..200)
            .map(|i| (format!("s{i}"), f64::from((i + 1) % 2)))
            .collect();
        assert_eq!(
            paired(&mixed, &half, true, 100, 500, 7).verdict,
            Verdict::Inconclusive
        );
        let none = paired(&ids(&[1.0]), &[("x".into(), 0.0)], true, 1, 500, 7);
        assert_eq!((none.verdict, none.n_paired), (Verdict::Inconclusive, 0));
    }
}
