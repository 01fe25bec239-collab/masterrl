//! Append detectors below their part marker. Detector ids and alert codes are durable.

use super::detectors::*;

pub(super) const DETECTORS: &[Detector] = &[
    Detector {
        id: "D-DV-01",
        code: "MRL-MODEL-370",
        title: "Training loss is unstable.",
        inputs: &["train/loss", "train/grad_norm"],
        condition: "Non-finite loss or gradient, or loss above 10× baseline for 3 steps.",
        test: divergence,
    },
    Detector {
        id: "D-GR-01",
        code: "MRL-MODEL-371",
        title: "Training gradients are unusually large.",
        inputs: &["train/grad_norm"],
        condition: "Pre-clip gradients above 10× the 100-step median for 3 steps, or clipped on more than 90% of 50 steps.",
        test: gradients,
    },
    Detector {
        id: "D-KL-01",
        code: "MRL-MODEL-372",
        title: "The model is changing too quickly.",
        inputs: &["rl/kl_ref", "rl/clip_fraction", "rl/approx_kl"],
        condition: "Reference KL above 0.1 or 0.5, clip fraction above 0.3 for 10 steps, or approximate KL above 0.05 for 5 steps.",
        test: policy_shift,
    },
    Detector {
        id: "D-EN-01",
        code: "MRL-MODEL-373",
        title: "The model is giving less varied answers.",
        inputs: &["rl/entropy"],
        condition: "Entropy below 0.05, or below one quarter of baseline for 10 steps.",
        test: entropy,
    },
    Detector {
        id: "D-RC-01",
        code: "MRL-MODEL-374",
        title: "The reward no longer gives a useful training signal.",
        inputs: &["rl/reward/mean", "rl/reward/frac_zero_std_groups"],
        condition: "Reward falls 3 baseline standard deviations for 10 steps, or over 90% of groups have no variation for 20 steps.",
        test: reward_collapse,
    },
    Detector {
        id: "D-RW-01",
        code: "MRL-RWD-370",
        title: "Some answers could not be scored.",
        inputs: &["rl/reward/failure_rate"],
        condition: "Windowed reward failure rate above 2% for a warning or 5% for a pause.",
        test: reward_failures,
    },
    Detector {
        id: "D-PL-01",
        code: "MRL-MODEL-375",
        title: "Training is using answers from older model versions.",
        inputs: &["rl/policy_lag/p99", "rl/policy_lag/max"],
        condition: "Any lag in synchronous mode, or lag above the configured limit for 5 steps in asynchronous mode.",
        test: lag,
    },
    Detector {
        id: "D-SY-01",
        code: "MRL-MODEL-376",
        title: "The trainer and sampler disagree about the model weights.",
        inputs: &[
            "rl/sampling/logp_diff_mean",
            "rl/sampling/probe_logp_diff_mean",
            "rl/sampling/probe_logp_diff_mean_v0",
        ],
        condition: "Sampler mismatch above 5× its version-zero calibration for 3 steps.",
        test: sync,
    },
    Detector {
        id: "D-RH-01",
        code: "MRL-RWD-371",
        title: "Rewards are rising without better independent test results.",
        inputs: &["rl/reward/mean", "Independent evaluation"],
        condition: "Reward rises at least 10% of its range while independent evaluation stays flat or falls across 2 or 3 evaluations.",
        test: reward_vs_eval,
    },
    Detector {
        id: "D-RH-02",
        code: "MRL-RWD-372",
        title: "Answer length may be driving the reward.",
        inputs: &[
            "rl/completion/mean_tokens",
            "rl/completion/truncated_frac",
            "rl/completion/reward_length_spearman",
        ],
        condition: "Length drifts more than 50% with reward correlation above 0.5 in magnitude for 10 steps, or truncation exceeds 30%.",
        test: length,
    },
    Detector {
        id: "D-RH-03",
        code: "MRL-RWD-373",
        title: "A minor part of the reward accounts for most of its rise.",
        inputs: super::components::INPUTS,
        condition: "A component weighted below 20% explains over 80% of reward growth over 200 steps while the primary component stays flat.",
        test: components,
    },
    // <mrl:detectors P46>
    // <mrl:detectors P47>
    Detector {
            id: "D-VL-01",
            code: "MRL-MODEL-470",
            title: "The critic is losing accuracy.",
            inputs: &["rl/value_loss", "rl/critic_nonfinite"],
            condition: "Non-finite critic loss or 3 steps above 10× the previous 20-step median.",
            test: |h| {
                if let Some((&step, &1.0)) = h.series.get("rl/critic_nonfinite").and_then(|s| s.last_key_value()) {
                    return Some(Finding { step, onset: step, level: Level::Hold, clear_after: 6 });
                }
                let (step, health) = crate::modules::vl01::critic(h.series.get("rl/value_loss")?)?;
                let (onset, level) = match health {
                    crate::modules::vl01::Health::Clear => (step, Level::Clear),
                    crate::modules::vl01::Health::Spike => (step - 2, Level::Pause),
                    crate::modules::vl01::Health::NonFinite => (step, Level::Hold),
                };
                Some(Finding { step, onset, level, clear_after: 6 })
            },
    },
];
