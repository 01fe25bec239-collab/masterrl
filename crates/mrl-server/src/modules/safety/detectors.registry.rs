//! Append detectors below their part marker. Detector ids and alert codes are durable.

use super::detectors::*;

pub(super) const DETECTORS: &[Detector] = &[
    Detector {
        id: "D-DV-01",
        code: "MRL-MODEL-370",
        title: "Training loss is unstable.",
        inputs: &["train/loss", "train/grad_norm"],
        test: divergence,
    },
    Detector {
        id: "D-GR-01",
        code: "MRL-MODEL-371",
        title: "Training gradients are unusually large.",
        inputs: &["train/grad_norm"],
        test: gradients,
    },
    Detector {
        id: "D-KL-01",
        code: "MRL-MODEL-372",
        title: "The model is changing too quickly.",
        inputs: &["rl/kl_ref", "rl/clip_fraction", "rl/approx_kl"],
        test: policy_shift,
    },
    Detector {
        id: "D-EN-01",
        code: "MRL-MODEL-373",
        title: "The model is giving less varied answers.",
        inputs: &["rl/entropy"],
        test: entropy,
    },
    Detector {
        id: "D-RC-01",
        code: "MRL-MODEL-374",
        title: "The reward no longer gives a useful training signal.",
        inputs: &["rl/reward/mean", "rl/reward/frac_zero_std_groups"],
        test: reward_collapse,
    },
    Detector {
        id: "D-RW-01",
        code: "MRL-RWD-370",
        title: "Some answers could not be scored.",
        inputs: &["rl/reward/failure_rate"],
        test: reward_failures,
    },
    Detector {
        id: "D-PL-01",
        code: "MRL-MODEL-375",
        title: "Training is using answers from older model versions.",
        inputs: &["rl/policy_lag/p99"],
        test: lag,
    },
    Detector {
        id: "D-SY-01",
        code: "MRL-MODEL-376",
        title: "The trainer and sampler disagree about the model weights.",
        inputs: &["rl/sampling/logp_diff_mean"],
        test: sync,
    },
    Detector {
        id: "D-RH-01",
        code: "MRL-RWD-371",
        title: "Rewards are rising without better independent test results.",
        inputs: &["rl/reward/mean", "Independent evaluation"],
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
        test: length,
    },
    Detector {
        id: "D-RH-03",
        code: "MRL-RWD-373",
        title: "A minor part of the reward accounts for most of its rise.",
        inputs: &["rl/reward/component/<id>/mean"],
        test: components,
    },
    // <mrl:detectors P46>
    // <mrl:detectors P47>
];
