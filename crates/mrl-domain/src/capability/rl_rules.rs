//! Rules shared by engines that train on grouped online rollouts.

use super::codes::CapabilityRejection;
use super::matcher::{Lookup, Problem, Request};
use crate::resources::{ResourceRequest, WorkloadRole};
use serde_json::Value;

/// Refuse incomplete groups and server-mode jobs without distinct devices.
pub fn check(req: &Request, out: &mut Vec<Problem>) {
    if !grouped_method(&req.algorithm) {
        return;
    }
    out.extend(check_groups(req.config.as_ref()));
    out.extend(check_server(req.rollout_mode(), req.resources.as_ref()));
}

fn grouped_method(algorithm: &str) -> bool {
    matches!(
        algorithm,
        "grpo" | "dr_grpo" | "dapo" | "gspo" | "rloo" | "reinforce_pp"
    )
}

/// Refuse TRL rollouts and model pins that the online trainer cannot use yet.
pub fn check_trl_launch(req: &Request, out: &mut Vec<Problem>) {
    if !grouped_method(&req.algorithm) {
        return;
    }
    if matches!(req.rollout_mode(), Some("colocate" | "server")) {
        out.push(Problem {
            code: crate::errors::ErrorCode::known(crate::errors::ErrorFamily::Cap, 381),
            path: Some("/config/rollout/mode".into()),
            message: "vLLM rollouts are unavailable until the runtime and hardware checks pass."
                .into(),
            hint: Some("Choose HF generation.".into()),
        });
    }
    for (unsupported, path, message) in [
        (
            matches!(&req.model, Lookup::Found(model) if model.is_adapter),
            "/base_model_version_id",
            "TRL online training needs a full-weight base model.",
        ),
        (
            req.model_signals.contains_key("reference"),
            "/config/inputs/reference_model_version_id",
            "TRL online training uses the base model as its reference.",
        ),
    ] {
        if unsupported {
            out.push(Problem {
                code: super::matcher::codes::FIELD_VALUE,
                path: Some(path.into()),
                message: message.into(),
                hint: None,
            });
        }
    }
}

/// Reject reward policies that cannot produce the fixed batch of scalar scores TRL needs.
pub fn check_trl_reward(req: &Request) -> Option<Problem> {
    if !grouped_method(&req.algorithm) {
        return None;
    }
    let policy = req.reward_policy.as_ref()?;
    let (message, hint) = if policy.pointer("/spec/aggregation/where")?.as_str()? != "platform" {
        (
            "TRL needs the platform to combine rewards.",
            "Choose a reward with platform aggregation.",
        )
    } else if [
        "/spec/failure/on_timeout/action",
        "/spec/failure/on_error/action",
    ]
    .iter()
    .any(|path| policy.pointer(path).and_then(Value::as_str) == Some("mask"))
    {
        (
            "TRL cannot remove masked completions from a training group.",
            "Choose a reward that uses an explicit fallback score or fails the whole batch.",
        )
    } else {
        return None;
    };
    Some(Problem {
        code: crate::errors::ErrorCode::known(crate::errors::ErrorFamily::Cap, 383),
        path: Some("/reward_version_id".into()),
        message: message.into(),
        hint: Some(hint.into()),
    })
}

fn check_groups(config: Option<&Value>) -> Option<Problem> {
    let config = config?;
    let batch = config
        .pointer("/engine/per_device_train_batch_size")?
        .as_u64()?;
    let group = config.pointer("/engine/num_generations")?.as_u64()?;
    (group < 2 || batch == 0 || batch % group != 0).then(|| Problem {
        code: CapabilityRejection::GrpoBatchNotDivisible.code(),
        path: Some("/config/engine/per_device_train_batch_size".into()),
        message: "The training batch must hold whole groups of at least two completions.".into(),
        hint: Some("Choose a batch size that is a multiple of the completions per prompt.".into()),
    })
}

fn check_server(mode: Option<&str>, resources: Option<&ResourceRequest>) -> Option<Problem> {
    if mode != Some("server") {
        return None;
    }
    let roles = &resources?.roles;
    let has_gpu = |role| roles.iter().any(|r| r.role == role && r.gpu_count > 0);
    (!has_gpu(WorkloadRole::Trainer)
        || !has_gpu(WorkloadRole::Rollout)
        || roles.iter().any(|r| r.gpu.shared))
    .then(|| Problem {
        code: CapabilityRejection::GrpoServerNeedsSecondGpu.code(),
        path: Some("/resources/roles".into()),
        message: "Server rollout needs a separate GPU from the trainer.".into(),
        hint: Some("Give the trainer and the rollout server each an unshared GPU.".into()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_size_fixtures() {
        let fixtures = [
            include_str!("../../../../tests/fixtures/rejections/rl/groups.json"),
            include_str!("../../../../tests/fixtures/rejections/rl/valid.json"),
        ];
        for fixture in fixtures {
            let case: Value = serde_json::from_str(fixture).unwrap();
            let actual = check_groups(case.get("config")).map(|p| p.code.to_string());
            assert_eq!(actual.as_deref(), case["expected"].as_str(), "{case}");
        }
    }

    #[test]
    fn server_needs_a_gpu_on_both_roles_without_sharing() {
        let case: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/rejections/rl/server-shared-gpu.json"
        ))
        .unwrap();
        let mode = case.pointer("/config/rollout/mode").and_then(Value::as_str);
        let mut resources: ResourceRequest =
            serde_json::from_value(case["resources"].clone()).unwrap();
        let actual = check_server(mode, Some(&resources)).map(|p| p.code.to_string());
        assert_eq!(actual.as_deref(), case["expected"].as_str());
        resources.roles[1].gpu.shared = false;
        assert!(check_server(mode, Some(&resources)).is_none());
        resources.roles[1].gpu_count = 0;
        assert!(check_server(mode, Some(&resources)).is_some());
    }
}
