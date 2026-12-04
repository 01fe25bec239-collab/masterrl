//! Rules shared by engines that train on grouped online rollouts.

use super::codes::CapabilityRejection;
use super::matcher::{Problem, Request};
use serde_json::Value;

/// Refuse rollout settings that cannot produce complete groups.
pub fn check(req: &Request, out: &mut Vec<Problem>) {
    if !matches!(
        req.algorithm.as_str(),
        "grpo" | "dr_grpo" | "dapo" | "gspo" | "rloo" | "reinforce_pp"
    ) {
        return;
    }
    if let Some(problem) = check_groups(req.config.as_ref()) {
        out.push(problem);
    }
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
}
