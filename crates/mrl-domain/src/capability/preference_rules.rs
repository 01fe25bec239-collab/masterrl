//! TRL preference inputs. The matcher checks the manifest's train/eval schemas and
//! required signals. MethodPolicy checks the workspace's experimental setting.

use super::codes::CapabilityRejection as Cap;
use super::manifest::Algorithm;
use super::matcher::{codes, Lookup, Problem, Request};
use serde_json::Value;

/// Reject unsupported reference pins and prevent a mislabeled method from bypassing policy.
pub fn check(req: &Request, method: &Algorithm, out: &mut Vec<Problem>) {
    let id = method.id.as_str();
    let experimental = matches!(id, "orpo" | "cpo" | "simpo" | "online_dpo");
    if !experimental && !matches!(id, "dpo" | "ipo" | "kto" | "reward_model") {
        return;
    }
    let mut reject = |code, path: &str, message: &str| {
        out.push(Problem {
            code,
            path: Some(path.into()),
            message: message.into(),
            hint: None,
        });
    };
    if experimental && method.maturity != "experimental" {
        reject(
            Cap::ExperimentalDisabled.code(),
            "/algorithm_id",
            "This experimental trainer needs an engine with experimental checks enabled.",
        );
    }
    if matches!(&req.model, Lookup::Found(model) if model.is_adapter) {
        reject(
            codes::FIELD_VALUE,
            "/base_model_version_id",
            "Choose full model weights. These trainers cannot start from an adapter.",
        );
    }
    let Some(config) = &req.config else { return };
    if matches!(req.datasets.first(), None | Some(Lookup::NotGiven)) {
        reject(
            codes::INPUT_MISSING,
            "/dataset_version_ids",
            "Choose a training dataset.",
        );
    }
    if req.datasets.len() > 2 || (id == "online_dpo" && req.datasets.len() > 1) {
        reject(codes::DATASET_SCHEMA, "/dataset_version_ids",
            "Choose one training dataset and at most one evaluation dataset. Online DPO accepts training prompts only.");
    }
    if req.model_signals.contains_key("reference")
        || config
            .pointer("/inputs/reference_model_version_id")
            .is_some()
    {
        let message = if method.requires.signals.reference == "required" {
            "This trainer uses the original base model as its reference."
        } else {
            "This trainer does not use a reference model."
        };
        reject(
            codes::FIELD_VALUE,
            "/config/inputs/reference_model_version_id",
            message,
        );
    }
    if id == "kto"
        && config
            .pointer("/engine/per_device_train_batch_size")
            .and_then(Value::as_u64)
            .is_some_and(|n| n < 2)
    {
        reject(
            Cap::KtoBatchTooSmall.code(),
            "/config/engine/per_device_train_batch_size",
            "KTO needs at least two examples per batch on each device.",
        );
    }
    if id == "online_dpo" {
        if let Some(policy) = &req.reward_policy {
            if policy
                .pointer("/spec/aggregation/where")
                .and_then(Value::as_str)
                != Some("platform")
                || ["on_timeout", "on_error"]
                    .iter()
                    .any(|case| policy["spec"]["failure"][case]["action"] == "mask")
            {
                reject(
                    crate::errors::ErrorCode::known(crate::errors::ErrorFamily::Cap, 383),
                    "/reward_version_id",
                    "Online DPO needs a platform reward with a score for both answers.",
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capability::manifest::{Bundle, HardwareClass};
    use crate::capability::matcher::{self, DatasetFacts, Engine, HardwareRequest, Wanted};
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn preference_rejections_use_the_registered_forms() {
        let bundle = Bundle::parse(include_str!(
            "../../../mrl-server/engines/first_party/trl.json"
        ))
        .unwrap();
        let mut manifest = bundle.engine.unwrap();
        let cpu = BTreeSet::from([HardwareClass::Cpu]);
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/rejections/preference/cases.json"
        ))
        .unwrap();
        for case in cases {
            let req = Request {
                algorithm: case["id"].as_str().unwrap().into(),
                config: Some(case.get("config").cloned().unwrap_or_else(|| json!({}))),
                datasets: case["schema"]
                    .as_str()
                    .into_iter()
                    .map(|schema| {
                        Lookup::Found(DatasetFacts {
                            schema: schema.into(),
                            rows: Some(8),
                            streaming: false,
                        })
                    })
                    .collect(),
                reward_attached: case["reward"] == true,
                reward_policy: case.get("policy").cloned(),
                model: Lookup::NotGiven,
                model_signals: Default::default(),
                rollout: false,
                hardware: HardwareRequest {
                    wanted: Wanted::Class(HardwareClass::Cpu),
                    gpus: 0,
                    nodes: 1,
                    gpu_mem_gib: None,
                },
                available: cpu.clone(),
                machines: None,
                resources: None,
            };
            if case["mislabel"] == true {
                let algorithm = manifest
                    .spec
                    .algorithms
                    .iter_mut()
                    .find(|a| a.id == req.algorithm)
                    .unwrap();
                assert_eq!(algorithm.maturity, "experimental");
                algorithm.maturity = "stable".into();
            }
            let problems = matcher::check(
                Engine {
                    manifest: &manifest,
                    schemas: &bundle.schemas,
                    enabled: &cpu,
                },
                &req,
            );
            if let Some(code) = case["expected"].as_str() {
                assert!(
                    problems.iter().any(|p| p.code.to_string() == code),
                    "{case}: {problems:?}"
                );
            } else {
                assert!(problems.is_empty(), "{case}: {problems:?}");
            }
        }
    }
}
