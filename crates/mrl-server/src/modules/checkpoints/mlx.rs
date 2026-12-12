//! The fixed settings written by mlx-sft-v1. Tokenization determines the number
//! of examples, and the base model's dtype can select either adapter precision.
use serde_json::{json, Value};
use std::collections::HashSet;

pub(super) fn valid_state(state: &Value, step: i64, kind: &str, resolved: &Value) -> bool {
    let common = &resolved["common"];
    let engine = &resolved["engine"];
    let update = &common["update"];
    let strategy = update["strategy"].as_str().unwrap_or("lora");
    let adapter = strategy != "full";
    let expected_kind = if adapter {
        "adapter_only"
    } else {
        "full_resume"
    };
    let plan = &state["plan"];
    // Older plans omit epoch_bounded. The adapter explicitly supports them.
    let plan_len = match plan.get("epoch_bounded") {
        None => 4,
        Some(Value::Bool(true)) => 5,
        _ => return false,
    };
    if state["format"] != "mlx-sft-v1"
        || state["step"].as_i64() != Some(step)
        || step < 0
        || state["strategy"] != strategy
        || !matches!(strategy, "full" | "lora" | "qlora")
        || kind != expected_kind
        || state["optimizer"] != engine["optim"].as_str().unwrap_or("adamw")
        || !matches!(
            state["optimizer"].as_str(),
            Some("adamw" | "adam" | "sgd" | "adafactor")
        )
        || !plan.as_object().is_some_and(|p| p.len() == plan_len)
        || plan["examples"].as_u64().unwrap_or(0) == 0
        || plan["seed"] != common["seed"].as_u64().unwrap_or(0)
        || plan["batch_size"] != engine["per_device_train_batch_size"].as_u64().unwrap_or(4)
        || plan["accumulation"] != engine["gradient_accumulation_steps"].as_u64().unwrap_or(1)
        || state.get("num_tokens").is_some_and(|n| !n.is_u64())
    {
        return false;
    }
    match common["precision"].as_str().unwrap_or("auto") {
        "auto" if state["precision"] == "fp32" || adapter && state["precision"] == "bf16" => {}
        p @ ("bf16" | "fp32") if state["precision"] == p => {}
        _ => return false,
    }
    let quantization = if strategy == "qlora" {
        json!({"bits":engine["quantization_bits"].as_u64().unwrap_or(4),
            "group_size":engine["quantization_group_size"].as_u64().unwrap_or(64)})
    } else {
        Value::Null
    };
    if state.get("quantization") != Some(&quantization) {
        return false;
    }
    if !adapter {
        return state.get("lora") == Some(&Value::Null);
    }
    let saved = &state["lora"];
    let expected = &update["lora"];
    saved.as_object().is_some_and(|m| m.len() == 4)
        && saved["r"] == expected["r"].as_u64().unwrap_or(16)
        && saved["alpha"].as_f64() == Some(expected["alpha"].as_f64().unwrap_or(32.0))
        && saved["dropout"].as_f64() == Some(expected["dropout"].as_f64().unwrap_or(0.05))
        && expected.get("target_modules").map_or_else(
            || saved["target_modules"] == "all-linear",
            |targets| saved["target_modules"] == *targets,
        )
}

// MLX restores plain PEFT pairs only. Reject extra tensors (including embedding
// adapters) and make sure the config describes the layers actually present.
pub(super) fn valid_adapter(state: &Value, config: &Value, weights: &Value) -> bool {
    let lora = &state["lora"];
    if config["r"] != lora["r"]
        || config["lora_alpha"].as_f64() != lora["alpha"].as_f64()
        || config["lora_dropout"].as_f64() != lora["dropout"].as_f64()
    {
        return false;
    }
    let (Some(targets), Some(header)) = (config["target_modules"].as_array(), weights.as_object())
    else {
        return false;
    };
    let mut modules = HashSet::new();
    for name in header.keys() {
        let Some(module) = name.strip_prefix("base_model.model.").and_then(|key| {
            key.strip_suffix(".lora_A.weight")
                .or_else(|| key.strip_suffix(".lora_B.weight"))
        }) else {
            return false;
        };
        let leaf = module.rsplit('.').next().unwrap_or_default();
        if leaf.is_empty() {
            return false;
        }
        modules.insert(leaf);
    }
    targets.len() == modules.len()
        && targets.iter().all(|t| {
            t.as_str().is_some_and(|s| {
                modules.remove(s)
                    && (lora["target_modules"] == "all-linear"
                        || lora["target_modules"]
                            .as_array()
                            .is_some_and(|list| list.contains(t)))
            })
        })
}
