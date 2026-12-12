//! The fixed settings written by mlx-sft-v1. Tokenization determines the number
//! of examples, and the base model's dtype can select either adapter precision.
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};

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

// mlx-lm 0.32.2 loads Llama and Qwen2 weights strictly after removing
// rotary frequencies and an optional duplicate of the tied output head.
// P40 then trains either all parameters or the selected block linears.
pub(super) struct Expected {
    pub weights: HashMap<String, Value>,
    optimizer: HashMap<String, Value>,
    modules: BTreeSet<String>,
    lora: Value,
}

impl Expected {
    pub fn new(state: &Value, config: &Value, model: HashMap<String, Value>) -> Option<Self> {
        if !matches!(config["model_type"].as_str(), Some("llama" | "qwen2")) {
            return None;
        }
        let tied = config
            .get("tie_word_embeddings")
            .map_or(Some(true), Value::as_bool)?;
        let lora = &state["lora"];
        let targets = &lora["target_modules"];
        let mut expected = Self {
            weights: HashMap::new(),
            optimizer: HashMap::from([
                ("step".into(), json!([])),
                ("learning_rate".into(), json!([])),
            ]),
            modules: BTreeSet::new(),
            lora: lora.clone(),
        };
        let optim = state["optimizer"].as_str()?;
        for (name, shape) in model {
            if name.contains("self_attn.rotary_emb.inv_freq") || tied && name == "lm_head.weight" {
                continue;
            }
            if lora.is_null() {
                expected.parameter(optim, &name, &shape)?;
                expected.weights.insert(name, shape);
                continue;
            }
            let Some(module) = name
                .strip_suffix(".weight")
                .filter(|m| m.starts_with("model.layers."))
            else {
                continue;
            };
            let [out, input] = shape.as_array()?.as_slice() else {
                continue;
            };
            let leaf = module.rsplit('.').next()?;
            if targets != "all-linear" && !targets.as_array()?.iter().any(|t| t == leaf) {
                continue;
            }
            let r = lora["r"].as_u64()?;
            expected.modules.insert(leaf.into());
            // Only the PEFT weights are transposed. MLX optimizer slots
            // retain the original parameter names and dimensions.
            for (side, rows, cols) in [("a", input, &lora["r"]), ("b", &lora["r"], out)] {
                expected.parameter(
                    optim,
                    &format!("{module}.lora_{side}"),
                    &json!([rows, cols]),
                )?;
            }
            expected.weights.insert(
                format!("base_model.model.{module}.lora_A.weight"),
                json!([r, input]),
            );
            expected.weights.insert(
                format!("base_model.model.{module}.lora_B.weight"),
                json!([out, r]),
            );
        }
        (!expected.weights.is_empty()).then_some(expected)
    }

    // mlx.optimizers 0.32.4 init_single, with P40's optimizer defaults.
    // SGD initializes v even without momentum. Adafactor factors matrices.
    fn parameter(&mut self, optim: &str, name: &str, shape: &Value) -> Option<()> {
        let mut slot = |suffix: &str, dims| self.optimizer.insert(format!("{name}.{suffix}"), dims);
        match optim {
            "sgd" | "adam" | "adamw" => {
                slot("v", shape.clone());
                if optim != "sgd" {
                    slot("m", shape.clone());
                }
            }
            "adafactor" => match shape.as_array()?.as_slice() {
                [rows, cols] => {
                    slot("exp_avg_sq_row", json!([rows]));
                    slot("exp_avg_sq_col", json!([cols]));
                }
                [_] => {
                    slot("exp_avg_sq", shape.clone());
                }
                _ => return None,
            },
            _ => return None,
        }
        Some(())
    }

    pub fn valid_optimizer(&self, optimizer: &Value) -> bool {
        optimizer.as_object().is_some_and(|h| {
            h.len() == self.optimizer.len()
                && h.iter()
                    .all(|(name, t)| self.optimizer.get(name) == Some(&t["shape"]))
        })
    }

    pub fn matches(&self, header: &serde_json::Map<String, Value>) -> bool {
        header
            .iter()
            .all(|(name, t)| self.weights.get(name) == Some(&t["shape"]))
    }

    pub fn valid_adapter(&self, config: &Value, weights: &Value) -> bool {
        config["r"] == self.lora["r"]
            && config["lora_alpha"].as_f64() == self.lora["alpha"].as_f64()
            && config["lora_dropout"].as_f64() == self.lora["dropout"].as_f64()
            && config["target_modules"] == json!(self.modules)
            && weights
                .as_object()
                .is_some_and(|h| h.len() == self.weights.len() && self.matches(h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_qwen2_linears_use_native_adam_slots() {
        let model = HashMap::from([
            (
                "model.layers.0.self_attn.k_proj.weight".into(),
                json!([8, 32]),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                json!([32, 32]),
            ),
            ("model.layers.0.self_attn.k_proj.bias".into(), json!([8])),
        ]);
        for optim in ["adam", "adamw"] {
            let expected = Expected::new(
                &json!({"optimizer":optim,"lora":{"r":4,"target_modules":["k_proj"]}}),
                &json!({"model_type":"qwen2"}),
                model.clone(),
            )
            .unwrap();
            assert_eq!(expected.weights.len(), 2);
            assert!(expected.valid_optimizer(&json!({
                "step":{"shape":[]},"learning_rate":{"shape":[]},
                "model.layers.0.self_attn.k_proj.lora_a.m":{"shape":[32,4]},
                "model.layers.0.self_attn.k_proj.lora_a.v":{"shape":[32,4]},
                "model.layers.0.self_attn.k_proj.lora_b.m":{"shape":[4,8]},
                "model.layers.0.self_attn.k_proj.lora_b.v":{"shape":[4,8]}
            })));
        }
    }

    #[test]
    fn adafactor_factors_matrices_and_preserves_vectors_after_sanitizing() {
        let expected = Expected::new(
            &json!({"optimizer":"adafactor","lora":null}),
            &json!({"model_type":"llama","tie_word_embeddings":true}),
            HashMap::from([
                ("model.embed_tokens.weight".into(), json!([128, 64])),
                ("lm_head.weight".into(), json!([128, 64])),
                (
                    "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
                    json!([8]),
                ),
                ("model.norm.weight".into(), json!([64])),
            ]),
        )
        .unwrap();
        assert_eq!(expected.weights.len(), 2);
        assert!(expected.valid_optimizer(&json!({
            "step":{"shape":[]},"learning_rate":{"shape":[]},
            "model.embed_tokens.weight.exp_avg_sq_row":{"shape":[128]},
            "model.embed_tokens.weight.exp_avg_sq_col":{"shape":[64]},
            "model.norm.weight.exp_avg_sq":{"shape":[64]}
        })));
    }
}
