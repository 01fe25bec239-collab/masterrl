//! Refine the launch estimate using staged tensor shapes before the workers start.
//! The model registry keeps the total parameter count, but no per-layer shapes.
use crate::attempts::{spec::safe_relative, AttemptSpec};
use serde_json::Value;
use std::{io::Read, path::Path};

pub(crate) fn first_save(spec: &AttemptSpec, dir: &Path) -> Option<u64> {
    let config = &spec.job_spec;
    let bytes = config["mrl_guard"]["bytes_per_trainable_parameter"].as_u64()?;
    let update = &config["common"]["update"];
    let adapter = matches!(update["strategy"].as_str(), Some("lora" | "qlora"));
    let continued = adapter && spec.inputs.iter().any(|f| f.name == "model_adapter");
    let input = if continued { "model_adapter" } else { "model" };
    let fresh = (adapter && !continued).then_some(&update["lora"]);
    let mut params = 0u64;
    for file in spec
        .inputs
        .iter()
        .filter(|f| f.name == input && f.local_path.ends_with(".safetensors"))
    {
        let path = dir.join(safe_relative(&file.local_path).ok()?);
        params = params.checked_add(trainable(std::fs::File::open(path).ok()?, fresh)?)?;
    }
    (params > 0).then(|| params.saturating_mul(bytes))
}

// Only read the bounded safetensors header. LoRA adds two matrices per
// selected linear layer, with r * (input + output) trainable parameters.
fn trainable(mut file: impl Read, lora: Option<&Value>) -> Option<u64> {
    let mut size = [0; 8];
    file.read_exact(&mut size).ok()?;
    let size = u64::from_le_bytes(size);
    if size > 16 * 1024 * 1024 {
        return None;
    }
    let header: Value = serde_json::from_reader(std::io::BufReader::new(file.take(size))).ok()?;
    let mut count = 0u64;
    for (name, tensor) in header.as_object()? {
        if name == "__metadata__" {
            continue;
        }
        let dims = tensor["shape"].as_array()?;
        let n = if let Some(lora) = lora {
            let (Some(module), [out, input]) = (name.strip_suffix(".weight"), dims.as_slice())
            else {
                continue;
            };
            let leaf = module.rsplit('.').next()?;
            let targeted = match lora["target_modules"].as_array() {
                Some(names) => names.iter().filter_map(Value::as_str).any(|t| {
                    module == t
                        || module
                            .strip_suffix(t)
                            .is_some_and(|prefix| prefix.ends_with('.'))
                }),
                None => !matches!(
                    leaf,
                    "embed_tokens" | "wte" | "word_embeddings" | "lm_head" | "embed_out" | "shared"
                ),
            };
            if !targeted {
                continue;
            }
            lora["r"]
                .as_u64()
                .unwrap_or(16)
                .checked_mul(out.as_u64()?.checked_add(input.as_u64()?)?)?
        } else {
            dims.iter()
                .try_fold(1u64, |acc, dim| acc.checked_mul(dim.as_u64()?))?
        };
        count = count.checked_add(n)?;
    }
    Some(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn frozen_base_fits_an_adapter_save_but_not_a_full_save() {
        let header = br#"{"layers.0.q_proj.weight":{"shape":[4096,4096]},"layers.0.k_proj.weight":{"shape":[1024,4096]},"model.embed_tokens.weight":{"shape":[32000,4096]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        let full = trainable(file.as_slice(), None).unwrap() * 10;
        let lora = json!({"r":8,"target_modules":["q_proj"]});
        let adapter = trainable(file.as_slice(), Some(&lora)).unwrap() * 12;
        assert_eq!(adapter, 8 * 8192 * 12);
        let free = 10 << 20;
        assert!(2 * adapter < free && free < full);
        let all = json!({"r":16,"target_modules":"all-linear"});
        assert_eq!(
            trainable(file.as_slice(), Some(&all)),
            Some(16 * (8192 + 5120))
        );
        assert_eq!(trainable(&u64::MAX.to_le_bytes()[..], None), None);
    }
}
