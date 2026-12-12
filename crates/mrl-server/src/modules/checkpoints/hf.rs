//! Check the immutable, hash-verified copies. Never load tensor data or deserialize pickle.
use super::mlx;
use super::service::{file_path, published_key, storage, CheckpointRow, FileRow};
use crate::modules::jobs::JobsError;
use mrl_storage::Store;
use serde_json::Value;
use std::collections::HashMap;

const INDEX: &str = "model.safetensors.index.json";
const MODEL: &str = "model.safetensors";
const ADAPTER: &str = "adapter_model.safetensors";
const CONFIG: &str = "adapter_config.json";
const MAX_JSON: u64 = 16 << 20;

struct Files<'a> {
    store: &'a Store,
    row: &'a CheckpointRow,
    files: HashMap<&'a str, &'a FileRow>,
}

impl Files<'_> {
    // The index may only refer to an exact, declared file of the right role.
    // Never turn a worker-provided shard name into a storage key.
    async fn read(&self, name: &str, role: &str, tensor: bool) -> Result<Value, JobsError> {
        let Some(f) = self
            .files
            .get(name)
            .filter(|f| f.role == role && f.size_bytes > 0)
        else {
            return Ok(Value::Null);
        };
        let key = if self.row.is_open() {
            published_key(self.store, self.row, f)?
        } else {
            f.object_key.clone()
        };
        read_doc(self.store, &key, f.size_bytes as u64, name, tensor).await
    }

    async fn weights(&self, mlx: Option<&mlx::Expected>) -> Result<Vec<String>, JobsError> {
        if self.row.kind == "adapter_only" {
            let config = self.read(CONFIG, "adapter", false).await?;
            let weights = self.read(ADAPTER, "adapter", true).await?;
            if lora(&config, &weights) && mlx.is_none_or(|m| m.valid_adapter(&config, &weights)) {
                return Ok(vec![CONFIG.into(), ADAPTER.into()]);
            }
            return Ok(vec![]);
        }
        // MLX loads every top-level model*.safetensors file, including
        // unindexed files that can override an otherwise valid tensor.
        let mlx_weights = || {
            self.files.keys().copied().filter(|p| {
                p.starts_with("model") && p.ends_with(".safetensors") && !p.contains('/')
            })
        };
        if !self.files.contains_key(INDEX) {
            if mlx.is_some() && mlx_weights().any(|path| path != MODEL) {
                return Ok(vec![]);
            }
            let weights = self.read(MODEL, "weights", true).await?;
            return Ok(
                if weights.as_object().is_some_and(|h| {
                    has_base_weights(h)
                        && mlx.is_none_or(|m| m.weights.len() == h.len() && m.matches(h))
                }) {
                    vec![MODEL.into()]
                } else {
                    vec![]
                },
            );
        }
        // Trainer can prefer the single file over a valid index.
        if self.files.contains_key(MODEL) {
            return Ok(vec![]);
        }
        let index = self.read(INDEX, "weights", false).await?;
        let Some(map) = index["weight_map"].as_object().filter(|m| !m.is_empty()) else {
            return Ok(vec![]);
        };
        let mut shards = HashMap::new();
        for (name, path) in map {
            let Some(path) = path.as_str() else {
                return Ok(vec![]);
            };
            *shards.entry(path).or_insert(0usize) += 1;
            if name.is_empty() || path == ADAPTER {
                return Ok(vec![]);
            }
        }
        if let Some(expected) = mlx {
            // P40 numbers shards from one and writes the total in every name.
            // A truncated index can otherwise omit an entire missing shard.
            let n = shards.len();
            if expected.weights.len() != map.len()
                || mlx_weights().count() != n
                || !(1..=n).all(|i| {
                    let name = format!("model-{i:05}-of-{n:05}.safetensors");
                    shards.contains_key(name.as_str())
                })
            {
                return Ok(vec![]);
            }
        }
        let mut verified = vec![INDEX.into()];
        let mut has_base = false;
        for (path, count) in shards {
            let weights = self.read(path, "weights", true).await?;
            let Some(header) = weights.as_object() else {
                return Ok(vec![]);
            };
            if header.len() != count
                || mlx.is_some_and(|m| !m.matches(header))
                || header
                    .keys()
                    .any(|name| map.get(name).and_then(Value::as_str) != Some(path))
            {
                return Ok(vec![]);
            }
            has_base |= has_base_weights(header);
            verified.push(path.to_owned());
        }
        Ok(if has_base { verified } else { vec![] })
    }
}

// Read the same bounded JSON and safetensors headers from model registry
// blobs and published checkpoint files.
async fn read_doc(
    store: &Store,
    key: &str,
    size: u64,
    name: &str,
    tensor: bool,
) -> Result<Value, JobsError> {
    let range = if tensor {
        if size <= 8 || !name.ends_with(".safetensors") {
            return Ok(Value::Null);
        }
        let bytes = store.get_range(key, 0..8).await.map_err(storage)?;
        let Ok(prefix) = bytes.as_ref().try_into() else {
            return Ok(Value::Null);
        };
        let len = u64::from_le_bytes(prefix);
        if len == 0 || len > MAX_JSON || 8 + len >= size {
            return Ok(Value::Null);
        }
        8..8 + len
    } else if size <= MAX_JSON {
        0..size
    } else {
        return Ok(Value::Null);
    };
    let data_len = size - range.end;
    let bytes = store.get_range(key, range).await.map_err(storage)?;
    let mut doc: Value = serde_json::from_slice(&bytes).unwrap_or_default();
    if tensor {
        let Some(header) = doc.as_object_mut() else {
            return Ok(Value::Null);
        };
        if header.remove("__metadata__").is_some_and(|m| {
            // mx.save_safetensors writes null when called without metadata.
            if name == "optimizer.safetensors" && m.is_null() {
                return false;
            }
            !m.as_object()
                .is_some_and(|fields| fields.values().all(Value::is_string))
        }) {
            return Ok(Value::Null);
        }
        if !valid_tensors(header, data_len) {
            return Ok(Value::Null);
        }
    }
    Ok(doc)
}

pub(super) struct MlxInput<'a> {
    pub resolved: &'a Value,
    pub store: Store,
    pub model: Vec<(String, String, i64)>,
}

impl MlxInput<'_> {
    async fn expected(&self, state: &Value) -> Result<Option<mlx::Expected>, JobsError> {
        let mut config = Value::Null;
        let mut shapes = HashMap::new();
        for (path, key, size) in &self.model {
            let tensor = path != "config.json";
            let doc = read_doc(&self.store, key, *size as u64, path, tensor).await?;
            if !tensor {
                config = doc;
                continue;
            }
            let Some(header) = doc.as_object() else {
                return Ok(None);
            };
            for (name, t) in header {
                if shapes.insert(name.clone(), t["shape"].clone()).is_some() {
                    return Ok(None);
                }
            }
        }
        Ok(mlx::Expected::new(state, &config, shapes))
    }
}

// PEFT tensors can be renamed or sharded like a full save. Check the tensor
// names, including the optional adapter name in e.g. lora_A.default.weight.
// At least one nonempty tensor across the entire save must be a base weight.
fn has_base_weights(tensors: &serde_json::Map<String, Value>) -> bool {
    tensors.iter().any(|(name, t)| {
        t["data_offsets"][0] != t["data_offsets"][1]
            && !name
                .split('.')
                .any(|part| part.starts_with("lora_") || part == "modules_to_save")
    })
}

// Safetensors stores a contiguous payload. Shapes and byte offsets must account
// for the entire file, including the last tensor (a truncated shard is unusable).
fn valid_tensors(header: &serde_json::Map<String, Value>, size: u64) -> bool {
    let mut ranges = Vec::new();
    for (name, t) in header {
        let width: u64 = match t["dtype"].as_str() {
            Some("F64" | "I64" | "U64") => 8,
            Some("F32" | "I32" | "U32") => 4,
            Some("F16" | "BF16" | "I16" | "U16") => 2,
            Some("BOOL" | "I8" | "U8" | "F8_E4M3" | "F8_E5M2") => 1,
            _ => return false,
        };
        let Some(shape) = t["shape"].as_array() else {
            return false;
        };
        let Some([start, end]) = t["data_offsets"].as_array().map(Vec::as_slice) else {
            return false;
        };
        let (Some(start), Some(end)) = (start.as_u64(), end.as_u64()) else {
            return false;
        };
        let len = shape
            .iter()
            .try_fold(width, |n, dim| n.checked_mul(dim.as_u64()?));
        if name.is_empty() || len.is_none() || end.checked_sub(start) != len {
            return false;
        }
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    let mut next = 0;
    for (start, end) in ranges {
        if start != next {
            return false;
        }
        next = end;
    }
    next == size
}

fn lora(config: &Value, weights: &Value) -> bool {
    let Some(rank) = config["r"].as_u64().filter(|r| *r > 0) else {
        return false;
    };
    let Some(header) = weights.as_object() else {
        return false;
    };
    if config["peft_type"] != "LORA" || !config["lora_alpha"].is_number() {
        return false;
    }
    let mut pairs = 0;
    for (name, t) in header {
        for (a, b) in [
            (".lora_A.weight", ".lora_B.weight"),
            (".lora_embedding_A", ".lora_embedding_B"),
        ] {
            if let Some(module) = name.strip_suffix(a) {
                let other = &weights[format!("{module}{b}")];
                if t["shape"][0] != rank
                    || other["shape"][1] != rank
                    || ![t, other].iter().all(|v| {
                        matches!(v["dtype"].as_str(), Some("F32" | "F16" | "BF16" | "F64"))
                            && v["shape"]
                                .as_array()
                                .is_some_and(|s| s.len() == 2 && s.iter().all(|d| d != 0))
                    })
                {
                    return false;
                }
                pairs += 1;
            } else if let Some(module) = name.strip_suffix(b) {
                if !header.contains_key(&format!("{module}{a}")) {
                    return false;
                }
            }
        }
    }
    pairs > 0
}

pub(super) async fn verified_files(
    store: &Store,
    row: &CheckpointRow,
    files: &[FileRow],
    mlx: Option<MlxInput<'_>>,
) -> Result<Vec<String>, JobsError> {
    let files = files.iter().map(|f| (file_path(row.id, f), f)).collect();
    let files = Files { store, row, files };
    let state = files
        .read("trainer_state.json", "trainer_state", false)
        .await?;
    if row.layout == "mlx-sft-v1" {
        let Some(input) = mlx
            .filter(|input| mlx::valid_state(&state, row.global_step, &row.kind, input.resolved))
        else {
            return Ok(vec![]);
        };
        let Some(expected) = input.expected(&state).await? else {
            return Ok(vec![]);
        };
        let optimizer = files
            .read("optimizer.safetensors", "optimizer", true)
            .await?;
        if !expected.valid_optimizer(&optimizer) {
            return Ok(vec![]);
        }
        files.weights(Some(&expected)).await
    } else if state["global_step"].as_i64() == Some(row.global_step) {
        files.weights(None).await
    } else {
        Ok(vec![])
    }
}
