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

    async fn weights(
        &self,
        mlx: Option<&mlx::Expected>,
        mut inventory: Option<&mut ModelInventory>,
    ) -> Result<Vec<String>, JobsError> {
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
                || inventory
                    .as_deref_mut()
                    .is_some_and(|model| !model.add(header))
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
pub(crate) async fn read_doc(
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

/// Names and shapes from authenticated safetensors headers. Trainer can
/// change the dtype and shard layout, but cannot omit a parameter.
#[derive(Default)]
pub(crate) struct ModelInventory {
    pub(crate) config: Value,
    pub(crate) shapes: HashMap<String, Value>,
}

impl ModelInventory {
    fn add(&mut self, header: &serde_json::Map<String, Value>) -> bool {
        header.iter().all(|(name, t)| {
            self.shapes
                .insert(name.clone(), t["shape"].clone())
                .is_none()
        })
    }

    pub(crate) async fn read(
        store: &Store,
        files: &[(String, String, i64)],
    ) -> Result<Option<Self>, JobsError> {
        // Never derive an object key from an index. Resolve each name against
        // the authenticated file list, then check the map against every header.
        let index = files.iter().find(|(path, _, _)| path == INDEX);
        let mut selected = HashMap::new();
        if let Some((_, key, size)) = index {
            let doc = read_doc(store, key, *size as u64, INDEX, false).await?;
            let Some(map) = doc["weight_map"].as_object().filter(|m| !m.is_empty()) else {
                return Ok(None);
            };
            for (name, part) in map {
                let Some(part) = part.as_str().filter(|s| s.ends_with(".safetensors")) else {
                    return Ok(None);
                };
                selected
                    .entry(part.to_owned())
                    .or_insert_with(std::collections::HashSet::new)
                    .insert(name.clone());
            }
        } else {
            selected.insert(MODEL.into(), std::collections::HashSet::new());
        }
        if index.is_some() && files.iter().any(|(path, _, _)| path == MODEL) {
            return Ok(None);
        }
        let mut model = Self::default();
        for (path, key, size) in files {
            if path == "config.json" {
                model.config = read_doc(store, key, *size as u64, path, false).await?;
            } else if let Some(names) = selected.remove(path) {
                let doc = read_doc(store, key, *size as u64, path, true).await?;
                let Some(header) = doc.as_object() else {
                    return Ok(None);
                };
                if (index.is_some()
                    && (header.len() != names.len() || !header.keys().all(|k| names.contains(k))))
                    || !model.add(header)
                {
                    return Ok(None);
                }
            }
        }
        Ok(selected.is_empty().then_some(model))
    }

    async fn read_mlx(
        store: &Store,
        files: &[(String, String, i64)],
    ) -> Result<Option<Self>, JobsError> {
        let mut model = Self::default();
        for (path, key, size) in files {
            let tensor = path != "config.json";
            let doc = read_doc(store, key, *size as u64, path, tensor).await?;
            if !tensor {
                model.config = doc;
            } else if !doc.as_object().is_some_and(|h| model.add(h)) {
                return Ok(None);
            }
        }
        Ok(Some(model))
    }

    fn normalize(&mut self) -> bool {
        // Compare the loading contract, independent of Trainer serialization
        // and runtime choices such as the dtype used to write the weights.
        let Some(config) = self.config.as_object_mut() else {
            return false;
        };
        let mut rope = None;
        for key in ["rope_parameters", "rope_scaling"] {
            if let Some(value) = config.remove(key).filter(|v| !v.is_null()) {
                let Some(params) = value.as_object() else {
                    return false;
                };
                for kind in ["rope_type", "type"].iter().filter_map(|k| params.get(*k)) {
                    if !kind.is_string() || rope.as_ref().is_some_and(|old| old != kind) {
                        return false;
                    }
                    rope = Some(kind.clone());
                }
            }
        }
        config.retain(|key, _| {
            matches!(
                key.as_str(),
                "model_type"
                    | "architectures"
                    | "hidden_size"
                    | "intermediate_size"
                    | "num_hidden_layers"
                    | "num_attention_heads"
                    | "num_key_value_heads"
                    | "head_dim"
                    | "vocab_size"
                    | "attention_bias"
                    | "mlp_bias"
                    | "hidden_act"
                    | "tie_word_embeddings"
                    | "n_embd"
                    | "n_layer"
                    | "n_head"
                    | "n_inner"
                    | "n_positions"
                    | "activation_function"
                    | "d_model"
                    | "d_ff"
                    | "d_kv"
                    | "num_heads"
                    | "num_layers"
                    | "num_decoder_layers"
                    | "num_experts"
                    | "num_local_experts"
                    | "moe_intermediate_size"
            )
        });
        config.insert(
            "rope_type".into(),
            rope.unwrap_or_else(|| Value::from("default")),
        );
        if config.get("model_type").and_then(Value::as_str) == Some("llama") {
            // LlamaConfig materializes omitted defaults, including derived dimensions.
            config.entry("hidden_size").or_insert(Value::from(4096));
            config.entry("vocab_size").or_insert(Value::from(32000));
            config
                .entry("architectures")
                .or_insert_with(|| serde_json::json!(["LlamaForCausalLM"]));
            config
                .entry("intermediate_size")
                .or_insert(Value::from(11008));
            config.entry("num_hidden_layers").or_insert(Value::from(32));
            config
                .entry("num_attention_heads")
                .or_insert(Value::from(32));
            config.entry("hidden_act").or_insert(Value::from("silu"));
            for key in ["attention_bias", "mlp_bias", "tie_word_embeddings"] {
                config.entry(key).or_insert(Value::Bool(false));
            }
            let Some(heads) = config["num_attention_heads"].as_u64().filter(|h| *h > 0) else {
                return false;
            };
            let Some(hidden) = config.get("hidden_size").and_then(Value::as_u64) else {
                return false;
            };
            for (key, default) in [("head_dim", hidden / heads), ("num_key_value_heads", heads)] {
                if config.get(key).is_none_or(Value::is_null) {
                    config.insert(key.into(), Value::from(default));
                }
            }
        }
        // HF may save a tied output projection only once, under the input embedding.
        if self.config["tie_word_embeddings"] == true {
            if let Some(head) = self.shapes.remove("lm_head.weight") {
                return [
                    "model.embed_tokens.weight",
                    "transformer.wte.weight",
                    "model.decoder.embed_tokens.weight",
                    "transformer.word_embeddings.weight",
                    "gpt_neox.embed_in.weight",
                ]
                .iter()
                .any(|name| self.shapes.get(*name) == Some(&head));
            }
        }
        true
    }

    pub(crate) fn matches(mut self, mut candidate: Self) -> bool {
        self.normalize()
            && candidate.normalize()
            && self.config["model_type"]
                .as_str()
                .is_some_and(|name| !name.is_empty())
            && self.config["vocab_size"].as_u64().is_some_and(|v| v > 0)
            && ["hidden_size", "n_embd", "d_model"]
                .iter()
                .any(|k| self.config[*k].as_u64().is_some_and(|n| n > 0))
            && self.config == candidate.config
            && !self.shapes.is_empty()
            && self.shapes == candidate.shapes
    }
}

impl MlxInput<'_> {
    async fn expected(&self, state: &Value) -> Result<Option<mlx::Expected>, JobsError> {
        let Some(model) = ModelInventory::read_mlx(&self.store, &self.model).await? else {
            return Ok(None);
        };
        Ok(mlx::Expected::new(state, &model.config, model.shapes))
    }
}

// PEFT tensors can be renamed or sharded like a full save. Check the tensor
// names, including the optional adapter name in e.g. lora_A.default.weight.
// At least one nonempty tensor across the entire save must be a base weight.
pub(crate) fn has_base_weights(tensors: &serde_json::Map<String, Value>) -> bool {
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

#[derive(sqlx::FromRow)]
pub(super) struct Group {
    pub world: i32,
    pub strategy: String,
    pub precision: Option<String>,
}

// Only server cleanup of an already committed save can drop Trainer state.
fn stripped(row: &CheckpointRow) -> bool {
    row.state == "COMMITTED" && row.kind == "weights_only"
}

impl Group {
    // P23 already authenticated every published object's size and digest.
    // Bind that proof to the complete resume contract, including all peer RNGs.
    fn proof(&self, files: &Files<'_>, doc: &Value, weights: &[String]) -> Vec<String> {
        let Some(index) = doc["files"].as_object() else {
            return vec![];
        };
        let Some(scaler) = doc["scaler"].as_bool() else {
            return vec![];
        };
        if doc["format"] != "mrl-sharded-sft/v1"
            || doc["world_size"] != self.world
            || doc["strategy"] != self.strategy
            || doc["step"] != files.row.global_step
            || !(2..=16).contains(&self.world)
            || !matches!(self.strategy.as_str(), "ddp" | "fsdp")
            || (files.row.kind != "full_resume" && !stripped(files.row))
            || files.row.global_step < 1
            || weights.len() != self.world as usize + 1
            || !weights.iter().any(|w| w == INDEX)
            || scaler != files.files.contains_key("scaler.pt")
            || match self.precision.as_deref() {
                Some("fp16") => !scaler,
                Some("bf16" | "fp32") => scaler,
                // Rechecking an older save can prove its weights only.
                None => files.row.state != "COMMITTED",
                _ => true,
            }
        {
            return vec![];
        }
        let mut required = vec![
            (INDEX.to_owned(), "weights"),
            ("config.json".to_owned(), "config"),
            ("trainer_state.json".to_owned(), "trainer_state"),
            ("optimizer.pt".to_owned(), "optimizer"),
            ("scheduler.pt".to_owned(), "scheduler"),
            ("rng_state.pth".to_owned(), "rng"),
        ];
        if self.strategy == "fsdp" {
            required.push(("pytorch_model_fsdp.bin".into(), "weights"));
        }
        if scaler {
            required.push(("scaler.pt".into(), "weights"));
        }
        for rank in 0..self.world {
            if rank > 0 {
                required.push((format!("rng_state_{rank}.pth"), "rng"));
            }
            let part = crate::modules::gang::shard_name(rank, self.world);
            if !weights.contains(&part) {
                return vec![];
            }
            required.push((part, "weights"));
        }
        // Cleanup rewrites the checkpoint manifest, but shards.json still
        // describes the original save. Only the removed state may be absent.
        let removed = |name: &str| {
            stripped(files.row)
                && required
                    .iter()
                    .any(|(n, role)| n == name && super::service::STATE_ROLES.contains(role))
        };
        for (name, role) in &required {
            if !index.contains_key(name)
                || (!removed(name)
                    && files
                        .files
                        .get(name.as_str())
                        .is_none_or(|f| f.role != *role))
            {
                return vec![];
            }
        }
        for (name, info) in index {
            if !required.iter().any(|(n, _)| n == name)
                && !crate::modules::gang::model_metadata(name)
            {
                return vec![];
            }
            if !info.as_object().is_some_and(|entry| entry.len() == 2) {
                return vec![];
            }
            if removed(name) {
                if !info["size"].as_i64().is_some_and(|n| n > 0)
                    || info["sha256"]
                        .as_str()
                        .and_then(super::service::sha_bytes)
                        .is_none()
                {
                    return vec![];
                }
                continue;
            }
            let Some(f) = files.files.get(name.as_str()) else {
                return vec![];
            };
            if f.size_bytes <= 0
                || info["size"] != f.size_bytes
                || info["sha256"] != super::service::hex(&f.sha256)
            {
                return vec![];
            }
        }
        let mut proof = vec!["shards.json".to_string()];
        proof.extend(index.keys().filter(|n| !removed(n)).cloned());
        proof
    }
}

pub(super) async fn verified_files(
    store: &Store,
    row: &CheckpointRow,
    files: &[FileRow],
    mlx: Option<MlxInput<'_>>,
    group: Option<(Group, ModelInventory)>,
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
        files.weights(Some(&expected), None).await
    } else if state["global_step"].as_i64() == Some(row.global_step)
        || (group.is_some() && stripped(row))
    {
        let mut observed = ModelInventory::default();
        let weights = files
            .weights(None, group.as_ref().map(|_| &mut observed))
            .await?;
        if let Some((group, source)) = group {
            if files
                .files
                .get("shards.json")
                .is_none_or(|f| f.size_bytes > 1 << 20)
            {
                return Ok(vec![]);
            }
            let doc = files.read("shards.json", "other", false).await?;
            observed.config = files.read("config.json", "config", false).await?;
            if !source.matches(observed) {
                return Ok(vec![]);
            }
            return Ok(group.proof(&files, &doc, &weights));
        }
        Ok(weights)
    } else {
        Ok(vec![])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use time::OffsetDateTime;
    use uuid::Uuid;

    fn test_row() -> CheckpointRow {
        let id = Uuid::now_v7();
        CheckpointRow {
            id,
            org_id: id,
            job_id: id,
            run_id: id,
            storage_org: "local".into(),
            attempt_id: id,
            attempt_epoch: 1,
            global_step: 2,
            policy_version: None,
            kind: "full_resume".into(),
            layout: "hf-trainer-v1".into(),
            is_final: false,
            state: "COMMITTED".into(),
            state_version: 1,
            verification_level: None,
            manifest_key: None,
            manifest_sha256: None,
            total_bytes: None,
            file_count: None,
            metrics_at_save: None,
            corrupt_reason: None,
            commit_requested_at: None,
            upload_command_id: None,
            tickets_expire_at: None,
            node_id: Some(id),
            created_at: OffsetDateTime::now_utc(),
            committed_at: None,
            verified_at: None,
        }
    }

    #[tokio::test]
    async fn a_consistent_index_cannot_drop_a_projection_or_change_its_shape() {
        use serde_json::json;
        let root = tempfile::tempdir().unwrap();
        let store = mrl_storage::Backend::connect(&mrl_storage::BackendConfig::Local {
            root: root.path().into(),
        })
        .unwrap()
        .org("local")
        .unwrap();
        let row = test_row();
        let config = json!({"model_type":"llama","hidden_size":1,"vocab_size":1,"tie_word_embeddings":true,
                "attention_bias":false, "mlp_bias":false, "hidden_act":"silu","dtype":"bfloat16",
                "rope_parameters":{"rope_type":"default","rope_theta":10000.0}});
        let projection = "model.layers.0.self_attn.q_proj.weight";
        let embedding = "model.embed_tokens.weight";
        let norm = "model.norm.weight";
        // Registered source shards need not have the same naming scheme as Trainer saves.
        let mut registered = vec![];
        let mut original_map = json!({});
        for (name, names) in [
            (
                "model-a.safetensors",
                vec![embedding, norm, "lm_head.weight"],
            ),
            ("part-b.safetensors", vec![projection]),
        ] {
            let mut header = json!({});
            let mut data = vec![];
            for tensor in names {
                original_map[tensor] = json!(name);
                let at = data.len();
                data.extend([0u8; 4]);
                let dims = if tensor == norm {
                    json!([1])
                } else {
                    json!([1, 1])
                };
                header[tensor] = json!({"dtype":"F32","shape":dims,"data_offsets":[at,at+4]});
            }
            let h = header.to_string();
            registered.push((
                name,
                [&(h.len() as u64).to_le_bytes()[..], h.as_bytes(), &data].concat(),
            ));
        }
        registered.push((
            INDEX,
            json!({"weight_map":original_map}).to_string().into_bytes(),
        ));
        registered.push(("config.json", config.to_string().into_bytes()));
        let mut inputs = vec![];
        for (name, data) in registered {
            let key = store.keys().blob(&mrl_storage::sha256_hex(&data)).unwrap();
            inputs.push((name.to_owned(), key.clone(), data.len() as i64));
            store.put(&key, data.into()).await.unwrap();
        }
        let mut legacy = config.clone();
        legacy["transformers_version"] = json!("5.5.0");
        legacy["pretraining_tp"] = json!(1);
        legacy["use_cache"] = json!(false);
        legacy["dtype"] = json!("float32");
        legacy["torch_dtype"] = json!("float32");
        for key in [
            "mlp_bias",
            "attention_bias",
            "hidden_act",
            "rope_parameters",
        ] {
            legacy.as_object_mut().unwrap().remove(key);
        }
        for (shape, change, valid) in [
            (json!(null), json!({}), false),
            (json!([1]), json!({}), false),
            (json!([1, 1]), json!({}), true),
            (json!([1, 1]), json!({"attention_bias":true}), false),
            (json!([1, 1]), json!({"hidden_act":"unsupported"}), false),
        ] {
            let mut saved = legacy.clone();
            saved
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            let mut uploads = vec![
                ("config.json", "config", saved.to_string().into_bytes()),
                (
                    "trainer_state.json",
                    "trainer_state",
                    br#"{"global_step":2}"#.to_vec(),
                ),
                ("optimizer.pt", "optimizer", vec![1]),
                ("scheduler.pt", "scheduler", vec![1]),
                ("rng_state.pth", "rng", vec![1]),
                ("rng_state_1.pth", "rng", vec![1]),
            ];
            let mut map = json!({});
            for (path, name, dims) in [
                ("model-00001-of-00002.safetensors", embedding, json!([1, 1])),
                ("model-00002-of-00002.safetensors", norm, json!([1])),
            ] {
                map[name] = json!(path);
                let mut header = json!({name:{"dtype":"F32","shape":dims,"data_offsets":[0,4]}});
                let mut data = vec![0; 4];
                if name == norm && !shape.is_null() {
                    map[projection] = json!(path);
                    header[projection] = json!({"dtype":"F32","shape":shape,"data_offsets":[4,8]});
                    data.resize(8, 0);
                }
                let h = header.to_string();
                uploads.push((
                    path,
                    "weights",
                    [&(h.len() as u64).to_le_bytes()[..], h.as_bytes(), &data].concat(),
                ));
            }
            uploads.push((
                INDEX,
                "weights",
                json!({"weight_map":map}).to_string().into_bytes(),
            ));
            let mut doc = json!({"format":"mrl-sharded-sft/v1","step":2,"strategy":"ddp","world_size":2,"scaler":false,"files":{}});
            for (name, _, data) in &uploads {
                doc["files"][*name] =
                    json!({"sha256":mrl_storage::sha256_hex(data),"size":data.len()});
            }
            uploads.push(("shards.json", "other", doc.to_string().into_bytes()));
            let mut files = vec![];
            for (name, role, data) in uploads {
                let sha = mrl_storage::sha256_hex(&data);
                let key = store.keys().blob(&sha).unwrap();
                let size = data.len() as i64;
                store.put(&key, data.into()).await.unwrap();
                files.push(FileRow {
                    path: name.into(),
                    role: role.into(),
                    object_key: key,
                    staging_key: None,
                    sha256: super::super::service::sha_bytes(&sha).unwrap(),
                    size_bytes: size,
                    storage_checksum: None,
                });
            }
            let mut current = row.clone();
            for stripped in [false, true] {
                if stripped {
                    current.kind = "weights_only".into();
                    files
                        .retain(|f| !super::super::service::STATE_ROLES.contains(&f.role.as_str()));
                }
                let group = Group {
                    world: 2,
                    strategy: "ddp".into(),
                    precision: Some("fp32".into()),
                };
                let source = ModelInventory::read(&store, &inputs)
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    !verified_files(&store, &current, &files, None, Some((group, source)))
                        .await
                        .unwrap()
                        .is_empty(),
                    valid,
                    "{shape} stripped={stripped}"
                );
            }
        }
    }

    #[test]
    fn architectural_config_is_preserved_even_when_the_shapes_match() {
        use serde_json::json;
        let inventory = |config| ModelInventory {
            config,
            shapes: HashMap::from([("model.weight".into(), json!([1]))]),
        };
        let config = json!({"model_type":"llama","hidden_size":16,"vocab_size":1,
            "num_attention_heads":4, "attention_bias":false, "hidden_act":"silu","use_cache":true,
            "torch_dtype":"bfloat16","rope_scaling":null});
        let mut legacy = config.clone();
        legacy["transformers_version"] = json!("5.5.0");
        legacy["use_cache"] = json!(false);
        legacy["pretraining_tp"] = json!(2);
        legacy["new_setting"] = json!(42);
        legacy["torch_dtype"] = json!("float32");
        legacy["dtype"] = json!("float32");
        legacy["rope_parameters"] = json!({"rope_type":"default","rope_theta":10000});
        legacy["num_key_value_heads"] = json!(4);
        legacy["head_dim"] = json!(4);
        assert!(inventory(config.clone()).matches(inventory(legacy)));
        let defaults = json!({"model_type":"llama","vocab_size":32000,"hidden_size":4096,
            "num_hidden_layers":32,"intermediate_size":11008,"num_attention_heads":32,
            "num_key_value_heads":32,"head_dim":128,"tie_word_embeddings":false});
        assert!(inventory(defaults).matches(inventory(json!({"model_type":"llama"}))));
        for (key, change) in [
            ("attention_bias", json!(true)),
            ("hidden_act", json!("unsupported")),
            ("mlp_bias", json!(true)),
            ("num_key_value_heads", json!(2)),
            ("head_dim", json!(8)),
            ("tie_word_embeddings", json!(true)),
            ("architectures", json!(["BertModel"])),
            ("rope_scaling", json!({"type":"linear"})),
            ("rope_parameters", json!({"rope_type":"llama3"})),
        ] {
            let mut candidate = config.clone();
            candidate[key] = change;
            assert!(
                !inventory(config.clone()).matches(inventory(candidate)),
                "{key}"
            );
        }
    }

    #[tokio::test]
    async fn ordinary_trainer_weights_are_not_a_distributed_resume_proof() {
        let root = tempfile::tempdir().unwrap();
        let store = mrl_storage::Backend::connect(&mrl_storage::BackendConfig::Local {
            root: root.path().into(),
        })
        .unwrap()
        .org("local")
        .unwrap();
        let row = test_row();
        let mut files = vec![];
        let header = br#"{"model.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let weights = [&(header.len() as u64).to_le_bytes()[..], header, &[0; 4]].concat();
        for (name, role, data) in [
            ("model.safetensors", "weights", weights),
            (
                "trainer_state.json",
                "trainer_state",
                br#"{"global_step":2}"#.to_vec(),
            ),
        ] {
            let sha = mrl_storage::sha256_hex(&data);
            let key = store.keys().blob(&sha).unwrap();
            let size = data.len() as i64;
            store.put(&key, data.into()).await.unwrap();
            files.push(FileRow {
                path: name.into(),
                role: role.into(),
                object_key: key,
                staging_key: None,
                sha256: super::super::service::sha_bytes(&sha).unwrap(),
                size_bytes: size,
                storage_checksum: None,
            });
        }
        assert!(!verified_files(&store, &row, &files, None, None)
            .await
            .unwrap()
            .is_empty());
        let group = Group {
            world: 2,
            strategy: "ddp".into(),
            precision: Some("auto".into()),
        };
        assert!(verified_files(
            &store,
            &row,
            &files,
            None,
            Some((group, ModelInventory::default()))
        )
        .await
        .unwrap()
        .is_empty());

        let group = Group {
            world: 2,
            strategy: "fsdp".into(),
            precision: Some("fp16".into()),
        };
        let mut doc = serde_json::json!({
            "format":"mrl-sharded-sft/v1","world_size":2,"step":2,
            "strategy":"fsdp","scaler":true,"files":{}
        });
        let weights = [
            INDEX,
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ]
        .map(String::from);
        for (name, role) in [
            (INDEX, "weights"),
            (&weights[1], "weights"),
            (&weights[2], "weights"),
            ("config.json", "config"),
            ("trainer_state.json", "trainer_state"),
            ("optimizer.pt", "optimizer"),
            ("scheduler.pt", "scheduler"),
            ("rng_state.pth", "rng"),
            ("rng_state_1.pth", "rng"),
            ("scaler.pt", "weights"),
            ("pytorch_model_fsdp.bin", "weights"),
        ] {
            files.push(FileRow {
                path: name.into(),
                role: role.into(),
                object_key: name.into(),
                staging_key: None,
                sha256: vec![0; 32],
                size_bytes: 1,
                storage_checksum: None,
            });
            doc["files"][name] = serde_json::json!({"size":1,"sha256":"00".repeat(32)});
        }
        let indexed = Files {
            store: &store,
            row: &row,
            files: files.iter().map(|f| (f.path.as_str(), f)).collect(),
        };
        assert_eq!(group.proof(&indexed, &doc, &weights).len(), 12);
        for strategy in ["ddp", "fsdp"] {
            let mut saved = doc.clone();
            saved["strategy"] = Value::from(strategy);
            let mut entries = indexed.files.clone();
            if strategy == "ddp" {
                entries.remove("pytorch_model_fsdp.bin");
                saved["files"]
                    .as_object_mut()
                    .unwrap()
                    .remove("pytorch_model_fsdp.bin");
            }
            let input = Files {
                store: &store,
                row: &row,
                files: entries,
            };
            let mut unscaled = saved.clone();
            unscaled["scaler"] = Value::from(false);
            unscaled["files"]
                .as_object_mut()
                .unwrap()
                .remove("scaler.pt");
            let mut plain = Files {
                store: &store,
                row: &row,
                files: input.files.clone(),
            };
            plain.files.remove("scaler.pt");
            for precision in ["fp32", "bf16", "fp16", "auto"] {
                let expected = Group {
                    world: 2,
                    strategy: strategy.into(),
                    precision: Some(precision.into()),
                };
                assert_eq!(
                    !expected.proof(&input, &saved, &weights).is_empty(),
                    precision == "fp16",
                    "{strategy} {precision}"
                );
                assert_eq!(
                    !expected.proof(&plain, &unscaled, &weights).is_empty(),
                    matches!(precision, "fp32" | "bf16"),
                    "{strategy} {precision} without scaler"
                );
            }
        }
        for key in doc["files"].as_object().unwrap().keys() {
            let mut damaged = doc.clone();
            damaged["files"][key]["extra"] = Value::from(1);
            assert!(
                group.proof(&indexed, &damaged, &weights).is_empty(),
                "{key}"
            );
            damaged = doc.clone();
            damaged["files"][key]["sha256"] = Value::from("ab".repeat(32));
            assert!(
                group.proof(&indexed, &damaged, &weights).is_empty(),
                "{key}"
            );
            damaged["files"].as_object_mut().unwrap().remove(key);
            assert!(
                group.proof(&indexed, &damaged, &weights).is_empty(),
                "{key}"
            );
        }
        for (key, bad) in [
            ("world_size", Value::from(3)),
            ("strategy", Value::from("ddp")),
            ("step", Value::from(1)),
            ("scaler", Value::from(false)),
        ] {
            let mut changed = doc.clone();
            changed[key] = bad;
            assert!(
                group.proof(&indexed, &changed, &weights).is_empty(),
                "{key}"
            );
        }
    }
}
