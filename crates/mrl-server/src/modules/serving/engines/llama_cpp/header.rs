//! Verify the pinned converter's GGUF v3 layout against the registered Llama source.
//! The quantizer may put general.file_type after the tokenizer arrays.
fn take<'a>(input: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (value, rest) = input.split_at_checked(len)?;
    *input = rest;
    Some(value)
}

fn count(input: &mut &[u8]) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(take(input, 8)?.try_into().ok()?)).ok()
}

fn number(input: &mut &[u8]) -> Option<u32> {
    Some(u32::from_le_bytes(take(input, 4)?.try_into().ok()?))
}

fn string<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]> {
    let len = count(input)?;
    take(input, len)
}

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

// b9000 llama-vocab.cpp accepts these BPE names and treats an empty name as default.
#[rustfmt::skip]
const BPE_PRE_TOKENIZERS: &[&str] = &[
    "", "a.x-4.0", "afmoe", "bailingmoe", "bailingmoe2", "bloom", "chameleon", "chatglm-bpe",
    "codeshell", "command-r", "dbrx", "deepseek-coder", "deepseek-llm", "deepseek-r1-qwen",
    "deepseek-v3", "default", "exaone", "exaone-moe", "exaone4", "f2llmv2", "falcon", "falcon-h1",
    "falcon3", "gemma4", "gigachat", "glm4", "gpt-2", "gpt-4o", "gpt3-finnish", "granite-docling",
    "grok-2", "hunyuan", "hunyuan-dense", "jais", "jais-2", "jina-de", "jina-es", "jina-v1-en",
    "jina-v2-code", "jina-v2-de", "jina-v2-es", "jina-v5-nano", "joyai-llm", "kanana2", "kimi-k2",
    "kormo", "lfm2", "llada-moe", "llama-bpe", "llama-v3", "llama3", "llama4", "megrez", "mellum",
    "midm-2.0", "minerva-7b", "minimax-m2", "modern-bert", "mpt", "olmo", "phi-2", "pixtral",
    "poro-chat", "qwen2", "qwen35", "refact", "roberta-bpe", "seed-coder", "smaug-bpe", "smollm",
    "solar-open", "stablelm2", "starcoder", "superbpe", "tekken", "tiny_aya", "trillion",
    "viking", "youtu",
];

type Shapes = BTreeMap<String, Vec<usize>>;

fn dim(config: &Value, name: &str) -> Option<usize> {
    usize::try_from(config[name].as_u64()?)
        .ok()
        .filter(|v| *v > 0)
}

// Match the source headers as well as the config. HF lists rows first, GGML lists columns first.
fn inventory(config: &Value, source: &Value) -> Option<Shapes> {
    let h = dim(config, "hidden_size")?;
    let heads = dim(config, "num_attention_heads")?;
    let head = dim(config, "head_dim").unwrap_or(h / heads);
    let q = head.checked_mul(heads)?;
    let kv = head.checked_mul(dim(config, "num_key_value_heads").unwrap_or(heads))?;
    let ff = dim(config, "intermediate_size")?;
    let vocab = dim(config, "vocab_size")?;
    let layers = dim(config, "num_hidden_layers")?;
    let tensors = source.as_object()?;
    if config["model_type"] != "llama" || layers > tensors.len() / 9 || head == 0 {
        return None;
    }
    let mut shapes = Shapes::new();
    let mut add =
        |hf: &str, gg: &str, rows: usize, cols: Option<usize>, bias: bool| -> Option<()> {
            let mut shape = vec![rows];
            shape.extend(cols);
            if source[format!("{hf}.weight")]["shape"] != serde_json::json!(shape) {
                return None;
            }
            shape.reverse();
            shapes.insert(format!("{gg}.weight"), shape);
            if bias {
                if source[format!("{hf}.bias")]["shape"] != serde_json::json!([rows]) {
                    return None;
                }
                shapes.insert(format!("{gg}.bias"), vec![rows]);
            }
            Some(())
        };
    add("model.embed_tokens", "token_embd", vocab, Some(h), false)?;
    add("model.norm", "output_norm", h, None, false)?;
    if config["tie_word_embeddings"] != true || tensors.contains_key("lm_head.weight") {
        add("lm_head", "output", vocab, Some(h), false)?;
    }
    let attn = config["attention_bias"] == true;
    let mlp = config["mlp_bias"] == true;
    for i in 0..layers {
        for (hf, gg, rows, cols, bias) in [
            ("input_layernorm", "attn_norm", h, None, false),
            ("post_attention_layernorm", "ffn_norm", h, None, false),
            ("self_attn.q_proj", "attn_q", q, Some(h), attn),
            ("self_attn.k_proj", "attn_k", kv, Some(h), attn),
            ("self_attn.v_proj", "attn_v", kv, Some(h), attn),
            ("self_attn.o_proj", "attn_output", h, Some(q), attn),
            ("mlp.gate_proj", "ffn_gate", ff, Some(h), mlp),
            ("mlp.up_proj", "ffn_up", ff, Some(h), mlp),
            ("mlp.down_proj", "ffn_down", h, Some(ff), mlp),
        ] {
            add(
                &format!("model.layers.{i}.{hf}"),
                &format!("blk.{i}.{gg}"),
                rows,
                cols,
                bias,
            )?;
        }
    }
    if tensors.len() != shapes.len() + usize::from(tensors.contains_key("__metadata__")) {
        return None;
    }
    // b9000 generates this vector after reading the source weights.
    let rope = config
        .get("rope_parameters")
        .unwrap_or(&config["rope_scaling"]);
    let rope = rope.get("full_attention").unwrap_or(rope);
    if rope
        .get("rope_type")
        .or_else(|| rope.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("llama3"))
    {
        shapes.insert("rope_freqs.weight".into(), vec![head.div_ceil(2)]);
    }
    Some(shapes)
}

fn tensor_bytes(name: &str, shape: &[usize], kind: u32, format: &str, tied: bool) -> Option<usize> {
    let n = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
    // Q4 output uses Q6_K (210 bytes per 256 weights), falling back to Q8 on narrow rows.
    match (shape.len(), format, kind) {
        (1, _, 0) => n.checked_mul(4),
        (2, "f16", 1) => n.checked_mul(2),
        (2, "q8_0", 8) if shape[0].is_multiple_of(32) => (n / 32).checked_mul(34),
        (2, "q4_0", _) if shape[0].is_multiple_of(32) => {
            let output = name == "output.weight" || (tied && name == "token_embd.weight");
            match (output, kind) {
                (true, 14) if shape[0].is_multiple_of(256) => (n / 256).checked_mul(210),
                (true, 8) if !shape[0].is_multiple_of(256) => (n / 32).checked_mul(34),
                (false, 2) => (n / 32).checked_mul(18),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn facts(
    mut data: &[u8],
    size: u64,
    config: &Value,
    source: &Value,
) -> Option<(&'static str, Option<String>)> {
    let len = data.len();
    let mut shapes = inventory(config, source)?;
    if take(&mut data, 4)? != b"GGUF"
        || number(&mut data)? != 3
        || count(&mut data)? != shapes.len()
    {
        return None;
    }
    let heads = dim(config, "num_attention_heads")?;
    let mut fields = BTreeMap::from([
        ("llama.embedding_length", dim(config, "hidden_size")?),
        ("llama.block_count", dim(config, "num_hidden_layers")?),
        (
            "llama.context_length",
            dim(config, "max_position_embeddings")?,
        ),
        (
            "llama.feed_forward_length",
            dim(config, "intermediate_size")?,
        ),
        ("llama.attention.head_count", heads),
        (
            "llama.attention.head_count_kv",
            dim(config, "num_key_value_heads").unwrap_or(heads),
        ),
    ]);
    let mut seen = BTreeSet::new();
    let mut format = None;
    let mut template = None;
    let mut bpe = false;
    let mut pre = "";
    for _ in 0..count(&mut data)? {
        let key = std::str::from_utf8(string(&mut data)?).ok()?;
        if key.len() > 256 || !seen.insert(key) || seen.len() > 65536 {
            return None;
        }
        let kind = number(&mut data)?;
        if let Some(expected) = fields.remove(key) {
            if kind != 4 || number(&mut data)? as usize != expected {
                return None;
            }
        } else if key == "general.architecture" {
            if kind != 8 || string(&mut data)? != b"llama" {
                return None;
            }
        } else if key == "llama.attention.layer_norm_rms_epsilon" {
            let expected = config
                .get("rms_norm_eps")
                .or_else(|| config.get("norm_eps"))?
                .as_f64()? as f32;
            if kind != 6
                || !expected.is_finite()
                || expected <= 0.0
                || number(&mut data)? != expected.to_bits()
            {
                return None;
            }
        } else if key == "tokenizer.ggml.model" {
            if kind != 8 {
                return None;
            }
            bpe = match string(&mut data)? {
                b"llama" => false,
                b"gpt2" => true,
                _ => return None,
            };
        } else if key == "tokenizer.ggml.pre" {
            if kind != 8 {
                return None;
            }
            pre = std::str::from_utf8(string(&mut data)?).ok()?;
        } else if key == "general.alignment" {
            if kind != 4 || number(&mut data)? != 32 {
                return None;
            }
        } else if key == "general.file_type" {
            if kind != 4 {
                return None;
            }
            format = Some(match number(&mut data)? {
                1 => "f16",
                2 => "q4_0",
                7 => "q8_0",
                _ => return None,
            });
        } else if key == "tokenizer.chat_template" {
            if kind != 8 || template.is_some() {
                return None;
            }
            template = Some(mrl_storage::sha256_hex(string(&mut data)?));
        } else {
            let (element, n) = if kind == 9 {
                (number(&mut data)?, count(&mut data)?)
            } else {
                (kind, 1)
            };
            let expected = match key {
                "tokenizer.ggml.tokens" => Some(8),
                "tokenizer.ggml.scores" => Some(6),
                "tokenizer.ggml.token_type" => Some(5),
                "tokenizer.ggml.merges" if kind != 9 || element != 8 || n == 0 => return None,
                _ => None,
            };
            if let Some(ty) = expected {
                if kind != 9 || element != ty || n != dim(config, "vocab_size")? {
                    return None;
                }
            }
            if element == 8 {
                let mut tokens = BTreeSet::new();
                for _ in 0..n {
                    let value = string(&mut data)?;
                    if key == "tokenizer.ggml.tokens" && !tokens.insert(value) {
                        return None;
                    }
                }
            } else {
                let width = match element {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => return None,
                };
                take(&mut data, n.checked_mul(width)?)?;
            }
        }
    }
    if !fields.is_empty()
        || !seen.contains("general.architecture")
        || !seen.contains("llama.attention.layer_norm_rms_epsilon")
        || !seen.contains("tokenizer.ggml.model")
        || (bpe && (!seen.contains("tokenizer.ggml.merges") || !BPE_PRE_TOKENIZERS.contains(&pre)))
        || !seen.contains("tokenizer.ggml.tokens")
    {
        return None;
    }
    let format = format?;
    let tied = !shapes.contains_key("output.weight");
    let mut ranges = Vec::new();
    for _ in 0..shapes.len() {
        let name = std::str::from_utf8(string(&mut data)?).ok()?;
        let shape = shapes.remove(name)?;
        if number(&mut data)? as usize != shape.len() {
            return None;
        }
        for dim in &shape {
            if count(&mut data)? != *dim {
                return None;
            }
        }
        let bytes = tensor_bytes(name, &shape, number(&mut data)?, format, tied)?;
        let start = count(&mut data)?;
        if !start.is_multiple_of(32) {
            return None;
        }
        ranges.push((start, start.checked_add(bytes)?));
    }
    ranges.sort_unstable();
    let mut end = 0;
    for (start, stop) in ranges {
        if start < end {
            return None;
        }
        end = stop;
    }
    let base = (len - data.len()).checked_next_multiple_of(32)?;
    (base.checked_add(end)? <= usize::try_from(size).ok()?).then_some((format, template))
}

#[test]
fn pinned_q4_uses_q8_for_tied_output_only() {
    let config = serde_json::from_slice(include_bytes!("fixtures/config.json")).unwrap();
    let source = serde_json::from_slice(&include_bytes!("fixtures/source.header")[8..]).unwrap();
    let bytes = include_bytes!("fixtures/q4_0.header");
    assert_eq!(facts(bytes, 28480, &config, &source), Some(("q4_0", None)));
    assert!(facts(bytes, 28479, &config, &source).is_none());
}

#[test]
fn pinned_llama3_layouts() {
    // b9000 headers from a one-layer Llama with 256 hidden units and 64 per head.
    // Only the generated RoPE vector is absent from the source safetensors inventory.
    let mut config: Value = serde_json::from_slice(include_bytes!("fixtures/llama3.json")).unwrap();
    let source = serde_json::from_slice(include_bytes!("fixtures/tied.header")).unwrap();
    for (fmt, size, bytes) in [
        ("f16", 1323840, include_bytes!("fixtures/tied-f16.header")),
        ("q8_0", 709440, include_bytes!("fixtures/tied-q8_0.header")),
        ("q4_0", 407104, include_bytes!("fixtures/tied-q4_0.header")),
    ] {
        assert_eq!(
            facts(bytes, size, &config, &source),
            Some((fmt, None)),
            "{fmt}"
        );
        assert!(facts(bytes, size - 1, &config, &source).is_none());
    }
    let bytes = include_bytes!("fixtures/untied-q4_0.header");
    let source = serde_json::from_slice(include_bytes!("fixtures/untied.header")).unwrap();
    config["tie_word_embeddings"] = Value::Bool(false);
    config["rope_scaling"] = serde_json::json!({"type":"llama3"});
    config.as_object_mut().unwrap().remove("rope_parameters");
    assert_eq!(facts(bytes, 462464, &config, &source), Some(("q4_0", None)));
    config["rope_scaling"] = Value::Null;
    assert!(facts(bytes, 462464, &config, &source).is_none());
}

#[test]
fn loader_requires_tokenizer_and_normalization_metadata() {
    let config = serde_json::from_slice(include_bytes!("fixtures/config.json")).unwrap();
    let source = serde_json::from_slice(&include_bytes!("fixtures/source.header")[8..]).unwrap();
    for (bytes, size) in [
        (include_bytes!("fixtures/f16.header").as_slice(), 53248),
        (include_bytes!("fixtures/q8_0.header").as_slice(), 33088),
        (include_bytes!("fixtures/q4_0.header").as_slice(), 28480),
    ] {
        let mut data = bytes.to_vec();
        data.resize(9856, 0);
        assert!(facts(&data, size, &config, &source).is_some());
        for key in [
            "tokenizer.ggml.model",
            "llama.attention.layer_norm_rms_epsilon",
        ] {
            let start = data
                .windows(key.len())
                .position(|w| w == key.as_bytes())
                .unwrap();
            let value = start + key.len() + if key == "tokenizer.ggml.model" { 12 } else { 4 };
            for pos in [start, start + key.len(), value] {
                let mut damaged = data.clone();
                damaged[pos] ^= 1;
                assert!(
                    facts(&damaged, size, &config, &source).is_none(),
                    "{key} at {pos}"
                );
            }
        }
    }
}

#[test]
fn duplicate_token_rejected() {
    let config = serde_json::from_slice(include_bytes!("fixtures/llama3.json")).unwrap();
    let source = serde_json::from_slice(include_bytes!("fixtures/tied.header")).unwrap();
    let mut data = include_bytes!("fixtures/tied-q4_0.header").to_vec();
    assert_eq!(&data[864..870], b"<0x01>");
    data[868] = b'0'; // Duplicate the preceding <0x00>.
    assert!(facts(&data, 407104, &config, &source).is_none());
}

#[test]
fn unknown_bpe_pre_tokenizer_rejected() {
    fn put_string(buf: &mut Vec<u8>, value: &str) {
        buf.extend((value.len() as u64).to_le_bytes());
        buf.extend(value.as_bytes());
    }
    let config = serde_json::from_slice(include_bytes!("fixtures/llama3.json")).unwrap();
    let source = serde_json::from_slice(include_bytes!("fixtures/tied.header")).unwrap();
    let fixture = include_bytes!("fixtures/tied-q4_0.header");
    // Replace the model and pre-tokenizer fields, putting the model last.
    for (pre, valid) in [("default", true), ("llama-bpe", true), ("unknown", false)] {
        let mut data = fixture[..671].to_vec();
        data[16] += 1; // One additional metadata field for merges.
        put_string(&mut data, "tokenizer.ggml.pre");
        data.extend(8u32.to_le_bytes());
        put_string(&mut data, pre);
        put_string(&mut data, "tokenizer.ggml.merges");
        data.extend(9u32.to_le_bytes());
        data.extend(8u32.to_le_bytes());
        data.extend(1u64.to_le_bytes());
        put_string(&mut data, "a b");
        put_string(&mut data, "tokenizer.ggml.model");
        data.extend(8u32.to_le_bytes());
        put_string(&mut data, "gpt2");
        data.extend(&fixture[761..]);
        assert_eq!(
            facts(&data, 407104 + 96, &config, &source).is_some(),
            valid,
            "{pre}"
        );
    }
}
