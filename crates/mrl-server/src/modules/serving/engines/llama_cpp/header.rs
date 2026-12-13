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
    (tensors.len() == shapes.len() + usize::from(tensors.contains_key("__metadata__")))
        .then_some(shapes)
}

fn tensor_bytes(name: &str, shape: &[usize], kind: u32, format: &str, tied: bool) -> Option<usize> {
    let n = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
    // b9000 keeps vectors in F32 and uses Q8 for the Q4 output projection.
    match (shape.len(), format, kind) {
        (1, _, 0) => n.checked_mul(4),
        (2, "f16", 1) => n.checked_mul(2),
        (2, "q8_0", 8) if shape[0].is_multiple_of(32) => (n / 32).checked_mul(34),
        (2, "q4_0", _) if shape[0].is_multiple_of(32) => {
            let output = name == "output.weight" || (tied && name == "token_embd.weight");
            match (output, kind) {
                (true, 8) => (n / 32).checked_mul(34),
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
            if key == "tokenizer.ggml.tokens"
                && (kind != 9 || element != 8 || n != dim(config, "vocab_size")?)
            {
                return None;
            }
            if element == 8 {
                for _ in 0..n {
                    string(&mut data)?;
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
