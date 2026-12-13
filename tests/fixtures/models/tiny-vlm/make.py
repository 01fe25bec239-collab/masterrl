"""Build a tiny local LLaVA fixture and an image conversation from tiny-llama."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
import base64
import hashlib
import json
from pathlib import Path


def build(base: Path, out: Path) -> Path:
    """Write a deterministic vision-language model and a single training row."""
    import torch
    from transformers import (
        AutoTokenizer,
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
    )

    torch.manual_seed(17)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
    text = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    vision = CLIPVisionConfig(
        image_size=8,
        patch_size=4,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
    )
    cfg = LlavaConfig(
        text_config=text,
        vision_config=vision,
        image_token_index=tok.convert_tokens_to_ids("<image>"),
        image_seq_length=4,
    )
    LlavaForConditionalGeneration(cfg).save_pretrained(out)
    tok.save_pretrained(out)
    image = bytes([255, 0, 0]) * 64
    ref = "sha256:" + hashlib.sha256(image).hexdigest()
    row = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_ref", "image_ref": ref},
                    {"type": "text", "text": "Color?"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Red"}]},
        ],
        "meta": {"images": {ref: base64.b64encode(image).decode()}},
    }
    path = out.parent / "mm.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path
