"""Exports of an MLX checkpoint (EXPORT jobs).

- `hf-peft-adapter`: the checkpoint's PEFT adapter and tokenizer (LoRA/QLoRA checkpoints).
- `hf-safetensors` / `merged-safetensors`: full weights in Hugging Face layout. A LoRA
  checkpoint is fused into the staged base model by MLX, in the base model's dtype.
- `mlx`: the fused model quantized to 4 bits in MLX's own layout. It answers prompts on a Mac
  (mlx_lm.load) but can't be trained again: inference only.
"""

# pyright: reportMissingImports=false
# (the root type check runs without this adapter's environment)

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load, quantize_model, save_config, save_model

from mrl_adapter_mlx import checkpoint as ck
from mrl_adapter_mlx.failures import ConfigError, ModelIncompatibleError
from mrl_adapter_mlx.trainer import save_hf_weights
from mrl_runtime.adapter import ExportContext, ExportResult
from mrl_runtime.errors import FIELD_INVALID, FIELD_MISSING
from mrl_runtime.model import inspect_model

HF_FORMATS = ("hf-safetensors", "merged-safetensors")
MLX_BITS = 4
MLX_GROUP = 64
DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
QUANT_KEYS = ("quantization", "quantization_config")


def role(name: str) -> str:
    """The artifact role of an exported file."""
    if name.startswith("adapter_"):
        return "adapter"
    if name.endswith((".safetensors", ".safetensors.index.json")):
        return "weights"
    if name in ck.CONFIG_FILES:
        return "config"
    return "tokenizer"


def _listing(out: Path) -> tuple[tuple[str, str], ...]:
    return tuple(
        (p.relative_to(out).as_posix(), role(p.name))
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "artifact-manifest.json"
    )


def run_export(ctx: ExportContext, base: Path | None) -> ExportResult:
    """Write `ctx.format` for `ctx.checkpoint_path` into `ctx.output_dir`."""
    source, out, fmt = ctx.checkpoint_path, ctx.output_dir, ctx.format
    adapter = (source / ck.ADAPTER_CONFIG).is_file()
    if fmt == "hf-peft-adapter":
        if not adapter:
            raise ConfigError(
                FIELD_INVALID,
                "This checkpoint is a full model, so it has no adapter to export.",
                "Export it as hf-safetensors instead.",
            )
        ck.copy_files(source, out, (*ck.ADAPTER_FILES, *ck.TOKENIZER_FILES))
        return ExportResult(fmt, _listing(out))
    if fmt in HF_FORMATS and not adapter:
        names = tuple(p.name for p in source.glob("model*.safetensors*"))
        ck.copy_files(source, out, (*names, *ck.CONFIG_FILES, *ck.TOKENIZER_FILES))
        if not any(r == "weights" for _, r in _listing(out)):
            raise ConfigError(FIELD_INVALID, "The checkpoint has no weights to export.")
        return ExportResult(fmt, _listing(out))
    if adapter and base is None:
        raise ConfigError(
            FIELD_MISSING,
            "Merging an adapter needs its base model, and the job staged none.",
            "Start the export from the app, so it stages the base model too.",
        )
    model, tokenizer, config, folder = _fused(source, base if adapter else None)
    if fmt == "mlx":
        model, config = quantize_model(model, config, MLX_GROUP, MLX_BITS)
        save_model(out, model)
        save_config(config, out / "config.json")
        tokenizer.save_pretrained(str(out))
        return ExportResult(fmt, _listing(out))
    _save_hf(model, folder, out)
    ck.copy_files(source, out, ck.TOKENIZER_FILES)
    ck.copy_files(folder, out, tuple(n for n in ck.TOKENIZER_FILES if not (out / n).exists()))
    return ExportResult(fmt, _listing(out))


def _fused(source: Path, base: Path | None) -> tuple[nn.Module, Any, dict[str, Any], Path]:
    """The checkpoint as one MLX model (adapter fused into `base` when given), its tokenizer,
    config and the folder its config came from."""
    folder = base if base is not None else source
    model, tokenizer, config = load(str(folder), return_config=True)
    for key in QUANT_KEYS:
        config.pop(key, None)
    if base is None:
        return model, tokenizer, config, folder
    cfg = json.loads((source / ck.ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if str(cfg.get("peft_type", "")).upper() != "LORA":
        raise ConfigError(FIELD_INVALID, "The checkpoint's adapter is not a LoRA adapter.")
    r = int(cfg["r"])
    targets = set(cfg.get("target_modules") or [])
    keys = {
        path
        for layer in model.layers
        for path, module in layer.named_modules()
        if isinstance(module, nn.Linear) and path.rsplit(".", 1)[-1] in targets
    }
    lora = {"rank": r, "scale": float(cfg["lora_alpha"]) / r, "dropout": 0.0, "keys": keys}
    linear_to_lora_layers(model, len(model.layers), lora)
    weights = {ck.mlx_key(k): v.T for k, v in mx.load(str(source / ck.ADAPTER_WEIGHTS)).items()}
    expected = {
        k for k, _ in tree_flatten(model.parameters()) if k.endswith((".lora_a", ".lora_b"))
    }
    if set(weights) != expected:
        raise ConfigError(FIELD_INVALID, "The adapter doesn't fit this base model's layers.")
    model.load_weights(list(weights.items()), strict=False)
    fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused))
    return model, tokenizer, config, folder


def _save_hf(model: nn.Module, folder: Path, out: Path) -> None:
    """The model as Hugging Face safetensors in its config's dtype, with that config."""
    config: dict[str, Any] = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for key in QUANT_KEYS:
        config.pop(key, None)
    dtype = DTYPES.get(str(config.get("torch_dtype") or config.get("dtype") or ""), mx.float32)
    weights = {k: v.astype(dtype) for k, v in tree_flatten(model.parameters())}
    hf = {t.name for t in inspect_model(folder).tensors}
    unknown = sorted(k for k in weights if k not in hf)
    if unknown:
        raise ModelIncompatibleError(
            "MRL-CAP-400",
            f"MLX names this model's layers differently from Hugging Face ({unknown[0]}).",
            "Export it in the mlx format instead.",
        )
    save_hf_weights(weights, out)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    ck.copy_files(folder, out, ("generation_config.json",))
