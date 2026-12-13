"""Offline, deterministic weight controls. Only write into a new output folder."""

import json
import math
import re
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.import_model import MODEL_DIR, license_of, report, write_outputs
from mrl_runtime.builtin.merge_adapter import bf16_to_f32, f32_to_bf16, merge
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent
from mrl_runtime.builtin.weight_stats import FLOATS, Index, index
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.model import inspect_model
from mrl_runtime.model.inspection import confined_model_file

METHODS = ("linear", "slerp", "ties", "dare", "blend", "scale", "unmerge")


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    method = inputs.get("method")
    ratio = inputs.get("ratio", 0.5)
    layers = inputs.get("layers", [])
    required = {"base"}
    if method != "unmerge":
        required.add("other")
    if method in ("ties", "dare"):
        required.add("origin")
    if (
        method not in METHODS
        or not required.issubset(staged)
        or type(ratio) not in (int, float)
        or not 0 <= ratio <= (2 if method == "scale" else 1)
        or not isinstance(layers, list)
        or len(cast(list[object], layers)) > 4096
        or any(type(n) is not int or n < 0 for n in cast(list[object], layers))
        or (method == "blend" and not layers)
    ):
        return [Issue(TASK_INPUT_INVALID, "Check the method, models, strength and layer numbers.")]
    return []


def combine(
    method: str,
    pair: tuple[np.ndarray, np.ndarray],
    ratio: float,
    origin: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix full tensors or merge task vectors relative to a shared origin."""
    a, b = pair
    if method == "slerp":
        scale = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
        if scale > 0:
            cosine = float(np.vdot(a, b)) / scale
            if abs(cosine) < 0.9995:
                angle = math.acos(cosine)
                return (math.sin((1 - ratio) * angle) * a + math.sin(ratio * angle) * b) / math.sin(
                    angle
                )
    if method in ("ties", "dare"):
        if origin is None:
            raise ValueError("Task merging needs the common base model.")
        x, y = a - origin, b - origin
        if method == "dare":
            # Drop half the updates independently, rescale survivors to preserve expectation.
            x *= 2 * (rng.random(x.shape) >= 0.5)
            y *= 2 * (rng.random(y.shape) >= 0.5)
            return origin + (1 - ratio) * x + ratio * y
        for task in (x, y):
            task[np.abs(task) < np.quantile(np.abs(task), 0.8)] = 0
        sign = np.sign((1 - ratio) * x + ratio * y)
        left = (1 - ratio) * (np.sign(x) == sign)
        right = ratio * (np.sign(y) == sign)
        return origin + np.divide(
            left * x + right * y, left + right, out=np.zeros_like(x), where=(left + right) > 0
        )
    return (1 - ratio) * a + ratio * b


def _full(folder: Path) -> Index:
    info = inspect_model(folder)
    if info.kind != "full_weights" or info.format != "safetensors" or info.quantization:
        raise ValueError("Use full, unquantized safetensors weights.")
    tensors = index(folder)
    if any(st.entries[name]["dtype"] not in FLOATS for name, st in tensors.items()):
        raise ValueError("Choose floating-point weights.")
    return tensors


def _layout(folder: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(
        confined_model_file(folder, "config.json").read_text(encoding="utf8")
    )
    # Equal matrix shapes alone do not define attention or expert routing.
    keys = (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "num_local_experts",
        "num_experts",
        "num_experts_per_tok",
        "vocab_size",
        "n_head",
        "n_head_kv",
        "n_embd",
        "n_layer",
        "multi_query",
        "num_key_value_groups",
        "rope_theta",
        "rope_scaling",
        "partial_rotary_factor",
        "sliding_window",
        "layer_types",
        "qk_rope_head_dim",
        "qk_nope_head_dim",
        "v_head_dim",
        "kv_lora_rank",
        "q_lora_rank",
        "attention_bias",
        "tie_word_embeddings",
        "hidden_act",
    )
    return {
        f"{section}.{k}": cfg.get(k)
        for section, cfg in (
            ("model", config),
            ("text", config.get("text_config") or dict[str, Any]()),
        )
        for k in keys
    }


def _compatible(base: Path, folder: Path, tensors: Index) -> Index:
    other = _full(folder)
    a, b = inspect_model(base), inspect_model(folder)
    if (
        not a.architecture
        or a.architecture != b.architecture
        or a.model_type != b.model_type
        or _layout(base) != _layout(folder)
        or not a.tokenizer_sha256
        or a.tokenizer_sha256 != b.tokenizer_sha256
        or other.keys() != tensors.keys()
        or any(st.entries[n]["shape"] != other[n].entries[n]["shape"] for n, st in tensors.items())
    ):
        raise ValueError("Choose versions with matching architecture, tensor shapes and tokenizer.")
    return other


def _scale(base: Path, other: Path, out: Path, ratio: float) -> None:
    if inspect_model(other).kind != "adapter":
        raise ValueError("Choose a LoRA adapter for this base.")
    cfg = json.loads(confined_model_file(other, "adapter_config.json").read_text(encoding="utf8"))
    confined_model_file(other, "adapter_model.safetensors")
    if cfg.get("modules_to_save") or any(
        not re.search(r"\.lora_(?:embedding_)?[AB](?:\.|$)", name) for name in index(other)
    ):
        raise ValueError("Use a LoRA adapter without replacement weights (modules_to_save).")
    cfg["lora_alpha"] = float(cfg.get("lora_alpha", cfg["r"])) * ratio
    # Reuse the registry's PEFT merge with a private copy of the scaled configuration.
    temp = out.parent / "scaled"
    temp.mkdir()
    try:
        (temp / "adapter_config.json").write_text(json.dumps(cfg, allow_nan=False), encoding="utf8")
        shutil.copyfile(other / "adapter_model.safetensors", temp / "adapter_model.safetensors")
        merge(base, temp, out, "auto")
    finally:
        shutil.rmtree(temp)


def _check_output(out: Path) -> None:
    # Check the stored values after rounding, including BF16 bit patterns, copied
    # layers and LoRA merges. Do not publish the manifest until all shards pass.
    for name, shard in index(out).items():
        entry = shard.entries[name]
        dtype = entry["dtype"]
        data = np.memmap(
            shard.path,
            dtype=FLOATS[dtype],
            mode="r",
            offset=shard.start + entry["data_offsets"][0],
            shape=(math.prod(entry["shape"]),),
        )
        for start in range(0, data.size, 262144):
            block = data[start : start + 262144]
            if not np.isfinite(bf16_to_f32(block) if dtype == "BF16" else block).all():
                raise ValueError(
                    f"These settings overflow {name}. Check the strength and source weights."
                )


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    if issues := _validate(ctx.inputs, ctx.staged_paths):
        raise ValueError(issues[0].message)
    root = ctx.output_dir
    root.mkdir(parents=True, exist_ok=True)
    out = root / MODEL_DIR
    base = ctx.staged_paths["base"]
    tensors = _full(base)
    method = ctx.inputs["method"]
    ratio = float(ctx.inputs.get("ratio", 0.5))
    if method == "scale":
        _scale(base, ctx.staged_paths["other"], out, ratio)
    else:
        other = _compatible(base, ctx.staged_paths["other"], tensors) if method != "unmerge" else {}
        source = (
            _compatible(base, ctx.staged_paths["origin"], tensors)
            if method in ("ties", "dare")
            else {}
        )
        rng = np.random.default_rng(49)
        layers = set(ctx.inputs.get("layers", []))
        seen: set[int] = set()
        # Keep the original offsets, shard index and metadata. Replace only tensor bytes.
        if any(p.is_symlink() for p in base.rglob("*")):
            raise ValueError("Model files must stay inside the model folder.")
        shutil.copytree(base, out, copy_function=shutil.copyfile)
        for step, (name, st) in enumerate(tensors.items(), 1):
            if ctx.cancelled():
                return
            if step % 16 == 0 or step == len(tensors):
                yield Progress(step=step, total_steps=len(tensors), phase="merge")
            if method == "unmerge":
                continue
            if method == "blend":
                match = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.", name)
                if not match or int(match[1]) not in layers:
                    continue
                seen.add(int(match[1]))
            values = combine(
                method,
                (st.float32(name), other[name].float32(name)),
                ratio,
                source[name].float32(name) if source else None,
                rng,
            )
            entry = st.entries[name]
            dtype = entry["dtype"]
            encoded = f32_to_bf16(values) if dtype == "BF16" else values.astype(FLOATS[dtype])
            with (out / st.path.relative_to(base)).open("r+b") as file:
                file.seek(st.start + entry["data_offsets"][0])
                file.write(encoded.tobytes())
        if method == "blend" and seen != layers:
            raise ValueError("Choose layer numbers present in this model.")
    _check_output(out)
    doc = report(out, license=license_of(out), source={})
    yield from write_outputs(root, out, doc, copied=True)


WEIGHT_OPS = BuiltinTask("weight_ops", "CONVERT", "model", _validate, _run)
