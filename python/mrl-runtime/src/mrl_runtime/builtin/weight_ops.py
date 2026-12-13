"""Offline, deterministic weight controls. Only write into a new output folder."""

import json
import math
import re
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.import_model import MODEL_DIR, license_of, report, write_outputs
from mrl_runtime.builtin.merge_adapter import bf16_to_f32, f32_to_bf16, merge
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent
from mrl_runtime.builtin.weight_stats import FLOATS, OPTIMIZER, Index, index
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.model import inspect_model
from mrl_runtime.model._json import arr, obj
from mrl_runtime.model.inspection import confined_model_file, read_json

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


_METADATA = {"_name_or_path", "torch_dtype", "dtype", "transformers_version", "use_cache"}


def _structural(value: object) -> object:
    if (items := arr(value)) is not None:
        return [_structural(item) for item in items]
    if (config := obj(value)) is None:
        return value
    layout = {key: _structural(v) for key, v in config.items() if key not in _METADATA}
    if (names := arr(layout.get("architectures"))) is not None:
        layout["architectures"] = sorted(names, key=str)
    return layout


def _layout(folder: Path) -> str:
    config = read_json(confined_model_file(folder, "config.json"))
    # Match the inspector's head-count spelling without hiding conflicting keys.
    if "num_attention_heads" not in config:
        for alias in ("n_head", "n_heads", "num_heads"):
            if alias in config:
                config["num_attention_heads"] = config.pop(alias)
                break
    return json.dumps(_structural(config), sort_keys=True, allow_nan=False)


def _compatible(base: Path, folder: Path, tensors: Index) -> Index:
    other = _full(folder)
    a, b = inspect_model(base), inspect_model(folder)
    if (
        not a.architecture
        or not b.architecture
        or a.model_type != b.model_type
        or a.shape != b.shape
        or a.rope_scaling != b.rope_scaling
        or a.moe != b.moe
        or a.vision != b.vision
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
    weights = confined_model_file(other, "adapter_model.safetensors")
    if cfg.get("modules_to_save") or any(
        not re.search(r"\.lora_(?:embedding_)?[AB](?:\.|$)", name)
        for name in index(other, single=weights)
    ):
        raise ValueError("Use a LoRA adapter without replacement weights (modules_to_save).")
    cfg["lora_alpha"] = float(cfg.get("lora_alpha", cfg["r"])) * ratio
    # Reuse the registry's PEFT merge with a private copy of the scaled configuration.
    temp = out.parent / "scaled"
    temp.mkdir()
    try:
        (temp / "adapter_config.json").write_text(json.dumps(cfg, allow_nan=False), encoding="utf8")
        shutil.copyfile(weights, temp / "adapter_model.safetensors")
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


def _model_only(folder: Path, clean: Path) -> Path:
    # MLX stores resume state alongside the model. The inspector and PEFT
    # merger scan folders independently, so give both the same weights-only view.
    if not (folder / OPTIMIZER).is_file():
        return folder
    for source in folder.rglob("*"):
        if source.is_symlink():
            raise ValueError("Model files must stay inside the model folder.")
        if not source.is_file() or (
            source.parent == folder
            and source.name in {OPTIMIZER, "trainer_state.json", "checkpoint-manifest.json"}
        ):
            continue
        dest = clean / source.relative_to(folder)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.hardlink_to(source)
        except OSError:
            # Staged inputs may be on a separate read-only mount.
            shutil.copyfile(source, dest)
    return clean


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    if issues := _validate(ctx.inputs, ctx.staged_paths):
        raise ValueError(issues[0].message)
    root = ctx.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as scratch:
        paths = {
            k: _model_only(ctx.staged_paths[k], Path(scratch) / k)
            for k in ("base", "other", "origin")
            if k in ctx.staged_paths
        }
        yield from _apply(ctx, paths)


def _apply(ctx: TaskContext, paths: Mapping[str, Path]) -> Iterator[TaskEvent]:
    root = ctx.output_dir
    out = root / MODEL_DIR
    base = paths["base"]
    tensors = _full(base)
    method = ctx.inputs["method"]
    ratio = float(ctx.inputs.get("ratio", 0.5))
    if method == "scale":
        _scale(base, paths["other"], out, ratio)
    else:
        other = _compatible(base, paths["other"], tensors) if method != "unmerge" else {}
        source = _compatible(base, paths["origin"], tensors) if method in ("ties", "dare") else {}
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
