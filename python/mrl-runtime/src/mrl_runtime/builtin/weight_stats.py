"""Inspect safetensors one tensor at a time with a bounded, repeatable sample."""

import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.merge_adapter import SafetensorsFile, bf16_to_f32
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.model.inspection import confined_model_file, indexed_safetensors

OPTIMIZER = "optimizer.safetensors"
LIMIT = 262144
FLOATS = {"F16": "<f2", "BF16": "<u2", "F32": "<f4", "F64": "<f8"}
type Index = dict[str, SafetensorsFile]


def index(folder: Path, *, single: Path | None = None) -> Index:
    """Resolve sharded and single-file models, rejecting ambiguous tensor names."""
    indexed = indexed_safetensors(folder)
    present = set(folder.rglob("*.safetensors")) - {folder / OPTIMIZER}
    # Readers prefer different files when an index and a standalone checkpoint
    # coexist. Every stored weight file must be part of the one selected layout.
    if single is not None:
        if any(folder.glob("*.safetensors.index.json")) or present != {single}:
            raise ValueError(
                "The adapter has ambiguous weights. Keep only adapter_model.safetensors."
            )
        files = [single]
    elif indexed is not None:
        if (folder / "model.safetensors").is_file() or set(indexed) != present:
            raise ValueError("The model has ambiguous weights. Keep only the indexed shards.")
        files = indexed
    else:
        files = sorted(p for p in present if p.parent == folder)
        if len(files) > 1 or set(files) != present:
            raise ValueError("The model has ambiguous weights. Keep one file or add a shard index.")
    result: Index = {}
    for path in files:
        shard = SafetensorsFile(confined_model_file(folder, path.relative_to(folder).as_posix()))
        for name in shard.entries:
            if name in result or len(name) > 512 or len(result) >= 40000:
                raise ValueError("The model has duplicate, too long or too many tensor names.")
            result[name] = shard
    if not result:
        raise ValueError("Choose a model with safetensors weights.")
    return result


def sample(shard: SafetensorsFile, name: str) -> np.ndarray:
    """Use the same evenly spaced indices for both sides of a comparison."""
    entry = shard.entries[name]
    dtype = entry["dtype"]
    if dtype not in FLOATS:
        raise ValueError(f"Choose floating-point weights. {name} uses {dtype}.")
    count = math.prod(entry["shape"])
    if count == 0:
        raise ValueError(f"{name} has no weights.")
    data = np.memmap(
        shard.path,
        dtype=FLOATS[dtype],
        mode="r",
        offset=shard.start + entry["data_offsets"][0],
        shape=(count,),
    )
    values = data[:: (count + LIMIT - 1) // LIMIT]
    if dtype == "BF16":
        values = bf16_to_f32(values)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains invalid numbers.")
    return values.astype(np.float64)


def describe(name: str, shard: SafetensorsFile, base: Index) -> dict[str, Any]:
    entry = shard.entries[name]
    shape = entry["shape"]
    count = math.prod(shape)
    values = sample(shard, name)
    bins, _ = np.histogram(values, bins=12)
    factor = math.sqrt(count / values.size)
    row: dict[str, Any] = {
        "name": name,
        "shape": shape,
        "count": count,
        "samples": values.size,
        "sampled": count != values.size,
        "norm": float(np.linalg.norm(values)) * factor,
        "mean": float(values.mean()),
        "std": float(values.std()),
        "sparsity": float((values == 0).mean()),
        "bins": bins.tolist(),
        "min": float(values.min()),
        "max": float(values.max()),
    }
    if ".lora_" in name and len(shape) == 2:
        row["adapter_rank"] = shape[0 if "_A" in name else 1]
    if base:
        if name not in base or base[name].entries[name]["shape"] != shape:
            raise ValueError(f"The comparison model has a different shape or is missing {name}.")
        delta = values - sample(base[name], name)
        row["change"] = float(np.linalg.norm(delta)) * factor
    return row


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    if "model" not in staged or inputs:
        return [Issue(TASK_INPUT_INVALID, "Stage the model and optionally its base.")]
    return []


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    model = index(ctx.staged_paths["model"])
    base = index(ctx.staged_paths["base"]) if "base" in ctx.staged_paths else {}
    rows: list[dict[str, Any]] = []
    for name, shard in model.items():
        if ctx.cancelled():
            return
        rows.append(describe(name, shard, base))
        if len(rows) % 64 == 0 or len(rows) == len(model):
            yield Progress(step=len(rows), total_steps=len(model), phase="inspect")
    stats = {
        "parameters": sum(r["count"] for r in rows),
        "sampled": any(r["sampled"] for r in rows),
        "tensors": rows,
    }
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "stats.json").write_text(json.dumps(stats, allow_nan=False), encoding="utf8")
    yield TaskOutput("stats.json", role="data", format="json")


WEIGHT_STATS = BuiltinTask("weight_stats", "DATA_PREP", "other", _validate, _run)
