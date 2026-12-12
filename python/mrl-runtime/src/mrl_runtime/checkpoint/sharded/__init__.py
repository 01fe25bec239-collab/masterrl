"""Seal a complete trainer save before the normal worker upload and commit.

One writer (rank zero) collects the small per-rank RNG files over the process
group. Weight shards are contiguous byte ranges. The CPU conversion job only
copies verified bytes and never loads a pickled optimizer or trainer state.
"""

import json
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, cast

from mrl_runtime.builtin.merge_adapter import SafetensorsFile
from mrl_runtime.checkpoint.files import sha256_file
from mrl_runtime.model.inspection import read_json

INDEX = "shards.json"
HF_INDEX = "model.safetensors.index.json"
WEIGHTS = "model.safetensors"
FORMAT = "mrl-sharded-sft/v1"
AUX = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)
MAX_RANKS = 16
_BLOCK = 1 << 20


def _regular(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe checkpoint file {path.name}.")
    return path


def _part(rank: int, world: int) -> str:
    return f"model-{rank + 1:05}-of-{world:05}.safetensors"


def _write(path: Path, groups: list[tuple[SafetensorsFile, list[str]]]) -> int:
    """Rewrite offsets and stream tensor data in bounded chunks."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for source, names in groups:
        for name in names:
            if name in header:
                raise ValueError("Duplicate tensor in checkpoint shards.")
            entry = source.entries[name]
            lo, hi = entry["data_offsets"]
            header[name] = {**entry, "data_offsets": [offset, offset + hi - lo]}
            offset += hi - lo
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("xb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for source, names in groups:
            with source.path.open("rb") as src:
                for name in names:
                    lo, hi = source.entries[name]["data_offsets"]
                    src.seek(source.start + lo)
                    while lo < hi:
                        chunk = src.read(min(hi - lo, _BLOCK))
                        if not chunk:
                            raise ValueError("A tensor ended before its declared size.")
                        out.write(chunk)
                        lo += len(chunk)
    return offset


def _state(world: int, strategy: str, scaler: bool) -> list[str]:
    names = ["trainer_state.json", "scheduler.pt", "optimizer.pt", "rng_state.pth"]
    names.extend(f"rng_state_{rank}.pth" for rank in range(1, world))
    if strategy == "fsdp":
        names.append("pytorch_model_fsdp.bin")
    if scaler:
        names.append("scaler.pt")
    return names


def _file_info(path: Path) -> dict[str, Any]:
    return {"size": _regular(path).stat().st_size, "sha256": sha256_file(path)}


def _check_scaler(scaler: bool, fp16: bool | None) -> None:
    if fp16 is not None and fp16 != scaler:
        raise ValueError("The gradient scaler must match the training precision.")


def seal(root: Path, world: int, step: int, strategy: str, *, fp16: bool = False) -> None:
    """Split a single HF weight file. Publish the index last, or raise before staging."""
    if not 2 <= world <= MAX_RANKS or step < 1 or strategy not in ("ddp", "fsdp"):
        raise ValueError("Invalid distributed training topology or step.")
    if root.is_symlink() or (root / INDEX).exists():
        raise ValueError("A checkpoint must be sealed in a new training folder.")
    scaler = (root / "scaler.pt").exists()
    _check_scaler(scaler, fp16)
    # Keep P23's standard Trainer names in the durable manifest.
    _regular(root / "rng_state_0.pth").rename(root / "rng_state.pth")
    if strategy == "fsdp":
        _regular(root / "optimizer.bin").rename(root / "optimizer.pt")
    state = _state(world, strategy, scaler)
    files = {name: _file_info(root / name) for name in state}
    files.update({name: _file_info(root / name) for name in AUX if (root / name).exists()})
    if "config.json" not in files:
        raise ValueError("The checkpoint needs a model configuration.")
    original = _regular(root / WEIGHTS)
    model = SafetensorsFile(original)
    tensors = sorted(model.entries)
    if len(tensors) < world:
        raise ValueError("The model has fewer tensors than ranks.")
    mapping: dict[str, str] = {}
    total = 0
    for rank in range(world):
        group = tensors[rank::world]
        part = _part(rank, world)
        total += _write(root / part, [(model, group)])
        files[part] = _file_info(root / part)
        mapping.update(dict.fromkeys(group, part))
    with (root / HF_INDEX).open("x", encoding="utf-8") as index:
        json.dump({"weight_map": mapping, "metadata": {"total_size": total}}, index)
    files[HF_INDEX] = _file_info(root / HF_INDEX)
    doc = {
        "format": FORMAT,
        "world_size": world,
        "strategy": strategy,
        "step": step,
        "files": files,
        "scaler": scaler,
    }
    _validate(doc)
    if read_json(root / "trainer_state.json").get("global_step") != step:
        raise ValueError("The trainer and checkpoint steps disagree.")
    original.unlink()
    with (root / (INDEX + ".tmp")).open("x", encoding="utf-8") as pending:
        json.dump(doc, pending, sort_keys=True)
    Path(pending.name).replace(root / INDEX)


def _read(root: Path) -> dict[str, Any]:
    index = _regular(root / INDEX)
    if root.is_symlink() or index.stat().st_size > _BLOCK:
        raise ValueError("Invalid checkpoint index.")
    doc = read_json(index)
    _validate(doc)
    return doc


def _validate(doc: dict[str, Any]) -> None:
    """Sealing, resume and conversion share the same closed file list."""
    if (
        doc.get("format") != FORMAT
        or type(doc.get("world_size")) is not int
        or not 2 <= doc["world_size"] <= MAX_RANKS
        or type(doc.get("step")) is not int
        or doc["step"] < 1
        or doc.get("strategy") not in ("ddp", "fsdp")
        or not isinstance(doc.get("files"), dict)
    ):
        raise ValueError("Invalid checkpoint topology.")
    world = doc["world_size"]
    files = doc["files"]
    scaler = doc.get("scaler")
    if not isinstance(scaler, bool):
        raise ValueError("Invalid gradient scaler setting.")
    required = {
        HF_INDEX,
        "config.json",
        *_state(world, doc["strategy"], scaler),
        *(_part(rank, world) for rank in range(world)),
    }
    if not required.issubset(files) or files.keys() - required - set(AUX):
        raise ValueError("The checkpoint file list is incomplete or unsafe.")
    for raw in files.values():
        if not isinstance(raw, dict):
            raise ValueError("Invalid checkpoint file descriptor.")
        info = cast(dict[str, Any], raw)
        if (
            info.keys() != {"size", "sha256"}
            or type(info.get("size")) is not int
            or not 0 < info["size"] < 1 << 63
            or not isinstance(info.get("sha256"), str)
            or len(info["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in info["sha256"])
        ):
            raise ValueError("Invalid checkpoint file descriptor.")


def _join(root: Path, tmp: Path, files: dict[str, Any], world: int) -> None:
    if files.get(HF_INDEX) != _file_info(root / HF_INDEX):
        raise ValueError("The weight index does not match its hash.")
    groups: list[tuple[SafetensorsFile, list[str]]] = []
    mapping: dict[str, str] = {}
    for rank in range(world):
        name = _part(rank, world)
        if files.get(name) != _file_info(root / name):
            raise ValueError(f"Checkpoint shard {rank} does not match its hash.")
        part = SafetensorsFile(root / name)
        if not part.entries:
            raise ValueError("An empty weight shard cannot be restored.")
        mapping.update(dict.fromkeys(part.entries, name))
        groups.append((part, list(part.entries)))
    if read_json(root / HF_INDEX).get("weight_map") != mapping:
        raise ValueError("The weight index does not cover the checkpoint tensors.")
    _write(tmp / WEIGHTS, groups)


def materialize(
    root: Path,
    destination: Path,
    *,
    resume: tuple[int, str] | None = None,
    fp16: bool | None = None,
) -> list[str]:
    """Atomically restore a private trainer folder or a weights-only Transformers model."""
    doc = _read(root)
    world: int = doc["world_size"]
    files: dict[str, Any] = doc["files"]
    names = [name for name in AUX if name in files]
    if "config.json" not in names:
        raise ValueError("The checkpoint has no model configuration.")
    if resume is not None:
        if resume != (world, doc["strategy"]):
            raise ValueError("Resume with the original number of machines and strategy.")
        _check_scaler(doc["scaler"], fp16)
        names += _state(world, resume[1], doc["scaler"])
    if destination.exists() or destination.is_symlink():
        raise ValueError("Restore the checkpoint into an empty location.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=destination.parent))
    try:
        _join(root, tmp, files, world)
        for name in names:
            shutil.copyfile(_regular(root / name), tmp / name)
            if files.get(name) != _file_info(tmp / name):
                raise ValueError(f"The saved {name} does not match its hash.")
        if resume is not None:
            (tmp / "rng_state.pth").rename(tmp / "rng_state_0.pth")
            if resume[1] == "fsdp":
                (tmp / "optimizer.pt").rename(tmp / "optimizer.bin")
            trainer = read_json(tmp / "trainer_state.json")
            if trainer.get("global_step") != doc["step"]:
                raise ValueError("The trainer and checkpoint steps disagree.")
        tmp.rename(destination)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return sorted(path.name for path in destination.iterdir())
