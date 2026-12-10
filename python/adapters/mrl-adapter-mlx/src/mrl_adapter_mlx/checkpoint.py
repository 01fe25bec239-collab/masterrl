"""The `mlx-sft-v1` checkpoint folder and its resume checks.

The weights are in the formats the rest of the platform reads, so the evaluator, promotion,
adapter merging and the TRL engine use an MLX checkpoint like any other:

- LoRA / QLoRA (kind `adapter_only`): a PEFT LoRA adapter, `adapter_model.safetensors` +
  `adapter_config.json`. MLX's `x @ a @ b * scale` is PEFT's `B(A(x)) * alpha / r` with
  A = a.T, B = b.T and alpha = scale * r, so the conversion is exact both ways.
- full (kind `full_resume`): Hugging Face safetensors (`model.safetensors`, sharded when big)
  with the base model's `config.json`.

Training state for an exact resume, next to the weights: `optimizer.safetensors` (MLX optimizer
state, including its step and learning rate) and `trainer_state.json` (step, tokens seen and
the settings that must not change). The batch order (data.BatchPlan) and the dropout noise
(seeded from the run seed and the step) depend only on the step, so no data position or
random state is stored.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrl_adapter_mlx.failures import CANNOT_RESUME, OTHER_FORMAT
from mrl_runtime.adapter import Issue

FORMAT = "mlx-sft-v1"
ENGINE = "mlx"
CHECKPOINT_MANIFEST = "checkpoint-manifest.json"
TRAINER_STATE = "trainer_state.json"
OPTIMIZER = "optimizer.safetensors"
STATE_FILES = (TRAINER_STATE, OPTIMIZER)
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_FILES = (ADAPTER_WEIGHTS, ADAPTER_CONFIG)
PEFT_PREFIX = "base_model.model."
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
)
CONFIG_FILES = ("config.json", "generation_config.json")
# Settings a resumed run must share with the checkpoint, or the step means something else.
FIXED = ("strategy", "precision", "lora", "quantization", "optimizer", "plan")


def peft_key(mlx_name: str) -> str:
    """`model.layers.0.self_attn.q_proj.lora_a` -> PEFT's `...q_proj.lora_A.weight`."""
    module, leaf = mlx_name.rsplit(".", 1)
    part = {"lora_a": "lora_A", "lora_b": "lora_B"}[leaf]
    return f"{PEFT_PREFIX}{module}.{part}.weight"


def mlx_key(peft_name: str) -> str:
    """The inverse of `peft_key`."""
    body = peft_name.removeprefix(PEFT_PREFIX).removesuffix(".weight")
    module, part = body.rsplit(".", 1)
    leaf = {"lora_A": "lora_a", "lora_B": "lora_b"}[part]
    return f"{module}.{leaf}"


def peft_config(
    *, r: int, alpha: float, dropout: float, modules: list[str], base: str
) -> dict[str, Any]:
    """A PEFT `adapter_config.json` for a plain LoRA on `modules` (leaf names)."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "target_modules": sorted(set(modules)),
        "bias": "none",
        "fan_in_fan_out": False,
        "use_dora": False,
        "use_rslora": False,
        "inference_mode": True,
        "modules_to_save": None,
    }


def copy_files(source: Path, out: Path, names: tuple[str, ...]) -> list[str]:
    """Copy the named regular files that exist in `source`; returns the names copied."""
    copied: list[str] = []
    for name in dict.fromkeys(names):
        path = source / name
        if path.is_file() and not path.is_symlink():
            shutil.copyfile(path, out / name)
            copied.append(name)
    return copied


def read_state(path: Path) -> dict[str, Any]:
    """`trainer_state.json` of a checkpoint folder; refuses one we did not write."""
    try:
        doc: object = json.loads((path / TRAINER_STATE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("The checkpoint's training state can't be read.") from exc
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ValueError("The checkpoint's training state is not an MLX one.")
    step = doc.get("step")
    if type(step) is not int or step < 0:
        raise ValueError("The checkpoint has no valid training step.")
    return doc


def _manifest_issue(path: Path) -> Issue | None:
    where = "/inputs/resume_from"
    manifest_path = path / CHECKPOINT_MANIFEST
    if not manifest_path.is_file():
        return None
    try:
        doc: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        doc = None
    if not isinstance(doc, dict):
        return Issue(CANNOT_RESUME, "The checkpoint's manifest can't be read.", path=where)
    engine = doc.get("engine")
    name = engine.get("name") if isinstance(engine, dict) else None
    fmt = doc.get("format")
    if fmt != FORMAT or name != ENGINE:
        return Issue(
            OTHER_FORMAT,
            f"This checkpoint came from {name!r} ({fmt!r}), not the MLX engine.",
            path=where,
            hint="Resume it with the engine that made it, or start a new run.",
        )
    return None


def missing_files(path: Path, adapter: bool) -> list[str]:
    """Files a resume needs that `path` lacks."""
    names = {p.name for p in path.iterdir()} if path.is_dir() else set()
    weights: tuple[str, ...] = ADAPTER_FILES if adapter else ()
    missing = [n for n in (*weights, *STATE_FILES) if n not in names]
    if not adapter and not ({"model.safetensors", "model.safetensors.index.json"} & names):
        missing.insert(0, "model.safetensors")
    return missing


def resume_issues(path: Path, fixed: Mapping[str, Any]) -> list[Issue]:
    """Why `path` can't resume a run with these fixed settings (empty: it can). Only the keys
    `fixed` has are compared: validation knows no batch plan yet, prepare does."""
    where = "/inputs/resume_from"
    if (issue := _manifest_issue(path)) is not None:
        return [issue]
    missing = missing_files(path, fixed.get("strategy") != "full")
    if missing:
        return [
            Issue(
                CANNOT_RESUME,
                f"This checkpoint can't resume training: it has no {', '.join(missing)}.",
                path=where,
                hint="Resume from an earlier checkpoint, or start a new run.",
            )
        ]
    try:
        state = read_state(path)
    except ValueError as exc:
        return [Issue(CANNOT_RESUME, str(exc), path=where)]
    if "optimizer" in fixed and "optimizer" not in state:
        return [
            Issue(
                CANNOT_RESUME,
                "This checkpoint doesn't record which optimizer it used.",
                path=where,
                hint="Use a checkpoint that records the optimizer, or start a new run.",
            )
        ]
    changed = [key for key in FIXED if key in fixed and state.get(key) != fixed[key]]
    if changed:
        return [
            Issue(
                CANNOT_RESUME,
                "This checkpoint was made with different settings "
                f"({', '.join(changed)}), so training can't continue from it.",
                path=where,
                hint="Resume with the settings the run started with, or start a new run.",
            )
        ]
    return []
