"""Closed, method-specific TRL forms and lazy trainer selection."""

# pyright: reportMissingImports=false

import json
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mrl_adapter_trl.config import CommonBlock
from mrl_adapter_trl.failures import ConfigError
from mrl_runtime.adapter import ResolvedConfig

# Upstream class prefix and fields fixed by the method. SimPO removes CPO's NLL term.
METHODS: dict[str, tuple[str, dict[str, Any]]] = {
    "dpo": ("DPO", {"loss_type": "sigmoid"}),
    "ipo": ("DPO", {"loss_type": "ipo"}),
    "kto": ("KTO", {"loss_type": "kto"}),
    "orpo": ("ORPO", {}),
    "cpo": ("CPO", {"loss_type": "sigmoid", "cpo_alpha": 1}),
    "simpo": ("CPO", {"loss_type": "simpo", "cpo_alpha": 0}),
    "online_dpo": ("OnlineDPO", {"loss_type": "sigmoid"}),
    "reward_model": ("Reward", {}),
}
EXPERIMENTAL = {"orpo": "orpo", "cpo": "cpo", "simpo": "cpo", "online_dpo": "online_dpo"}
PRECOMPUTE = {"dpo", "ipo", "kto"}
REFERENCE = PRECOMPUTE | {"online_dpo"}


def trainer_types(method: str) -> tuple[type, type]:
    """Load only this trainer. Missing experimental modules must not break other jobs."""
    name, _ = METHODS[method]
    path = f"trl.experimental.{EXPERIMENTAL[method]}" if method in EXPERIMENTAL else "trl"
    try:
        module = import_module(path)
        return getattr(module, name + "Config"), getattr(module, name + "Trainer")
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise ConfigError(
            "MRL-ENV-202",
            f"{method} is unavailable. This TRL installation cannot load {path}.{name}Trainer.",
        ) from exc


def dataset_schema(method: str) -> str:
    """The canonical input for this objective."""
    return {"kto": "pref.unpaired.v1", "online_dpo": "rl.prompt.v1"}.get(method, "pref.pairwise.v1")


class Settings(BaseModel):
    """Shared settings. The form and parser both exclude inapplicable fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
    max_steps: int = Field(100, ge=1, le=1_000_000)
    save_steps: int = Field(50, ge=1, le=1_000_000)
    logging_steps: int = Field(1, ge=1, le=100_000)
    learning_rate: float = Field(1e-5, gt=0, le=1)
    max_length: int = Field(512, ge=16, le=1_048_576)
    per_device_train_batch_size: int = Field(2, ge=1, le=1024)
    gradient_accumulation_steps: int = Field(1, ge=1, le=1024)
    gradient_checkpointing: bool = False
    optim: Literal["adamw_torch", "adamw_8bit", "paged_adamw_8bit"] = "adamw_torch"
    beta: float = Field(0.1, gt=0, le=100)
    precompute_ref_log_probs: bool = False
    simpo_gamma: float = Field(0.5, ge=0, le=100)
    max_new_tokens: int = Field(32, ge=1, le=8192)


def excluded(method: str) -> set[str]:
    """Fields that this trainer cannot use."""
    allowed = {
        "beta": method != "reward_model",
        "precompute_ref_log_probs": method in PRECOMPUTE,
        "simpo_gamma": method == "simpo",
        "max_new_tokens": method == "online_dpo",
    }
    return {field for field, active in allowed.items() if not active}


def parse(cfg: ResolvedConfig) -> tuple[CommonBlock, Settings]:
    """Refuse unknown settings and changes to the objective, including boolean number aliases."""
    for key in ("common", "engine", "switch"):
        if key in cfg.raw and not isinstance(cfg.raw[key], Mapping):
            raise ConfigError("MRL-VAL-003", f"The {key} block must be an object.")
    method = cfg.algorithm
    _, pins = METHODS[method]
    for block in (cfg.engine, cfg.switch):
        for key, value in block.items():
            if key in pins and (pins[key] != value or isinstance(value, bool)):
                raise ConfigError("MRL-CAP-012", f"{key} is fixed to {pins[key]} for {method}.")
    if cfg.switch.keys() - pins.keys() or cfg.engine.keys() & excluded(method):
        raise ConfigError("MRL-VAL-003", f"These training settings do not apply to {method}.")
    try:
        common = CommonBlock.model_validate(cfg.common)
        settings = Settings.model_validate({k: v for k, v in cfg.engine.items() if k not in pins})
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_url=False)[0]
        field = "/".join(map(str, first["loc"]))
        raise ConfigError("MRL-VAL-003", f"{field}: {first['msg']}.") from exc
    if method == "kto" and settings.per_device_train_batch_size < 2:
        raise ConfigError("MRL-CAP-005", "KTO needs at least two examples per batch.")
    if method == "online_dpo" and settings.max_new_tokens >= settings.max_length:
        raise ConfigError("MRL-VAL-003", "Leave room for the prompt in max_length.")
    return common, settings


def schema(method: str) -> dict[str, Any]:
    """The engine block used by the server and the training form."""
    result = Settings.model_json_schema()
    result["title"] = f"TRL {method}"
    fields = result["properties"]
    for name in excluded(method):
        del fields[name]
    for key, value in METHODS[method][1].items():
        fields[key] = {
            "type": "string" if isinstance(value, str) else "number",
            "const": value,
            "default": value,
            "readOnly": True,
        }
    if method == "kto":
        fields["per_device_train_batch_size"]["minimum"] = 2
    return result


if __name__ == "__main__":
    for algorithm in METHODS:
        Path(__file__).with_name(f"{algorithm}.schema.json").write_text(
            json.dumps(schema(algorithm), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
