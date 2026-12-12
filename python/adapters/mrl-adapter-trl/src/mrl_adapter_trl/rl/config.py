"""Settings for synchronous online RL in TRL."""

# pyright: reportMissingImports=false

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mrl_adapter_trl.config import CommonBlock
from mrl_adapter_trl.failures import ConfigError
from mrl_runtime.adapter import ResolvedConfig

# TRL RLOO has a dedicated objective and does not take a loss_type constructor option.
METHODS: dict[str, dict[str, str]] = {
    "grpo": {"loss_type": "grpo", "scale_rewards": "group"},
    "dr_grpo": {"loss_type": "dr_grpo", "scale_rewards": "none"},
    "dapo": {"loss_type": "dapo", "scale_rewards": "group"},
    "gspo": {
        "loss_type": "grpo",
        "importance_sampling_level": "sequence",
        "scale_rewards": "group",
    },
    "rloo": {"loss_type": "rloo"},
    "reinforce_pp": {"loss_type": "bnpo", "scale_rewards": "batch"},
}


class Settings(BaseModel):
    """Closed set of supported training settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    loss_type: str
    scale_rewards: str | None = None
    importance_sampling_level: str | None = None
    dynamic_sampling: bool = False
    max_steps: int = Field(100, ge=1, le=1_000_000)
    learning_rate: float = Field(1e-5, gt=0, le=1)
    num_generations: int = Field(4, ge=2, le=64)
    per_device_train_batch_size: int = Field(4, ge=2, le=64)
    max_completion_length: int = Field(64, ge=1, le=8192)
    temperature: float = Field(1.0, gt=0, le=10)
    beta: float = Field(0.0, ge=0, le=1)
    epsilon: float = Field(0.2, gt=0, lt=1)
    epsilon_high: float | None = Field(None, gt=0, lt=1)
    save_steps: int = Field(10, ge=1)
    gradient_checkpointing: bool = False


def parse(config: ResolvedConfig) -> tuple[CommonBlock, Settings]:
    """Apply and validate the method pins, then check the on-policy batch layout."""
    pins = METHODS[config.algorithm]
    for block, values in (("engine", config.engine), ("switch", config.switch)):
        for key, value in values.items():
            if (key in pins and value != pins[key]) or (block == "switch" and key not in pins):
                raise ConfigError(
                    "MRL-CAP-012", f"{key} is fixed in the {block} settings for this method."
                )
    if config.algorithm == "dapo" and config.engine.get("dynamic_sampling") is True:
        raise ConfigError("MRL-CAP-011", "DAPO dynamic sampling is not available with TRL.")
    if config.engine.keys() & (METHOD_FIELDS - pins.keys()) or (
        config.algorithm != "dapo" and "dynamic_sampling" in config.engine
    ):
        raise ConfigError("MRL-VAL-003", "This method does not use that training setting.")
    try:
        common = CommonBlock.model_validate(config.common)
        settings = Settings.model_validate({**config.engine, **pins})
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False)[0]
        path = "/".join(map(str, first["loc"]))
        raise ConfigError("MRL-VAL-003", f"{path}: {first['msg']}.") from error
    if settings.per_device_train_batch_size % settings.num_generations:
        raise ConfigError("MRL-CAP-009", "The batch must contain whole groups of completions.")
    return common, settings


METHOD_FIELDS = frozenset({"loss_type", "scale_rewards", "importance_sampling_level"})


def schema(algorithm: str) -> dict[str, Any]:
    """Return the form schema. Pinned fields can be omitted from submissions."""
    pins = METHODS[algorithm]
    result = Settings.model_json_schema()
    result.pop("required")
    properties = result["properties"]
    for name in METHOD_FIELDS - pins.keys():
        properties.pop(name)
    for name, value in pins.items():
        properties[name] = {"type": "string", "const": value, "default": value}
    if algorithm != "dapo":
        properties.pop("dynamic_sampling")
    return result


def rollout(config: ResolvedConfig) -> Mapping[str, Any]:
    """Read trusted launch settings through the same config envelope as preflight."""
    value = config.raw.get("rollout", {})
    if not isinstance(value, dict):
        raise ConfigError("MRL-VAL-003", "Rollout settings must be an object.")
    if "mode" in value and value["mode"] not in ("hf", "colocate", "server"):
        raise ConfigError("MRL-VAL-003", "Choose HF, colocated vLLM, or a vLLM server.")
    sync = value.get("sync", {})
    if not isinstance(sync, dict):
        raise ConfigError("MRL-VAL-003", "Rollout synchronization settings must be an object.")
    supported = {
        "mode": "synchronous",
        "max_policy_lag": 0,
        "sync_every_steps": 1,
        "on_stale": "drop",
    }
    for key, expected in supported.items():
        if key in sync and (type(sync[key]) is not type(expected) or sync[key] != expected):
            raise ConfigError("MRL-CAP-381", f"This TRL method requires {key} = {expected}.")
    return value


def rollout_mode(config: ResolvedConfig, device_kind: str) -> str:
    """Choose the same mode for validation and preparation."""
    mode = rollout(config).get("mode")
    if mode is None:
        if device_kind == "cpu":
            return "hf"
        raise ConfigError("MRL-VAL-003", "Choose a rollout mode for this training device.")
    if mode != "hf" and device_kind != "cuda":
        raise ConfigError("MRL-CAP-381", "This vLLM setup needs an NVIDIA trainer.")
    return str(mode)


if __name__ == "__main__":
    for method in METHODS:
        Path(__file__).with_name(f"{method}.schema.json").write_text(
            json.dumps(schema(method), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
