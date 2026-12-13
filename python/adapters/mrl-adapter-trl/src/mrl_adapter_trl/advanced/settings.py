"""Closed settings for small, single-machine training jobs."""

# pyright: reportMissingImports=false

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mrl_adapter_trl.config import UpdateSettings
from mrl_adapter_trl.failures import ConfigError
from mrl_runtime.adapter import ResolvedConfig

MM = "x-trl.mm_sft"
LOGIT = "distill_logit"
SCHEMAS = {
    MM: "mm.messages.v1",
    LOGIT: "rl.prompt.v1",
    "distill_offline": "distill.v1",
    "pretrain_clm": "pretrain.text.v1",
}


class Common(BaseModel):
    """These trainers use full updates and single precision."""

    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)
    max_steps: int = Field(10, ge=1, le=1000000)
    seed: int = Field(0, ge=0, le=2**32 - 1)
    update: UpdateSettings = UpdateSettings(strategy="full")
    precision: Literal["auto", "fp32"] = "auto"


class Train(BaseModel):
    """A bounded budget and optimizer for full training."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    max_length: int = Field(128, ge=16, le=8192)
    learning_rate: float = Field(0.00005, gt=0, le=1)
    save_steps: int = Field(100, ge=1, le=1000000)


class Logit(Train):
    """On-policy generation and generalized Jensen-Shannon loss."""

    beta: float = Field(0.5, ge=0, le=1)
    temperature: float = Field(1.0, ge=0.01, le=10)
    max_completion_length: int = Field(8, ge=1, le=2048)


def parse(cfg: ResolvedConfig) -> tuple[Common, Train]:
    try:
        common_fields = dict(cfg.common)
        engine = dict(cfg.engine)
        if "max_steps" in engine:
            steps = engine.pop("max_steps")
            if common_fields.setdefault("max_steps", steps) != steps:
                raise ConfigError("MRL-VAL-003", "Set the step count only in common.max_steps.")
        common = Common.model_validate(common_fields)
        settings = (Logit if cfg.algorithm == LOGIT else Train).model_validate(engine)
    except ValidationError as exc:
        field = exc.errors()[0]["loc"]
        raise ConfigError(
            "MRL-VAL-003", f"Check the training setting {'.'.join(map(str, field))}."
        ) from exc
    if cfg.switch or common.update.strategy != "full":
        raise ConfigError("MRL-VAL-003", "Use a full update with no training switches.")
    return common, settings
