"""Algorithm pins and the bounded CPU conformance profile."""
# pyright: reportMissingImports=false

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from mrl_runtime.adapter import ResolvedConfig

MAX_STEPS = 1_000_000
SAMPLE_STRIDE = 16
SAMPLE_TRIES = 8
MAX_SEED = 2**63 - 1 - (MAX_STEPS * SAMPLE_STRIDE + SAMPLE_TRIES - 1)


def global_seed(cfg: ResolvedConfig) -> int:
    seeds = cfg.raw.get("seeds", {})
    if not isinstance(seeds, dict):
        raise ValueError("Use a seeds object with an integer global seed.")
    seed = seeds.get("global", cfg.common.get("seed", 0))
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Choose an integer seed between 0 and {MAX_SEED}.")
    return seed


SWITCH = {
    "grpo": ("grpo", "vanilla"),
    "dr_grpo": ("grpo", "dr_grpo"),
    "dapo": ("grpo", "dapo"),
    "gspo": ("grpo", "gspo"),
    "rloo": ("rloo", "vanilla"),
    "reinforce_pp": ("reinforce_plus_plus", "vanilla"),
    "ppo": ("gae", "vanilla"),
}


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    max_steps: int = Field(10, ge=1, le=MAX_STEPS)
    num_generations: int = Field(4, ge=2, le=32)
    max_completion_length: int = Field(8, ge=1, le=256)
    learning_rate: float = Field(1e-5, gt=0, le=1)
    critic_lr: float = Field(1e-4, gt=0, le=1)
    gamma: float = Field(1.0, ge=0, le=1)
    lam: float = Field(0.95, ge=0, le=1)
    clip: float = Field(0.2, gt=0, lt=1)
    clip_high: float = Field(0.28, gt=0, lt=1)
    epochs: int = Field(1, ge=1, le=8)
    checkpoint_every: int = Field(10, ge=1)
    mode: Literal["on_policy_sync", "one_step_off", "async"] = "on_policy_sync"
    max_policy_lag: int = Field(1, ge=0, le=4)
    dynamic_sampling: bool = False
    overlong_penalty: float = Field(0.0, ge=0, le=100)


def pins(method: str) -> dict[str, str]:
    estimator, loss = SWITCH[method]
    return {"adv_estimator": estimator, "loss_mode": loss}


class LagError(ValueError):
    """The submitted rollout mode cannot be admitted or monitored."""


def parse(cfg: ResolvedConfig) -> Settings:  # noqa: PLR0912
    if cfg.algorithm not in SWITCH:
        raise ValueError("Choose an available verl training method.")
    expected = pins(cfg.algorithm)
    if cfg.switch and dict(cfg.switch) != expected:
        raise ValueError("Restore the method's pinned settings.")
    options = dict(cfg.engine)
    for key, value in expected.items():
        if options.pop(key, value) != value:
            raise ValueError("The advantage and loss settings are fixed by the method.")
    for key in ("max_steps", "learning_rate"):
        if key in cfg.common:
            # An explicit engine patch (including rollback) overrides the common fallback.
            options.setdefault(key, cfg.common[key])
    execution = cfg.raw.get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("Use an execution settings object.")
    for key in ("mode", "max_policy_lag"):
        if key in execution:
            if options.get(key, execution[key]) != execution[key]:
                raise ValueError("The two execution settings disagree.")
            options[key] = execution[key]
    settings = Settings.model_validate(options)
    inputs = cfg.raw.get("inputs", {})
    if not isinstance(inputs, dict) or inputs.get("critic_model_version_id") is not None:
        raise ValueError("Remove the separate critic model. CPU PPO trains its own value head.")
    rollout = cfg.raw.get("rollout", {})
    if not isinstance(rollout, dict) or rollout.get("mode", "hf") != "hf":
        raise ValueError("Use Hugging Face rollout for the CPU profile.")
    if settings.mode != "on_policy_sync":
        sync = rollout.get("sync", {})
        if cfg.algorithm != "ppo":
            raise LagError("This method requires zero policy lag. Choose on_policy_sync.")
        if (
            not isinstance(sync, dict)
            or sync.get("mode") == "synchronous"
            or type(sync.get("max_policy_lag")) is not int
            or sync["max_policy_lag"] != 1
            or settings.max_policy_lag != 1
        ):
            raise LagError(
                "For asynchronous PPO set rollout.sync.max_policy_lag and the policy lag to 1."
            )
    if cfg.algorithm != "dapo" and (settings.dynamic_sampling or settings.overlong_penalty):
        raise ValueError("Only DAPO uses dynamic sampling or an overlong penalty.")
    update = cfg.common.get("update", {})
    if not isinstance(update, dict) or update.get("strategy", "full") != "full":
        raise ValueError("The CPU profile updates all weights.")
    if cfg.common.get("precision", "auto") not in ("auto", "fp32"):
        raise ValueError("Choose automatic or full precision for the CPU profile.")
    return settings
