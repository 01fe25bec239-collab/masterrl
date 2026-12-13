"""Score prompt and completion pairs with a pinned reward model."""

from __future__ import annotations

from collections.abc import Callable

from mrl_rewards.builtin._base import Component, schema
from mrl_rewards.types import ComponentSpec, RewardResult, RewardSample, Status, is_finite_number


class LearnedRM(Component):
    """Clip the raw reward before applying the policy's normalization and weights."""

    spec = ComponentSpec(
        name="learned_rm",
        version="1.0.0",
        deterministic=True,
        value_range=(-100, 100),
        description=__doc__ or "",
        param_schema=schema(
            {
                "model_version_id": {
                    "type": "string",
                    "pattern": "^mv_[0-7][0-9A-HJKMNP-TV-Z]{25}$",
                },
                "manifest_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "clip": {"type": "number", "minimum": 1e-6, "maximum": 100, "default": 10},
            },
            ("model_version_id", "manifest_sha256"),
        ),
    )
    predict: Callable[[RewardSample], float] | None = None

    def score_one(self, sample: RewardSample) -> RewardResult:
        """Never turn a failed inference into a numeric score."""
        if self.predict is None:
            return RewardResult.failed(Status.ERROR, "The reward model is not loaded.")
        try:
            value = self.predict(sample)
        except TimeoutError:
            return RewardResult.failed(Status.TIMEOUT, "Reward scoring timed out.")
        except Exception:
            return RewardResult.failed(
                Status.ERROR, "The reward model could not score this answer."
            )
        if not is_finite_number(value):
            return RewardResult.failed(Status.INVALID_OUTPUT, "Expected a finite score.")
        limit = self.p_num("clip", 10)
        return RewardResult.ok(max(-limit, min(limit, value)))
