"""Map TRL completion groups to the pinned platform reward service."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from statistics import mean, pstdev
from typing import Any, cast

from mrl_adapter_trl.failures import ConfigError
from mrl_rewards.policy.model import load_policy
from mrl_rewards.registry import builtin_registry
from mrl_rewards.types import JSONValue, RewardError
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter.events import RolloutBatch
from mrl_runtime.rewards_client import (
    RewardClient,
    RewardDescription,
    RewardInfraError,
    Sample,
)
from mrl_runtime.rl import PolicySync, RewardStats

REWARD_POLICY_ERROR = "MRL-CAP-383"


def reward_needs_reference(reward: object) -> bool:
    """Validate the pinned policy and check its unconditional built-in inputs."""
    if not isinstance(reward, Mapping) or "policy" not in reward:
        return False
    registry = builtin_registry()
    try:
        policy = load_policy(cast("JSONValue", reward["policy"]))
        if policy.where != "platform":
            raise ConfigError(REWARD_POLICY_ERROR, "TRL needs the platform to combine rewards.")
        return any(
            "reference" in registry.resolve(component.use).spec.needs
            for component in policy.components
            if component.when is None and component.use.startswith("builtin/")
        )
    except RewardError as error:
        raise ConfigError(error.code, error.message) from error


class TrainingRewardClient(RewardClient):
    """Wait through the agent's restart budget before failing a reward description."""

    def __init__(self, socket: str, **kwargs: Any) -> None:
        # Four 60-second startup windows plus 1 + 2 + 4 seconds of backoff.
        kwargs.setdefault("health_wait_s", 260.0)
        super().__init__(socket, **kwargs)

    def describe(self) -> RewardDescription:
        """Recheck the pinned reward after the service becomes healthy again."""
        try:
            return super().describe()
        except RewardInfraError:
            self._wait_healthy()
            return super().describe()


def _text(message: Any) -> str:
    if isinstance(message, str):
        return message
    return "\n".join(m["content"] for m in message)


class Rewards:
    """One RewardClient request stream per trainer, with metrics for every batch."""

    def __init__(
        self,
        client: RewardClient,
        sync: PolicySync,
        group_size: int,
        max_tokens: int,
        emit: Callable[[RolloutBatch | RewardStats], None],
    ) -> None:
        self.client = client
        self.sync = sync
        self.group_size = group_size
        self.max_tokens = max_tokens
        self.emit = emit
        self.batch = 0

    def score(
        self,
        prompts: list[Any],
        completions: list[Any],
        completion_ids: list[list[int]],
        trainer_state: Any,
        reference: list[Any],
        **_kwargs: Any,
    ) -> list[float]:
        """Score only completions admitted under the active policy."""
        version = self.sync.active
        if version is None:
            raise RuntimeError("No verified policy is active for rewards.")
        self.batch += 1
        step = trainer_state.global_step
        samples = [
            Sample(
                _text(prompt),
                _text(completion),
                group_id=f"{self.batch}:{i // self.group_size}",
                reference=target,
                completion_token_count=len(tokens),
                finish_reason="length" if len(tokens) >= self.max_tokens else "stop",
                policy_version=version,
            )
            for i, (prompt, completion, tokens, target) in enumerate(
                zip(prompts, completions, completion_ids, reference, strict=True)
            )
        ]
        outcomes = self.client.score(samples, trainer_step=step)
        groups: dict[str, list[float]] = defaultdict(list)
        masked = set()
        failures: Counter[str] = Counter()
        components: dict[str, list[float]] = defaultdict(list)
        for sample, outcome in zip(samples, outcomes, strict=True):
            if outcome.value is None:
                masked.add(sample.group_id)
            else:
                groups[sample.group_id].append(outcome.value)
            if outcome.failed:
                failures[outcome.worst_status] += 1
            for key, value in outcome.components.items():
                if value is not None:
                    components[key].append(value)
        accepted = [values for key, values in groups.items() if key not in masked]
        values = [value for group in accepted for value in group]
        self.emit(
            RewardStats(
                pb.RewardBatchStats(
                    batch_no=self.batch,
                    reward_version_id=self.client.version,
                    mean=mean(values) if values else 0.0,
                    std=pstdev(values) if values else 0.0,
                    min=min(values, default=0.0),
                    max=max(values, default=0.0),
                    component_means={key: mean(items) for key, items in components.items()},
                    zero_variance_frac=sum(min(g) == max(g) for g in accepted)
                    / max(1, len(accepted)),
                    failures_by_status=dict(failures),
                    groups_dropped=len(masked),
                )
            )
        )
        # TRL's fixed batch cannot remove a masked group from the loss.
        if masked:
            raise ConfigError(
                REWARD_POLICY_ERROR,
                "The reward policy masked a completion group. "
                "Use a published reward with a fallback score.",
            )
        self.emit(
            RolloutBatch(
                pb.RolloutBatchSummary(
                    batch_no=self.batch,
                    trainer_step=step,
                    policy_version_min=version,
                    policy_version_max=version,
                    lag_histogram={0: len(samples)},
                    n_prompts=len(groups),
                    n_samples=len(samples),
                    tokens_generated=sum(s.completion_token_count for s in samples),
                    truncated_frac=sum(s.finish_reason == "length" for s in samples) / len(samples),
                    reward_version_id=self.client.version,
                )
            )
        )
        return values
