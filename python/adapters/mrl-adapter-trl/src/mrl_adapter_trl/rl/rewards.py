"""Map TRL completion groups to the pinned platform reward service."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from math import fsum, isfinite
from statistics import correlation, mean, pstdev
from typing import Any

from mrl_adapter_trl.failures import ConfigError
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter.events import Metrics, RolloutBatch, RolloutSample, Samples
from mrl_runtime.errors import MrlError
from mrl_runtime.rewards_client import (
    RewardClient,
    RewardDescription,
    RewardInfraError,
    RewardOutcome,
    Sample,
)
from mrl_runtime.rl import (
    PolicySync,
    RewardComponent,
    RewardInputs,
    RewardStats,
    reward_policy_requirements,
)

REWARD_POLICY_ERROR = "MRL-CAP-383"


def reward_inputs(reward: object) -> RewardInputs:
    """Validate the pinned policy and check its unconditional built-in inputs."""
    if not isinstance(reward, Mapping) or "policy" not in reward:
        return RewardInputs()
    try:
        aggregation, needs = reward_policy_requirements(reward["policy"])
    except MrlError as error:
        raise ConfigError(error.code, error.message) from error
    if aggregation != "platform":
        raise ConfigError(REWARD_POLICY_ERROR, "TRL needs the platform to combine rewards.")
    return needs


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
        emit: Callable[[Metrics | RolloutBatch | RewardStats | Samples], None],
    ) -> None:
        self.client = client
        self.sync = sync
        self.group_size = group_size
        self.max_tokens = max_tokens
        self.emit = emit
        self.allow_samples = False
        self.batch = 0
        self.optimizer_batch_size: int | None = None
        self.components: tuple[RewardComponent, ...] = ()
        self.eos_token_ids: set[int] = set()

    def _component_metrics(
        self, scores: Mapping[str, list[float]], totals: list[float]
    ) -> dict[str, float]:
        """Compare shares and total growth in the same units, even for unscaled weights."""
        if not self.components or scores.keys() != {c.id for c in self.components}:
            return {}
        result: dict[str, float] = {}
        for component in self.components:
            values = scores[component.id]
            if len(values) != len(totals) or not all(map(isfinite, values)):
                return {}
            prefix = f"rl/reward/component/{component.id}"
            average = mean(values)
            result[f"{prefix}/mean"] = average
            result[f"{prefix}/primary"] = float(component.primary)
            result[f"{prefix}/weight_share"] = component.weight_share
        # Check the raw RPC totals against P29's weighted_sum before attributing growth.
        try:
            for i, total in enumerate(totals):
                if fsum(c.weight * scores[c.id][i] for c in self.components) != total:
                    return {}
            normalized = mean(totals) / sum(c.weight for c in self.components)
        except (OverflowError, ValueError):
            return {}
        if not isfinite(normalized):
            return {}
        result["rl/reward/normalized_mean"] = normalized
        return result

    def score(
        self,
        prompts: list[Any],
        completions: list[Any],
        completion_ids: list[list[int]],
        trainer_state: Any,
        reference: list[Any],
        **columns: Any,
    ) -> list[float]:
        """Score only completions admitted under the active policy."""
        version = self.sync.active
        if version is None:
            raise RuntimeError("No verified policy is active for rewards.")
        self.batch += 1
        step = trainer_state.global_step
        verifier_tests = columns.get("verifier_tests")
        messages = columns.get("mrl_messages")
        samples = [
            Sample(
                _text(prompt),
                _text(completion),
                group_id=f"{self.batch}:{i // self.group_size}",
                reference={
                    **(target if isinstance(target, dict) else {"answer": target}),
                    "verifier": {"tests": verifier_tests[i]},
                }
                if verifier_tests and verifier_tests[i]
                else target,
                completion_token_count=len(tokens),
                finish_reason="length"
                if len(tokens) >= self.max_tokens and tokens[-1] not in self.eos_token_ids
                else "stop",
                episode={"mrl_messages": messages[i]} if messages and messages[i] else None,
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
        zero_groups = sum(min(g) == max(g) for g in accepted)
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
                    zero_variance_frac=zero_groups / max(1, len(accepted)),
                    failures_by_status=dict(failures),
                    groups_dropped=len(masked),
                )
            )
        )
        # Count each failed sample once, including fallback scores. A rejected
        # batch still supplies a failure rate, but no optimizer reward statistics.
        if (
            samples
            and len(samples) == self.optimizer_batch_size
            and not len(samples) % self.group_size
        ):
            readings = {"rl/reward/failure_rate": failures.total() / len(samples)}
            if not masked and all(map(isfinite, values)):
                readings["rl/reward/mean"] = mean(values)
                readings["rl/reward/frac_zero_std_groups"] = zero_groups / len(accepted)
                if not failures and all(o.resolution == "SCORED" for o in outcomes):
                    readings.update(self._component_metrics(components, values))
                lengths = [s.completion_token_count for s in samples]
                if len(set(values)) > 1 and len(set(lengths)) > 1:
                    readings["rl/completion/reward_length_spearman"] = correlation(
                        values, lengths, method="ranked"
                    )
            self.emit(Metrics(step, readings))
        # TRL's fixed batch cannot remove a masked group from the loss.
        if masked:
            raise ConfigError(
                REWARD_POLICY_ERROR,
                "The reward policy masked a completion group. "
                "Use a published reward with a fallback score.",
            )
        self._emit_samples(step, samples, outcomes, values, version)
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

    def _emit_samples(
        self,
        step: int,
        samples: list[Sample],
        outcomes: list[RewardOutcome],
        values: list[float],
        version: int,
    ) -> None:
        if not self.allow_samples:
            return
        # Keep complete groups together in one P22 batch for feedback rounds.
        archived = tuple(
            RolloutSample(
                sample_id=f"{self.batch}:{i}",
                prompt=sample.prompt,
                completion=sample.completion,
                group_id=sample.group_id,
                reward_total=values[i],
                reward_components={
                    name: value
                    for name, value in outcomes[i].components.items()
                    if value is not None
                },
                truncated=sample.finish_reason == "length",
                completion_tokens=sample.completion_token_count,
                policy_version=version,
            )
            for i, sample in enumerate(samples[: (128 // self.group_size) * self.group_size])
        )
        self.emit(Samples(step, archived))
