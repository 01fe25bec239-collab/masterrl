"""Policy synchronization and on-policy rollout admission."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Protocol, cast

from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter.events import Metrics
from mrl_runtime.adapter.events import PolicyVersion as PolicyVersion
from mrl_runtime.adapter.events import RewardStats as RewardStats
from mrl_runtime.adapter.manifest import DeclaredMetric
from mrl_runtime.errors import MrlError

if TYPE_CHECKING:
    from mrl_rewards.policy.model import Policy

SYNC_ERROR = "MRL-INTERNAL-382"
PROBE_TOLERANCE_NATS = 0.05


@dataclass(frozen=True)
class RewardComponent:
    """A component with a fixed share of the pinned weighted sum."""

    id: str
    primary: bool
    weight: float
    weight_share: float


def _components(policy: "Policy") -> tuple[RewardComponent, ...]:
    # The RPC reports raw component values. Nonlinear transformations and
    # changing weights cannot be attributed from differences of those means.
    if (
        policy.where != "platform"
        or policy.aggregation != "weighted_sum"
        or policy.per_component != "none"
        or policy.final != "none"
        or policy.clipping
        or policy.shaping
        or policy.gates
        or len(policy.components) < 2
        or sum(c.primary for c in policy.components) != 1
        or any(
            c.when is not None
            or c.weight < 0
            or len(f"rl/reward/component/{c.id}/weight_share") > 200
            for c in policy.components
        )
    ):
        return ()
    total = sum(c.weight for c in policy.components)
    if not math.isfinite(total) or total <= 0:
        return ()
    return tuple(
        RewardComponent(c.id, c.primary, c.weight, c.weight / total) for c in policy.components
    )


def expand_reward_metrics(
    metrics: tuple[DeclaredMetric, ...], reward: object
) -> tuple[DeclaredMetric, ...]:
    """Expand only the declared component templates for this launch's pinned policy."""
    prefix = "rl/reward/component/<id>/"
    if not any(m.name.startswith(prefix) for m in metrics):
        return metrics
    raw_ids: tuple[str, ...] = ()
    attributed: tuple[str, ...] = ()
    if isinstance(reward, Mapping) and "policy" in reward:
        policy = cast("Mapping[str, object]", reward)["policy"]
        _, inputs = reward_policy_requirements(policy)
        # The validated policy pins every raw score. Only fixed sums with a
        # primary also support attribution of a change in the total reward.
        document = cast("dict[str, dict[str, list[dict[str, str]]]]", policy)
        raw_ids = tuple(c["id"] for c in document["spec"]["components"])
        attributed = tuple(c.id for c in inputs.components)
    expanded: list[DeclaredMetric] = []
    for metric in metrics:
        if metric.name.startswith(prefix):
            ids = raw_ids if metric.name in (prefix + "mean", prefix + "std") else attributed
            expanded.extend(replace(metric, name=metric.name.replace("<id>", i)) for i in ids)
        else:
            expanded.append(metric)
    return tuple(expanded)


@dataclass(frozen=True)
class RewardInputs:
    """Required fields and the contracts for inputs a conditional reward can also use."""

    required: frozenset[str] = frozenset()
    languages: frozenset[str] = frozenset()
    max_tests_chars: int | None = None
    components: tuple[RewardComponent, ...] = ()


def reward_policy_requirements(document: object) -> tuple[str, RewardInputs]:
    """Return the aggregation location and input contracts of a pinned policy."""
    # The standalone SFT worker can load the TRL entry point without reward tooling.
    from mrl_rewards.code import full_registry  # noqa: PLC0415
    from mrl_rewards.code.components import MAX_TESTS_CHARS  # noqa: PLC0415
    from mrl_rewards.policy.model import load_policy  # noqa: PLC0415
    from mrl_rewards.types import JSONValue, RewardError  # noqa: PLC0415

    registry = full_registry()
    try:
        policy = load_policy(cast("JSONValue", document))
        required: set[str] = set()
        languages: frozenset[str] = frozenset()
        max_tests_chars = None
        for component in policy.components:
            if not component.use.startswith("builtin/"):
                continue
            spec = registry.resolve(component.use).spec
            needs = spec.needs
            if spec.name == "code.unit_tests":
                max_tests_chars = MAX_TESTS_CHARS
                needs = ("verifier.tests",)
            elif spec.name == "lang.match":
                if component.params.get("expected"):
                    continue
                properties = cast(
                    "dict[str, dict[str, list[str]]]", spec.param_schema["properties"]
                )
                languages = frozenset(properties["expected"]["enum"])
                needs = ("lang",)
            elif spec.name == "text.contains":
                if component.params.get("texts"):
                    continue
                needs = ("reference",)
            if component.when is None:
                required.update(needs)
    except RewardError as error:
        raise MrlError(error.code, error.message) from error
    return policy.where, RewardInputs(
        frozenset(required), languages, max_tests_chars, _components(policy)
    )


class SyncError(RuntimeError):
    """The rollout peer could not prove which policy it was serving."""


class SyncTimeoutError(SyncError):
    """A stalled native operation may still be running. Stop the attempt before retrying."""


class RolloutPeer(Protocol):
    """A rollout backend's native transfer and independent read-back operations."""

    def transfer(self, label: str) -> None:
        """Transfer weights, then commit the label at the receiver."""
        ...

    def label(self) -> str:
        """Read the committed label from the receiver."""
        ...

    def score(self, tokens: Sequence[int]) -> Sequence[float]:
        """Score known tokens using the receiver's live weights."""
        ...


class PolicySync:
    """Synchronous promotion. Generation stays blocked until transfer and probe agree."""

    def __init__(
        self,
        run: str,
        next_version: int,
        parent: int | None,
        emit: Callable[[PolicyVersion], None],
        *,
        last_version: int = 2**63 - 1,
    ) -> None:
        self.run = run
        self.next_version = next_version
        self.last_version = last_version
        self.parent = parent
        self.active: int | None = None
        self.emit_metrics: Callable[[Metrics], None] | None = None
        self._last_active: pb.PolicyVersionEvent | None = None
        self.emit = emit

    @property
    def label(self) -> str:
        """The label rollouts must carry before their tokens can reach training."""
        if self.active is None:
            raise SyncError("There is no verified rollout policy.")
        return f"{self.run}:{self.active}"

    def synchronize(
        self,
        peer: RolloutPeer,
        step: int,
        fingerprint: str,
        tokens: Sequence[int],
        expected: Sequence[float],
    ) -> int:
        """Retry once with a fresh version after a transfer or verification failure."""
        self.active = None
        if (
            len(tokens) < 2
            or len(expected) != len(tokens) - 1
            or not all(math.isfinite(value) for value in expected)
        ):
            raise SyncError("The trainer returned an invalid log-probability probe.")

        def emit(
            number: int, state: pb.PolicyVersionState, **fields: object
        ) -> pb.PolicyVersionEvent:
            event = pb.PolicyVersionEvent(
                policy_version=number,
                parent_policy_version=self.parent or 0,
                trainer_step=step,
                optimizer_updates=step,
                fingerprint=fingerprint,
                state=state,
            )
            event.time.GetCurrentTime()
            for key, value in fields.items():
                setattr(event, key, value)
            self.emit(PolicyVersion(event))
            return event

        for _ in range(2):
            version = self.next_version
            if not 0 <= version <= self.last_version:
                raise SyncError("The rollout exhausted its policy version numbers.")
            self.next_version += 1
            label = f"{self.run}:{version}"
            emit(version, pb.POLICY_VERSION_STATE_PROPOSED)
            emit(version, pb.POLICY_VERSION_STATE_TRANSFERRING)
            start = monotonic()
            try:
                peer.transfer(label)
                if peer.label() != label:
                    raise SyncError("The rollout reported a different policy label.")
                actual = peer.score(tokens)
                if len(actual) != len(expected) or not all(
                    type(v) in (float, int) and math.isfinite(v) for v in actual
                ):
                    raise SyncError("The rollout returned an invalid log-probability probe.")
                errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
                delta = max(errors)
                if delta > PROBE_TOLERANCE_NATS:
                    raise SyncError("The rollout log-probabilities differ from the trainer's.")
                if peer.label() != label:
                    raise SyncError("The rollout changed its policy label during verification.")
            except SyncError as error:
                emit(version, pb.POLICY_VERSION_STATE_ABORTED, abort_reason=str(error))
                if isinstance(error, SyncTimeoutError):
                    raise
                continue
            proof = {
                "acked_workers": 1,
                "transfer_ms": int((monotonic() - start) * 1000),
                "probe_delta": delta,
            }
            emit(version, pb.POLICY_VERSION_STATE_ACKED, **proof)
            prior = self._last_active
            self._last_active = emit(version, pb.POLICY_VERSION_STATE_ACTIVE, **proof)
            if prior is not None:
                superseded = pb.PolicyVersionEvent()
                superseded.CopyFrom(prior)
                superseded.state = pb.POLICY_VERSION_STATE_SUPERSEDED
                self.emit(PolicyVersion(superseded))
            self._report_probe(version, step, errors)
            self.active = self.parent = version
            return version
        raise SyncError("The rollout could not verify the new policy weights after two transfers.")

    def _report_probe(self, version: int, step: int, errors: Sequence[float]) -> None:
        # Keep the proof's maximum unchanged. Calibrate the mean only on a
        # verified version zero, never on a retry or a resumed policy.
        if self.emit_metrics is None:
            return
        mean_error = math.fsum(errors) / len(errors)
        values = {"rl/sampling/probe_logp_diff_mean": mean_error}
        if version == 0 and step == 0:
            values["rl/sampling/probe_logp_diff_mean_v0"] = mean_error
        self.emit_metrics(Metrics(step, values))

    def count_stale(self, labels: Sequence[str], max_lag: int = 0) -> int:
        """Count samples outside the version window, including invalid and future labels."""
        if self.active is None:
            raise SyncError("There is no verified rollout policy.")
        prefix = self.run + ":"
        count = 0
        for value in labels:
            number = value.removeprefix(prefix)
            if (
                not value.startswith(prefix)
                or not number.isascii()
                or not number.isdecimal()
                or len(number) > 19
            ):
                count += 1
                continue
            version = int(number)
            count += str(version) != number or not self.active - max_lag <= version <= self.active
        return count
