"""Policy synchronization and on-policy rollout admission."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb

SYNC_ERROR = "MRL-INTERNAL-382"
PROBE_TOLERANCE_NATS = 0.05


class SyncError(RuntimeError):
    """The rollout peer could not prove which policy it was serving."""


class RolloutPeer(Protocol):
    """A rollout backend's native transfer and independent read-back operations."""

    def transfer(self, label: str) -> None:
        """Transfer weights, then commit the label at the receiver."""

    def label(self) -> str:
        """Read the committed label from the receiver."""

    def score(self, tokens: Sequence[int]) -> Sequence[float]:
        """Score known tokens using the receiver's live weights."""


@dataclass(frozen=True)
class PolicyVersion:
    """Adapter event carrying the existing worker CONTROL payload."""

    message: pb.PolicyVersionEvent


@dataclass(frozen=True)
class RewardStats:
    """Adapter event carrying the existing worker METRICS payload."""

    message: pb.RewardBatchStats


class PolicySync:
    """Synchronous promotion. Generation stays blocked until transfer and probe agree."""

    def __init__(
        self,
        run: str,
        next_version: int,
        parent: int | None,
        emit: Callable[[PolicyVersion], None],
    ) -> None:
        self.run = run
        self.next_version = next_version
        self.parent = parent
        self.active: int | None = None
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
        for _ in range(2):
            version = self.next_version
            self.next_version += 1
            label = f"{self.run}:{version}"

            def emit(
                state: pb.PolicyVersionState, *, number: int = version, **fields: object
            ) -> None:
                event = pb.PolicyVersionEvent(
                    policy_version=number,
                    parent_policy_version=self.parent or 0,
                    trainer_step=step,
                    optimizer_updates=step,
                    fingerprint=fingerprint,
                    state=state,
                )
                for key, value in fields.items():
                    setattr(event, key, value)
                self.emit(PolicyVersion(event))

            emit(pb.POLICY_VERSION_STATE_PROPOSED)
            emit(pb.POLICY_VERSION_STATE_TRANSFERRING)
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
                delta = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
                if delta > PROBE_TOLERANCE_NATS:
                    raise SyncError("The rollout log-probabilities differ from the trainer's.")
            except SyncError as error:
                emit(pb.POLICY_VERSION_STATE_ABORTED, abort_reason=str(error))
                continue
            proof = {
                "acked_workers": 1,
                "transfer_ms": int((monotonic() - start) * 1000),
                "probe_delta": delta,
            }
            emit(pb.POLICY_VERSION_STATE_ACKED, **proof)
            emit(pb.POLICY_VERSION_STATE_ACTIVE, **proof)
            self.active = self.parent = version
            return version
        raise SyncError("The rollout could not verify the new policy weights after two transfers.")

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
