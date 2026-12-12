"""Fault injection for the native-transfer verification boundary."""

import pytest

from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.rl import PolicySync, SyncError


class Peer:
    """A receiver that can lose a transfer, retain its old weights, or replay a label."""

    def __init__(self, faults):
        self.faults = iter(faults)
        self.current = "run:0"
        self.values = [-9.0]

    def transfer(self, label):
        fault = next(self.faults, "")
        if fault == "killed":
            raise SyncError("The rollout process stopped.")
        if fault != "replayed":
            self.current = label
        if fault != "dropped":
            self.values = [-1.0]

    def label(self):
        return self.current

    def score(self, tokens):
        return self.values


@pytest.mark.parametrize("fault", ["dropped", "replayed", "killed"])
def test_transfer_retry_has_fresh_label(fault):
    events = []
    sync = PolicySync("run", 1, 0, events.append)
    assert sync.synchronize(Peer([fault]), 4, "fp", [0, 1], [-1]) == 2
    assert [
        e.message.policy_version
        for e in events
        if e.message.state == pb.POLICY_VERSION_STATE_ABORTED
    ] == [1]
    assert [
        e.message.policy_version
        for e in events
        if e.message.state == pb.POLICY_VERSION_STATE_ACTIVE
    ] == [2]
    assert sync.count_stale(["run:0", "run:1", "run:2", "other:2", "run:3"]) == 4


def test_reordered_duplicate_labels_never_promote():
    events = []
    sync = PolicySync("run", 1, 0, events.append)
    with pytest.raises(SyncError, match="after two transfers"):
        sync.synchronize(Peer(["replayed", "replayed"]), 4, "fp", [0, 1], [-1])
    with pytest.raises(SyncError, match="no verified"):
        sync.count_stale(["run:0"])
    assert all(e.message.state != pb.POLICY_VERSION_STATE_ACTIVE for e in events)


def test_resume_parent_is_the_committed_version():
    events = []
    sync = PolicySync("run", 48, 40, events.append)
    assert sync.synchronize(Peer([]), 12, "fp", [0, 1], [-1]) == 48
    assert all(e.message.parent_policy_version == 40 for e in events)


def test_verified_probe_mean_is_distinct_from_the_maximum_and_excludes_failures():
    class Uneven(Peer):
        def score(self, tokens):
            return [-1.0, -2.04]

    events = []
    metrics = []
    sync = PolicySync("run", 0, None, events.append)
    sync.emit_metrics = metrics.append
    assert sync.synchronize(Uneven([]), 0, "fp", [0, 1, 2], [-1, -2]) == 0
    (reading,) = metrics
    assert reading.values["rl/sampling/probe_logp_diff_mean_v0"] == pytest.approx(0.02)
    assert events[-1].message.probe_delta == pytest.approx(0.04)
    with pytest.raises(SyncError):
        sync.synchronize(Peer(["dropped", "dropped"]), 1, "fp", [0, 1], [-1])
    assert metrics == [reading]
