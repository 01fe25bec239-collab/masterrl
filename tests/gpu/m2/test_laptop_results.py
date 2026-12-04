"""M2 acceptance checks for the owner-operated laptop sessions.

Set MRL_M2_GPU_RESULTS to the JSON results bundle described in README.md.
"""

import json
import math
import os
from pathlib import Path
from statistics import mean

import pytest

from mrl_runtime.evals.stats import bootstrap


@pytest.fixture(scope="module")
def results():
    path = os.environ.get("MRL_M2_GPU_RESULTS")
    if not path:
        pytest.skip("Run the laptop workload and set MRL_M2_GPU_RESULTS.")
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["colocate", "server"])
def test_rl3_change_in_reward_and_held_out_success(results, mode):
    report = results["behavior"][mode]
    runs = report["runs"]
    assert len({run["seed"] for run in runs}) >= 3
    assert report["min_gain"] > 0
    for metric in ("rewards", "held_out"):
        gains = []
        for run in runs:
            before, after = run[metric]["before"], run[metric]["after"]
            assert len(before) == len(after) >= 20
            assert 0 < run["steps"] <= report["max_steps"]
            gains.append(mean(b - a for a, b in zip(before, after, strict=True)))
        interval = bootstrap(gains, 2000, seed=100)
        assert interval is not None
        print(
            f"{mode} {metric}: gain {interval.mean:.4g}, "
            f"95% CI [{interval.lo:.4g}, {interval.hi:.4g}]"
        )
        assert interval.mean >= report["min_gain"]
        assert interval.lo > 0


def test_rl4_constant_and_shuffled_rewards(results):
    report = results["null"]
    assert 0 < report["max_kl"] <= 0.05
    assert 0 < report["max_abs_gain"] <= 0.1
    for case in ("constant", "shuffled"):
        run = report[case]
        assert len(run["rewards"]["before"]) == len(run["rewards"]["after"]) >= 20
        mean_gain = mean(run["rewards"]["after"]) - mean(run["rewards"]["before"])
        assert abs(mean_gain) <= report["max_abs_gain"]
        assert 0 <= run["held_out_kl"] <= report["max_kl"]


VERIFIED = {
    "POLICY_VERSION_STATE_ACTIVE",
    "POLICY_VERSION_STATE_SUPERSEDED",
    "POLICY_VERSION_STATE_ORPHANED",
}


def verify_history(report):
    versions = report["policy_versions"]
    batches = report["rollout_batches"]
    assert len(versions) >= 2
    assert batches
    attempts = {attempt["id"]: attempt for attempt in report["attempts"]}
    known = {item["summary"]["policy_version"]: item for item in versions}
    assert len(known) == len(versions)
    for batch in batches:
        entry = batch["summary"]
        low, high = entry["policy_version_min"], entry["policy_version_max"]
        assert low == high
        sampled = known[low]
        assert sampled["attempt_id"] == batch["attempt_id"]
        assert batch["attempt_id"] in attempts
        proof = sampled["summary"]
        assert proof["state"] in VERIFIED
        assert proof["acked_workers"] >= 1
        assert math.isfinite(proof["probe_delta"])
        assert 0 <= proof["probe_delta"] <= 0.05
        assert entry["lag_histogram"] == {"0": entry["n_samples"]}
    assert report["invariants"] == []
    return known


@pytest.mark.parametrize("mode", ["colocate", "server"])
def test_weight_sync(results, mode):
    verify_history(results["sync"][mode])


def test_rl5_resume_uses_the_committed_parent(results):
    report = results["resume"]
    history = verify_history(report)
    manifest = report["resume_manifest"]
    committed = next(row for row in report["checkpoints"] if row["id"] == manifest["checkpoint_id"])
    assert committed["run_id"] == report["run_id"]
    assert committed["state"] == "COMMITTED"
    assert committed["step"] == manifest["step"]
    parent = history[manifest["policy_version"]]
    assert parent["attempt_id"] == committed["attempt_id"]
    assert parent["summary"]["trainer_step"] == committed["step"]
    source, resumed = sorted(report["attempts"], key=lambda attempt: attempt["attempt_no"])[-2:]
    assert source["id"] == committed["attempt_id"]
    first = next(
        item["summary"]
        for _, item in sorted(history.items())
        if item["attempt_id"] == resumed["id"]
        and item["summary"]["state"] in VERIFIED
        and item["summary"]["acked_workers"] > 0
    )
    assert first["parent_policy_version"] == manifest["policy_version"]
    assert first["policy_version"] > max(
        version for version, item in history.items() if item["attempt_id"] == source["id"]
    )
    assert first["trainer_step"] == committed["step"]
    assert resumed["state"] == "EXITED_OK"
    assert resumed["last_step"] > committed["step"]


@pytest.mark.parametrize("fault", ["kill_rollout", "unplug_ethernet"])
def test_rl6_no_unverified_rollouts_after_a_transfer_fault(results, fault):
    report = results["faults"][fault]
    history = verify_history(report)
    observation = report["transfer_observation"]
    assert observation["run_id"] == report["run_id"]
    assert observation["observed_at"]
    assert observation["summary"]["state"] == "POLICY_VERSION_STATE_TRANSFERRING"
    interrupted = observation["summary"]["policy_version"]
    interrupted_row = history[interrupted]
    assert interrupted_row["id"] == observation["id"]
    assert interrupted_row["attempt_id"] == observation["attempt_id"]
    assert interrupted_row["summary"]["state"] in {
        "POLICY_VERSION_STATE_ABORTED",
        "POLICY_VERSION_STATE_ORPHANED",
    }
    assert all(b["summary"]["policy_version_max"] != interrupted for b in report["rollout_batches"])
    latest = max(report["attempts"], key=lambda attempt: attempt["attempt_no"])
    if latest["state"] == "EXITED_OK":
        assert any(
            b["attempt_id"] == latest["id"] and b["summary"]["policy_version_min"] > interrupted
            for b in report["rollout_batches"]
        )
    else:
        assert latest["state"] in {"EXITED_ERROR", "LOST"}
        assert latest["failure_class"] in {"ENGINE_ERROR", "HARDWARE", "NODE_LOST"}
        assert latest["failure_sub_code"]
