"""Tiny TRL jobs with the real reward RPC and an independently scored mock rollout."""

# pyright: reportMissingImports=false

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mrl_adapter_trl")
import torch

from mrl_adapter_trl.common import Device
from mrl_adapter_trl.failures import ConfigError
from mrl_adapter_trl.rl import TrlEngine, installed_manifest
from mrl_adapter_trl.rl import config as rl_config
from mrl_adapter_trl.rl.config import METHODS, parse, schema
from mrl_rewards.exec.testkit import start_local
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter import Allocation, CheckpointReady, JobContext, Metrics, ResolvedConfig
from mrl_runtime.adapter.events import RolloutBatch
from mrl_runtime.harness.worker import Harness, HarnessOptions
from mrl_runtime.rl import PolicyVersion, RewardStats
from mrl_runtime.testkit.agent import AgentScript, FakeAgent

from .mock_rollout import MockRollout

FIXTURES = Path(os.environ.get("MRL_M2_FIXTURES", Path(__file__).parents[2] / "fixtures"))
MODEL = FIXTURES / "models/.cache/tiny-llama"
POLICY = {
    "apiVersion": "mrl.dev/reward/v1",
    "kind": "RewardPolicy",
    "metadata": {"name": "math", "signal": "scalar.sequence"},
    "spec": {
        "components": [{"id": "correct", "use": "builtin/math.verify@1", "weight": 1.0}],
        "aggregation": {"method": "weighted_sum", "where": "platform"},
        "failure": {
            "on_timeout": {"action": "mask"},
            "on_error": {"action": "mask"},
            "max_failure_rate": 1.0,
        },
        "tests": "tests.yaml",
    },
}


class CpuEngine(TrlEngine):
    def _peer(self, trainer, use_vllm, url):
        return MockRollout(trainer)


@pytest.fixture
def reward(tmp_path, monkeypatch):
    bundle = tmp_path / "reward"
    bundle.mkdir()
    (bundle / "policy.json").write_text(json.dumps(POLICY), encoding="utf-8")
    version = "rwdv_00000000000000000000000001"
    monkeypatch.setenv("MRL_WORKER_NONCE", "m2-local-test")
    with tempfile.TemporaryDirectory(prefix="m2-", dir="/tmp") as short:
        socket = str(Path(short) / "r.sock")
        service = start_local(
            bundle,
            address=f"unix:{socket}",
            nonce="m2-local-test",
            reward_version_id=version,
            allow_user_code=False,
        )
        pin = {"version_id": version, "exec_sha256": service.bundle.content_sha256}
        try:
            yield socket, pin
        finally:
            service.close()


def config(method, steps, **raw):
    return ResolvedConfig(
        method,
        {"seed": 173},
        {
            "max_steps": steps,
            "num_generations": 2,
            "per_device_train_batch_size": 2,
            "max_completion_length": 4,
        },
        {},
        raw,
    )


@pytest.mark.parametrize("method", METHODS)
def test_method_schema_and_pins(method):
    manifest = installed_manifest()
    row = next(row for row in manifest.raw["spec"]["algorithms"] if row["id"] == method)
    form = Path(rl_config.__file__).parent
    assert row["switch"] == METHODS[method]
    assert json.loads((form / f"{method}.schema.json").read_text()) == schema(method)
    assert parse(config(method, 2))[1].loss_type == row["switch"]["loss_type"]
    assert row["fidelity"] == {"dapo": "partial", "reinforce_pp": "approximation"}.get(
        method, "full"
    )


def run(tmp, cfg, reward, train, *, resume=None, pause=False) -> list[Any]:  # noqa: PLR0913
    tmp.mkdir()
    ctx = JobContext(
        attempt_id=f"attempt-{tmp.name}",
        run_id="m2",
        role_id="trainer",
        primary=True,
        config=cfg,
        staged_paths={"model": MODEL, "train": train},
        resume_from=resume,
        allocation=Allocation(),
        staging_dir=tmp,
        work_dir=tmp,
        scratch_dir=tmp,
        dry_run=False,
        smoke_steps=0,
        reward_socket=reward[0],
        logger=logging.getLogger("m2"),
    )
    engine = CpuEngine()
    try:
        assert (
            engine.prepare(ctx).effective_config["engine"]["loss_type"]
            == METHODS[cfg.algorithm]["loss_type"]
        )
        if pause:
            engine.request_pause()
        return list(engine.run(ctx))
    finally:
        engine.cleanup(ctx)


def assert_train(events, expected_versions):
    active = [
        e.message
        for e in events
        if isinstance(e, PolicyVersion) and e.message.state == pb.POLICY_VERSION_STATE_ACTIVE
    ]
    assert [e.policy_version for e in active] == expected_versions
    assert all(e.acked_workers == 1 and e.probe_delta <= 0.05 for e in active)
    rollouts = [e.summary for e in events if isinstance(e, RolloutBatch)]
    assert rollouts
    assert all(dict(e.lag_histogram) == {0: e.n_samples} for e in rollouts)
    assert all(e.policy_version_min == e.policy_version_max in expected_versions for e in rollouts)
    rewards = [e.message for e in events if isinstance(e, RewardStats)]
    assert len(rewards) == len(rollouts)
    assert all(not e.failures_by_status for e in rewards)
    return next(e for e in events if isinstance(e, CheckpointReady) and e.is_final)


@pytest.fixture
def train(tmp_path, monkeypatch):
    if not MODEL.is_dir() and not os.environ.get("MRL_TEST_TRL_FIXTURES_REQUIRED"):
        pytest.skip("tiny model fixture has not been generated")
    monkeypatch.setattr("mrl_adapter_trl.rl.detect_device", lambda: Device("cpu", "CPU", False))
    torch.set_num_threads(1)
    data = tmp_path / "train.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"prompt": f"Question {i}: one plus one is", "reference": "2"})
            for i in range(8)
        )
        + "\n",
        encoding="utf-8",
    )
    return data


@pytest.mark.parametrize("method", METHODS)
def test_real_trl_trains_and_verifies(method, tmp_path, reward, train):
    events = run(tmp_path / "start", config(method, 1, reward=reward[1]), reward, train)
    checkpoint = assert_train(events, [0, 1])
    assert checkpoint.policy_version == 1


def test_resume_continues_after_committed_policy(tmp_path, reward, train):
    first = run(tmp_path / "start", config("grpo", 1, reward=reward[1]), reward, train)
    checkpoint = assert_train(first, [0, 1])
    (checkpoint.path / "checkpoint-manifest.json").write_text(
        json.dumps({"format": "hf-trainer-v1", "step": 1, "policy_version": 1}), encoding="utf-8"
    )
    raw = {"reward": reward[1], "policy_version_base": 8, "parent_policy_version": 1}
    second = run(
        tmp_path / "resume", config("grpo", 2, **raw), reward, train, resume=checkpoint.path
    )
    assert assert_train(second, [8, 9]).step == 2
    first_version = next(e for e in second if isinstance(e, PolicyVersion))
    assert isinstance(first_version, PolicyVersion)
    assert first_version.message.parent_policy_version == 1
    with pytest.raises(ConfigError, match="MRL-CAP-380"):
        run(
            tmp_path / "changed", config("dr_grpo", 2, **raw), reward, train, resume=checkpoint.path
        )


class RewardAgent(FakeAgent):
    """Use the same Prepare and commit exchange as a real agent."""

    def __init__(self, script, socket):
        super().__init__(script)
        self.reward_socket = socket

    def _prepare_msg(self):
        message = super()._prepare_msg()
        message.prepare.reward_socket = self.reward_socket
        return message


def test_cpu_prepare_estimates_a_colocated_nvidia_target(tmp_path, reward, train):
    async def probe():
        cfg = config("grpo", 1)
        spec = {
            "algorithm": cfg.algorithm,
            "common": dict(cfg.common),
            "engine": dict(cfg.engine),
            "reward": reward[1],
            "rollout": {"mode": "colocate"},
            "target_device": {"kind": "cuda", "memory_gib": 24, "bf16": True},
        }
        script = AgentScript(
            spec, tmp_path, {"model": str(MODEL), "train": str(train)}, dry_run=True
        )
        agent = RewardAgent(script, reward[0])
        await agent.start()
        try:
            harness = Harness(
                CpuEngine(),
                installed_manifest(),
                agent.target,
                HarnessOptions(attempt_id="att_target", nonce="m2-local-test"),
            )
            assert await asyncio.wait_for(harness.run(), 45) == 0, agent.exit_report
            prepared = agent.of("prepared")[0].prepared
            assert prepared.ok, prepared
            assert prepared.estimate.gpu_mem_gib_hi > 0, prepared.estimate
            assert any("rollout memory share" in note for note in prepared.estimate.assumptions)
        finally:
            await agent.close()

    asyncio.run(probe())


def test_worker_commits_and_resumes_rl(tmp_path, reward, train):
    """Drive the worker protocol twice and inspect the committed policy and batch records."""

    async def attempt(directory, step, base, parent=None, checkpoint=None):
        staging = tmp_path / directory
        staging.mkdir()
        cfg = config("grpo", step)
        spec = {
            "algorithm": cfg.algorithm,
            "common": dict(cfg.common),
            "engine": dict(cfg.engine),
            "run_id": "run_00000000000000000000000001",
            "base_model_sha256": "a" * 64,
            "reward": reward[1],
            "policy_version_base": base,
            "parent_policy_version": parent,
        }
        paths = {"model": str(MODEL), "train": str(train)}
        if checkpoint:
            checkpoint_id, folder = checkpoint
            paths["resume_from"] = str(folder)
            spec["resume_from_checkpoint_id"] = checkpoint_id
        agent = RewardAgent(AgentScript(spec, staging, paths), reward[0])
        await agent.start()
        try:
            harness = Harness(
                CpuEngine(),
                installed_manifest(),
                agent.target,
                HarnessOptions(
                    attempt_id=f"att_{directory}", nonce="m2-local-test", exit_ack_timeout_s=5
                ),
            )
            assert await asyncio.wait_for(harness.run(), 45) == 0, agent.exit_report
            report = agent.exit_report
            assert report is not None
            assert report.kind == pb.EXIT_KIND_COMPLETED, report
            assert report.final_step == step
            latest = report.last_committed_checkpoint_id
            state, actual_step, folder = agent.commits[latest]
            assert state == pb.COMMIT_STATE_COMMITTED
            assert actual_step == step
            policy = json.loads((folder / "rl_state.json").read_text())
            assert policy["policy_version"] == base + 1
            assert (folder / "rng_state.pth").is_file()
            assert agent.protocol_errors == []
            (batch,) = agent.of("rollout_batch")
            assert batch.rollout_batch.policy_version_min == base
            assert dict(batch.rollout_batch.lag_histogram) == {0: 2}
            return latest, folder
        finally:
            await agent.close()

    async def scenario():
        checkpoint = await attempt("first", 1, 0)
        await attempt("second", 2, 8, 1, checkpoint)

    asyncio.run(scenario())


def test_stale_generation_is_discarded_before_scoring(tmp_path, reward, train, monkeypatch):
    class StaleOnce(MockRollout):
        def __init__(self, trainer):
            super().__init__(trainer)
            self.reads = 0

        def label(self):
            self.reads += 1
            return "m2:99" if self.reads == 3 else super().label()

    monkeypatch.setattr(CpuEngine, "_peer", lambda self, trainer, *_: StaleOnce(trainer))
    events = run(tmp_path / "stale", config("grpo", 1, reward=reward[1]), reward, train)
    assert_train(events, [0, 1, 2])
    assert [
        e.values["stale_dropped"]
        for e in events
        if isinstance(e, Metrics) and "stale_dropped" in e.values
    ] == [2.0]
    assert [e.summary.policy_version_min for e in events if isinstance(e, RolloutBatch)] == [1]


@pytest.mark.parametrize("fixture", ["dapo-dynamic.json", "async.json"])
def test_manifest_refuses_unsupported_rollout_settings(fixture):
    from jsonschema import Draft202012Validator  # noqa: PLC0415 (used only for manifest predicates)

    case = json.loads((FIXTURES / "rejections/rl" / fixture).read_text())
    cfg = case["config"]
    config_input = ResolvedConfig(case["algorithm"], {}, cfg.get("engine", {}), {}, cfg)
    doc = {"engine": config_input.engine, "signals": {"rollout": cfg.get("rollout")}}
    constraints = installed_manifest().raw["spec"]["constraints"]
    assert any(
        case["algorithm"] in row["appliesTo"]
        and row["error"]["code"] == case["expected"]
        and not Draft202012Validator(row["schema"]).is_valid(doc)
        for row in constraints
    )
    validate = parse if case["algorithm"] == "dapo" else rl_config.rollout
    with pytest.raises(ConfigError, match=case["expected"]):
        validate(config_input)


def test_resume_replays_the_same_sample_stream(tmp_path, reward, train, monkeypatch):
    samples = []

    class RecordedRollout(MockRollout):
        def __init__(self, trainer):
            super().__init__(trainer)
            self.source.generate = self.generate

        def generate(self, *args, **kwargs):
            tokens = self.model.generate(*args, **kwargs)
            samples.append(tokens.tolist())
            return tokens

    monkeypatch.setattr(CpuEngine, "_peer", lambda self, trainer, *_: RecordedRollout(trainer))
    first_cfg = config("grpo", 2, reward=reward[1])
    run(tmp_path / "uninterrupted", first_cfg, reward, train)
    expected = samples.copy()
    samples.clear()
    paused = run(tmp_path / "paused", first_cfg, reward, train, pause=True)
    checkpoint = next(e for e in paused if isinstance(e, CheckpointReady))
    assert checkpoint.step == 1
    (checkpoint.path / "checkpoint-manifest.json").write_text(
        json.dumps({"format": "hf-trainer-v1", "step": 1, "policy_version": 1}), encoding="utf-8"
    )
    resume_cfg = config("grpo", 2, reward=reward[1], policy_version_base=7, parent_policy_version=1)
    run(tmp_path / "resumed", resume_cfg, reward, train, resume=checkpoint.path)
    assert len(expected) == 2
    assert samples == expected
