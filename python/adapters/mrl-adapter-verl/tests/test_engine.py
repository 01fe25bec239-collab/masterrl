"""Conformance with a local RPC reward service and the repository's tiny Llama."""

# pyright: reportMissingImports=false
import json
import logging
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from mrl_adapter_verl import manifest
from mrl_adapter_verl.config import SWITCH, parse, pins
from mrl_adapter_verl.engine import VerlEngine

from mrl_rewards.exec.testkit import start_local
from mrl_runtime.adapter import (
    Allocation,
    CheckpointReady,
    EnvInfo,
    HardwareProfile,
    JobContext,
    Metrics,
    ResolvedConfig,
    ValidationRequest,
    load_engine,
)
from mrl_runtime.adapter.events import RolloutBatch
from mrl_runtime.data.adapter import ShardWriter, write_manifest

MODEL = Path(__file__).resolve().parents[4] / "tests/fixtures/models/.cache/tiny-llama"


@pytest.fixture
def context(tmp_path, monkeypatch):
    policy = {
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
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    writer = ShardWriter(tmp_path)
    writer.add({"prompt": "What is one plus one?", "reference": "2"})
    write_manifest(tmp_path, "rl.prompt.v1", writer.close())
    monkeypatch.setenv("MRL_WORKER_NONCE", "cpu47")
    version = "rwdv_00000000000000000000000001"
    with tempfile.TemporaryDirectory(dir="/tmp") as short:
        socket = str(Path(short) / "score.sock")
        server = start_local(
            bundle,
            address=f"unix:{socket}",
            nonce="cpu47",
            reward_version_id=version,
            allow_user_code=False,
        )
        try:
            cfg = ResolvedConfig(
                "ppo",
                {"seed": 17},
                {"max_steps": 1, "num_generations": 2, "max_completion_length": 3},
                {},
                {"reward": {"version_id": version, "exec_sha256": server.bundle.content_sha256}},
            )
            yield JobContext(
                "test",
                "run",
                "trainer",
                True,
                cfg,
                {"model": MODEL, "dataset_0": tmp_path},
                None,
                Allocation(),
                tmp_path,
                tmp_path,
                tmp_path,
                False,
                0,
                socket,
                logging.getLogger(),
            )
        finally:
            server.close()


def execute(ctx):
    engine = load_engine(manifest())
    try:
        hw = HardwareProfile()
        assert engine.probe(EnvInfo("linux", "3.12", "0.1.0")).ok
        assert engine.validate(ValidationRequest(ctx.config, ctx.staged_paths, hw)).ok
        assert engine.prepare(ctx).total_steps == engine.estimate(ctx.config, hw).total_steps
        events = list(engine.run(ctx))
        assert any(isinstance(e, Metrics) for e in events)
        return next(e for e in events if isinstance(e, CheckpointReady) and e.is_final), events
    finally:
        engine.cleanup(ctx)


@pytest.mark.parametrize("method", SWITCH)
def test_cpu(method, context):
    row = next(a for a in manifest().raw["spec"]["algorithms"] if a["id"] == method)
    assert row["switch"] == pins(method)
    cfg = replace(context.config, algorithm=method, switch=row["switch"])
    with pytest.raises(ValueError, match="fixed"):
        parse(replace(cfg, engine={"loss_mode": "unexpected"}))
    ckpt, events = execute(replace(context, config=cfg))
    assert ckpt.policy_version == 1
    assert ckpt.step == 1
    assert "rl/reward/mean" in ckpt.metrics
    assert ("rl/value_loss" in ckpt.metrics) == (method == "ppo")
    assert [e.summary.policy_version_max for e in events if isinstance(e, RolloutBatch)] == [0]


def test_resume_critic(context):
    first, _ = execute(context)
    cfg = replace(
        context.config,
        engine={**context.config.engine, "max_steps": 2},
        raw={**context.config.raw, "parent_policy_version": 1, "policy_version_base": 2},
    )
    resumed, _ = execute(replace(context, config=cfg, attempt_id="resume", resume_from=first.path))
    assert resumed.step == 2
    assert resumed.policy_version == 3
    state = json.loads((resumed.path / "trainer_state.json").read_text(encoding="utf-8"))
    assert state["reward_client"]["batches"] == 2


@pytest.mark.parametrize("mode", ["one_step_off", "async"])
def test_uses_previous_policy_within_bound(context, mode):
    cfg = replace(context.config, engine={**context.config.engine, "max_steps": 2, "mode": mode})
    last, _ = execute(replace(context, config=cfg))
    assert last.metrics["rl/policy_lag/max"] == 1


def test_rejects_missing_reward(context):
    req = ValidationRequest(
        replace(context.config, raw={}), context.staged_paths, HardwareProfile()
    )
    assert not VerlEngine().validate(req).ok
