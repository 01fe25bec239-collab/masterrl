"""Conformance with a local RPC reward service and the repository's tiny Llama."""

# pyright: reportMissingImports=false
import json
import logging
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from mrl_adapter_verl import manifest
from mrl_adapter_verl.cluster import RayConnectionError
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
from mrl_runtime.harness.classify import classify
from mrl_runtime.rl import expand_reward_metrics

MODEL = Path(__file__).resolve().parents[4] / "tests/fixtures/models/.cache/tiny-llama"


def test_driver_connection_error_reaches_exit_report():
    exc = RayConnectionError("Cannot reach Ray GCS at 127.0.0.1:24500.")
    failure = classify(exc, phase="run", hook=VerlEngine().classify_failure)
    assert failure.sub_code == "CONNECTION"
    assert failure.retryable_hint
    assert failure.message == str(exc)


@pytest.fixture
def context(tmp_path, monkeypatch, request):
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
    if getattr(request, "param", None) == "weighted":
        policy["spec"]["components"] = [
            {
                "id": "correct",
                "use": "builtin/text.regex@1",
                "params": {"pattern": "^never-matches$"},
                "primary": True,
                "weight": 9.0,
            },
            {
                "id": "format",
                "use": "builtin/text.regex@1",
                "params": {"pattern": "^"},
                "weight": 1.0,
            },
        ]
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
                {
                    "reward": {
                        "version_id": version,
                        "exec_sha256": server.bundle.content_sha256,
                        "policy": policy,
                    }
                },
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
    cfg = replace(
        context.config,
        engine={**context.config.engine, "max_steps": 2, "mode": mode},
        raw={**context.config.raw, "rollout": {"sync": {"max_policy_lag": 1}}},
    )
    last, _ = execute(replace(context, config=cfg))
    assert last.metrics["rl/policy_lag/max"] == 1


def test_rejects_missing_reward(context):
    req = ValidationRequest(
        replace(context.config, raw={}), context.staged_paths, HardwareProfile()
    )
    assert not VerlEngine().validate(req).ok


@pytest.mark.parametrize("method", sorted(set(SWITCH) - {"ppo"}))
@pytest.mark.parametrize("mode", ["one_step_off", "async"])
def test_lag_requires_server_admission(context, method, mode):
    cfg = replace(context.config, algorithm=method, engine={"mode": mode})
    report = VerlEngine().validate(ValidationRequest(cfg, context.staged_paths, HardwareProfile()))
    assert not report.ok
    assert report.issues[0].code == "MRL-MODEL-471"


def test_resolves_aliases_before_schema_defaults(context):
    schema = json.loads(
        (Path(__file__).parents[1] / "src/mrl_adapter_verl/settings.json").read_text()
    )
    defaults = {k: v["default"] for k, v in schema["properties"].items() if "default" in v}
    cfg = replace(
        context.config,
        engine=defaults,
        common={"max_steps": 50, "learning_rate": 0.03},
        raw={"execution": {"mode": "async"}, "rollout": {"sync": {"max_policy_lag": 1}}},
    )
    settings = parse(cfg)
    assert (settings.max_steps, settings.learning_rate, settings.mode) == (50, 0.03, "async")
    for rollout in ({}, {"sync": {"mode": "synchronous"}}, {"sync": {"max_policy_lag": 0}}):
        with pytest.raises(ValueError, match="lag"):
            parse(replace(cfg, raw={**cfg.raw, "rollout": rollout}))


def test_seed_and_critic_selection(context):
    cfg = context.config
    pin = replace(cfg, raw={**cfg.raw, "inputs": {"critic_model_version_id": "mv_other"}})
    assert (
        not VerlEngine()
        .validate(ValidationRequest(pin, context.staged_paths, HardwareProfile()))
        .ok
    )
    weights = []
    for seed in (42, 43):
        engine = VerlEngine()
        try:
            engine.prepare(
                replace(context, config=replace(cfg, raw={**cfg.raw, "seeds": {"global": seed}}))
            )
            assert engine.seed == seed
            weights.append(engine.trainer.critic.weight.detach().tolist())
        finally:
            engine.cleanup(context)
    assert weights[0] != weights[1]


def test_final_commit_and_rollback(context):
    first, _ = execute(context)
    for total in (1, 2):
        cfg = replace(
            context.config,
            engine={
                **context.config.engine,
                "max_steps": total,
                "learning_rate": 5e-6,
                "critic_lr": 5e-5,
            },
            raw={
                **context.config.raw,
                "parent_policy_version": 1,
                "policy_version_base": 2,
                "seeds": {"global": 42},
            },
        )
        work = context.work_dir / f"retry-{total}"
        work.mkdir()
        ctx = replace(
            context, config=cfg, attempt_id="retry", resume_from=first.path, work_dir=work
        )
        engine = VerlEngine()
        try:
            engine.prepare(ctx)
            assert engine.seed == 42
            assert engine.trainer.optimizer.param_groups[0]["lr"] == 5e-6
            assert engine.trainer.critic_optimizer.param_groups[0]["lr"] == 5e-5
            events = list(engine.run(ctx))
            if total == 1:
                assert not any(isinstance(e, RolloutBatch) for e in events)
                (final,) = [e for e in events if isinstance(e, CheckpointReady)]
                assert final.is_final
                assert final.step == 1
                assert final.policy_version == 2
                assert final.metrics == first.metrics
                assert engine.trainer.scheduler.last_epoch == 1
                assert engine.client.state_dict()["batches"] == 1
            else:
                assert engine.trainer.scheduler.get_last_lr() == [5e-6]
                assert [e.step for e in events if isinstance(e, CheckpointReady)] == [2]
        finally:
            engine.cleanup(ctx)


def test_critic_failure_is_reported_before_raise(context):
    engine = VerlEngine()
    try:
        engine.prepare(context)
        engine.trainer.critic.weight.data.fill_(float("nan"))
        seen = []
        with pytest.raises(FloatingPointError):
            seen.extend(e.values for e in engine.run(context) if isinstance(e, Metrics))
        assert any(m.get("rl/critic_nonfinite") == 1.0 for m in seen)
    finally:
        engine.cleanup(context)


def test_masked_sample_does_not_train_or_drop_the_other_samples(context):
    engine = VerlEngine()
    try:
        engine.prepare(context)
        score = engine.client._chunk

        def masked(*args, **kwargs):
            result, latency = score(*args, **kwargs)
            result[0] = replace(
                result[0], resolution="MASKED", value=None, statuses={"correct": "TIMEOUT"}
            )
            result[1] = replace(
                result[1], resolution="FALLBACK_APPLIED", value=0.25, statuses={"correct": "ERROR"}
            )
            return result, latency

        engine.client._chunk = masked
        events = list(engine.run(context))
        assert any(isinstance(e, CheckpointReady) for e in events)
        metrics = {k: v for e in events if isinstance(e, Metrics) for k, v in e.values.items()}
        assert metrics["rl/reward/mean"] == 0.25
        assert metrics["rl/reward/failure_rate"] == 1.0
        assert metrics["rl/reward/fallback_rate"] == 0.5
        assert metrics["rl/reward/masked_rate"] == 0.5
        assert metrics["rl/reward/timeout_rate"] == 0.5
        assert {
            "rl/reward/fallback_rate",
            "rl/reward/failure_rate",
            "rl/reward/masked_rate",
            "rl/sampling/probe_logp_diff_mean",
            "rl/sampling/probe_logp_diff_mean_v0",
        } <= metrics.keys()
    finally:
        engine.cleanup(context)


@pytest.mark.parametrize("seed", [None, "oops", True, 2.5, -1, 2**63 - 16_000_007])
def test_invalid_seed(context, seed):
    cfg = replace(context.config, raw={**context.config.raw, "seeds": {"global": seed}})
    assert (
        not VerlEngine()
        .validate(ValidationRequest(cfg, context.staged_paths, HardwareProfile()))
        .ok
    )


def test_largest_seed(context):
    seed = 2**63 - 1 - 16_000_007
    cfg = replace(context.config, raw={**context.config.raw, "seeds": {"global": seed}})
    assert VerlEngine().validate(ValidationRequest(cfg, context.staged_paths, HardwareProfile())).ok


@pytest.mark.parametrize("method", ["grpo", "ppo"])
@pytest.mark.parametrize("context", ["weighted"], indirect=True)
def test_reward_detector_evidence(context, method):
    ctx = replace(context, config=replace(context.config, algorithm=method))
    engine = VerlEngine()
    try:
        engine.prepare(ctx)
        batches = [e.values for e in engine.run(ctx) if isinstance(e, Metrics)]
        evidence = next(b for b in batches if "rl/reward/failure_rate" in b)
        assert evidence["rl/reward/mean"] == 1
        assert evidence["rl/reward/std"] == 0
        if method == "grpo":
            assert evidence["rl/reward/frac_zero_std_groups"] == 1
        else:
            assert "rl/reward/frac_zero_std_groups" not in evidence
        assert evidence["rl/reward/component/correct/primary"] == 1
        assert evidence["rl/reward/component/format/mean"] == 1
        assert evidence["rl/reward/component/format/std"] == 0
        assert evidence["rl/reward/component/format/weight_share"] == 0.1
        assert evidence["rl/reward/normalized_mean"] == 0.1
        assert sum("rl/reward/mean" in b for b in batches) == 1
    finally:
        engine.cleanup(context)


def test_raw_metrics_expand_without_attributing_a_single_component(context):
    policy = json.loads((context.work_dir / "bundle/policy.json").read_text())
    metrics = expand_reward_metrics(manifest().algorithms["grpo"], {"policy": policy})
    names = {m.name for m in metrics if m.name.startswith("rl/reward/component/")}
    assert names == {"rl/reward/component/correct/mean", "rl/reward/component/correct/std"}
