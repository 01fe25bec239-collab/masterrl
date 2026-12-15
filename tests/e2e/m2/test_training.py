"""Tiny TRL jobs with the real reward RPC and an independently scored mock rollout."""

# pyright: reportMissingImports=false

import asyncio
import copy
import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import create_autospec

import pytest

pytest.importorskip("mrl_adapter_trl")
import torch

from mrl_adapter_trl.common import Device
from mrl_adapter_trl.failures import ConfigError, DatasetError
from mrl_adapter_trl.rl import TrlEngine, installed_manifest
from mrl_adapter_trl.rl import config as rl_config
from mrl_adapter_trl.rl.config import METHODS, parse, schema
from mrl_adapter_trl.rl.rewards import Rewards, TrainingRewardClient, reward_inputs
from mrl_rewards.code.components import MAX_TESTS_CHARS
from mrl_rewards.exec.testkit import start_local
from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common_pb
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter import (
    Allocation,
    CheckpointReady,
    HardwareProfile,
    JobContext,
    Metrics,
    ResolvedConfig,
    ValidationRequest,
)
from mrl_runtime.adapter.events import RolloutBatch
from mrl_runtime.harness.worker import Harness, HarnessOptions
from mrl_runtime.metrics import MetricsMapper
from mrl_runtime.rewards_client import SANDBOX_VIOLATION, RewardClientError, RewardOutcome, Sample
from mrl_runtime.rl import PolicySync, PolicyVersion, RewardStats, expand_reward_metrics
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
def reward(tmp_path, monkeypatch, request):
    policy = getattr(request, "param", POLICY)
    bundle = tmp_path / "reward"
    bundle.mkdir()
    (bundle / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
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
        pin = {
            "version_id": version,
            "exec_sha256": service.bundle.content_sha256,
            "policy": policy,
        }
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
    probe = "rl/sampling/probe_logp_diff_mean"
    readings = [e for e in events if isinstance(e, Metrics) and probe in e.values]
    assert [e.step for e in readings] == [v.trainer_step for v in active]
    for reading, version in zip(readings, active, strict=True):
        assert 0.0 <= reading.values[probe] <= version.probe_delta
        assert (f"{probe}_v0" in reading.values) == (version.policy_version == 0)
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
    points = [e.values for e in events if isinstance(e, Metrics) and e.step == 1]
    assert any("entropy" in p and "clip_ratio/region_mean" in p for p in points)
    assert all("kl" not in p and "approx_kl" not in p for p in points)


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


@pytest.mark.parametrize(
    "case",
    [
        ("hf", 2, None),
        ("colocate", 2, None),
        ("server", 2, None),
        ("hf", 32, "MRL-DATA-001"),
        (None, 2, "MRL-VAL-003"),
    ],
)
def test_cpu_probe_resolves_modes_for_an_nvidia_target(tmp_path, reward, train, case):
    mode, batch_size, error = case

    async def probe():
        cfg = config("dapo", 1)
        spec = {
            "algorithm": cfg.algorithm,
            "common": dict(cfg.common),
            "engine": {**cfg.engine, "per_device_train_batch_size": batch_size},
            "reward": reward[1],
            "rollout": {"mode": mode} if mode else {},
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
            result = await asyncio.wait_for(harness.run(), 45)
            if error:
                assert result != 0
                assert error in str(agent.exit_report)
                return
            assert result == 0, agent.exit_report
            prepared = agent.of("prepared")[0].prepared
            assert prepared.ok, prepared
            assert prepared.estimate.gpu_mem_gib_hi > 0, prepared.estimate
            effective = json.loads((tmp_path / "effective-config.json").read_text())
            assert effective["effective"]["engine"]["epsilon_high"] == 0.28
            assert effective["effective"]["rollout"]["mode"] == mode
            if mode == "colocate":
                assert effective["effective"]["rollout"]["gpu_memory_utilization"] > 0
        finally:
            await agent.close()

    asyncio.run(probe())


def composite_policy():
    policy = copy.deepcopy(POLICY)
    policy["spec"]["components"] = [
        {"id": "format", "use": "builtin/format.think_answer_tags@1", "weight": 1.0},
        {"id": "correct", "use": "builtin/math.verify@1", "weight": 9.0, "primary": True},
    ]
    return policy


@pytest.mark.parametrize("reward", [POLICY, composite_policy()], indirect=True)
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
            probes = [
                p
                for event in agent.of("metrics")
                for p in event.metrics.points
                if p.name.startswith("rl/sampling/probe_logp_diff_mean")
            ]
            assert len(probes) == (3 if base == 0 else 2)
            assert all(p.split == "train" and not p.undeclared for p in probes)
            (batch,) = agent.of("rollout_batch")
            for name, clock in {
                "rl/entropy": step,
                "rl/clip_fraction": step,
                "train/grad_norm": step,
                "rl/reward/mean": step - 1,
                "rl/reward/failure_rate": step - 1,
                "rl/reward/frac_zero_std_groups": step - 1,
            }.items():
                (point,) = [
                    p for e in agent.of("metrics") for p in e.metrics.points if p.name == name
                ]
                assert point.step == clock
                assert point.split == "train"
                assert not point.undeclared
            assert batch.rollout_batch.trainer_step == step - 1
            check_components(agent, step - 1, reward[1]["policy"])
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
            return "m2:99" if self.reads == 4 else super().label()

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


def test_reward_scoring_survives_a_restart_between_batches(tmp_path, monkeypatch):
    (tmp_path / "policy.json").write_text(json.dumps(POLICY), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="m2-", dir="/tmp") as short:
        socket = str(Path(short) / "reward.sock")

        def start():
            return start_local(tmp_path, address=f"unix:{socket}", allow_user_code=False)

        with start() as first:
            client = TrainingRewardClient(
                socket,
                nonce=first.nonce,
                reward_version_id=first.reward_version_id,
                attempt_id="m2-restart",
                expected_sha256=first.bundle.content_sha256,
                health_wait_s=5,
            )
            sample = Sample("One plus one is", "<answer>2</answer>", reference="2")
            assert client.score([sample])[0].value == 1

        original = client._wait_healthy
        restarted = threading.Event()

        def wait_healthy():
            restarted.set()
            original()

        monkeypatch.setattr(client, "_wait_healthy", wait_healthy)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(client.score, [sample])
                assert restarted.wait(3)
                with start():
                    assert waiting.result(timeout=5)[0].value == 1
        finally:
            client.close()


def test_masked_reward_batch_reports_a_policy_error_without_becoming_a_rollout(reward):
    socket, pin = reward
    client = TrainingRewardClient(
        socket,
        nonce="m2-local-test",
        reward_version_id=pin["version_id"],
        attempt_id="m2-masked",
        expected_sha256=pin["exec_sha256"],
    )
    events = []
    sync = PolicySync("test", 1, None, events.append)
    sync.active = 1
    rewards = Rewards(client, sync, 2, 4, events.append)
    try:
        with pytest.raises(ConfigError, match="MRL-CAP-383"):
            rewards.score(
                ["One plus one is"] * 2,
                ["<answer>2</answer>"] * 2,
                [[1], [1]],
                SimpleNamespace(global_step=0),
                [None, None],
            )
    finally:
        client.close()
    (stats,) = events
    assert isinstance(stats, RewardStats)
    assert stats.message.groups_dropped == 1


def test_tier_two_jail_violation_is_never_retried():
    error = RewardClientError(SANDBOX_VIOLATION, "The sandbox stopped the reward code.")
    failure = TrlEngine().classify_failure(error, None, "")
    assert failure is not None
    assert failure.failure_class == common_pb.FAILURE_CLASS_SANDBOX_VIOLATION
    assert failure.sub_code == SANDBOX_VIOLATION
    assert not failure.retryable


@pytest.mark.parametrize("name", ["reward-engine-aggregation", "reward-missing-reference"])
def test_pinned_reward_validation(tmp_path, train, name):
    case = json.loads((FIXTURES / f"rejections/rl/{name}.json").read_text())
    data = tmp_path / "input.jsonl"
    data.write_text(json.dumps(case["row"]) + "\n", encoding="utf-8")
    policy = copy.deepcopy(POLICY)
    policy["spec"]["aggregation"]["where"] = case["aggregation"]
    cfg = config("grpo", 1, reward={"policy": policy})
    report = TrlEngine().validate(
        ValidationRequest(cfg, {"model": MODEL, "train": data}, HardwareProfile())
    )
    assert [issue.code for issue in report.issues] == [case["expected"]]


def reward_policy(name, params):
    policy = copy.deepcopy(POLICY)
    policy["spec"]["components"][0].update(use=f"builtin/{name}@1", params=params)
    return {"policy": policy}


@pytest.mark.parametrize(
    ("name", "params", "fields", "valid"),
    [
        ("code.compiles", {}, {}, True),
        ("code.unit_tests", {}, {"verifier": {"tests": "assert True"}}, True),
        ("code.unit_tests", {}, {"reference": "2"}, False),
        ("code.unit_tests", {}, {"verifier": {"tests": " "}}, False),
        ("lang.match", {"expected": "en"}, {}, True),
        ("lang.match", {}, {}, False),
        ("lang.match", {}, {"reference": "2"}, False),
        ("lang.match", {}, {"reference": "xx"}, False),
        ("lang.match", {}, {"reference": "EN"}, True),
        ("text.contains", {"texts": ["yes"]}, {}, True),
        ("text.contains", {"texts": []}, {}, False),
        ("text.contains", {}, {}, False),
        ("text.contains", {}, {"reference": "yes"}, True),
    ],
)
def test_reward_inputs(train, name, params, fields, valid):
    train.write_text(json.dumps({"prompt": "Question", **fields}) + "\n")
    cfg = config("grpo", 1, reward=reward_policy(name, params))
    report = TrlEngine().validate(
        ValidationRequest(cfg, {"model": MODEL, "train": train}, HardwareProfile())
    )
    assert [issue.code for issue in report.issues] == ([] if valid else ["MRL-CAP-383"])


def conditional_language():
    policy = reward_policy("lang.match", {})["policy"]
    policy["spec"]["components"][0]["when"] = 'sample.prompt == "Question"'
    return policy


@pytest.mark.parametrize("reward", [conditional_language()], indirect=True)
def test_conditional_language_forwards_reference_without_requiring_it(
    tmp_path, train, reward, monkeypatch
):
    cfg = config("grpo", 1, reward=reward[1])
    train.write_text(json.dumps({"prompt": "Other"}) + "\n")
    report = TrlEngine().validate(
        ValidationRequest(cfg, {"model": MODEL, "train": train}, HardwareProfile())
    )
    assert not report.issues
    train.write_text(json.dumps({"prompt": "Question", "reference": "en"}) + "\n")
    samples = []
    score = TrainingRewardClient.score

    def capture(self, batch, **kwargs):
        samples.extend(batch)
        return score(self, batch, **kwargs)

    monkeypatch.setattr(TrainingRewardClient, "score", capture)
    events = run(tmp_path / "language", cfg, reward, train)
    assert samples
    assert all(s.reference == {"answer": "en", "lang": "en"} for s in samples)
    assert_train(events, [0, 1])


def optional_language_and_exact_answer():
    policy = reward_policy("text.exact_match", {})["policy"]
    policy["spec"]["components"].append(
        {
            "id": "lang",
            "use": "builtin/lang.match@1",
            "weight": 1.0,
            "when": "sample.reference.lang != null",
        }
    )
    return policy


@pytest.mark.parametrize("reward", [optional_language_and_exact_answer()], indirect=True)
def test_optional_language_does_not_consume_an_ordinary_answer(tmp_path, train, reward):
    cfg = config("grpo", 1, reward=reward[1])
    train.write_text(json.dumps({"prompt": "Question", "reference": "2"}) + "\n")
    events = run(tmp_path / "mixed-reward", cfg, reward, train)
    assert_train(events, [0, 1])


def test_verifier_size_limit(tmp_path, train, reward):
    cfg = config("grpo", 1, reward=reward_policy("code.unit_tests", {}))
    for length, expected in [(MAX_TESTS_CHARS, []), (MAX_TESTS_CHARS + 1, ["MRL-CAP-383"])]:
        row = {"prompt": "Question", "verifier": {"tests": "x" * length}}
        train.write_text(json.dumps(row) + "\n")
        report = TrlEngine().validate(
            ValidationRequest(cfg, {"model": MODEL, "train": train}, HardwareProfile())
        )
        assert [issue.code for issue in report.issues] == expected

    # Prepare checks the full dataset, including rows outside the validation sample.
    good = json.dumps({"prompt": "Question", "verifier": {"tests": "assert True"}})
    train.write_text((good + "\n") * 1000 + train.read_text())
    with pytest.raises(DatasetError, match=r"Record 1001 exceeds the verifier\.tests limit"):
        run(tmp_path / "too-large", cfg, reward, train)


@pytest.mark.parametrize(
    "prompt", ["!" * 1250, "!" * 509, [{"role": "user", "content": "!" * 500}]]
)
def test_prepare_rejects_prompt_over_budget(tmp_path, train, reward, prompt):
    train.write_text(json.dumps({"prompt": prompt, "reference": "2"}) + "\n")
    with pytest.raises(DatasetError, match="context"):
        run(tmp_path / "long", config("grpo", 1, reward=reward[1]), reward, train)


def test_prepare_exact_context_and_chat(tmp_path, train, reward):
    prompts = ["!" * 508, [{"role": "user", "content": "short"}]]
    train.write_text("".join(json.dumps({"prompt": p, "reference": "2"}) + "\n" for p in prompts))
    assert_train(run(tmp_path / "fits", config("rloo", 1, reward=reward[1]), reward, train), [0, 1])


@pytest.mark.parametrize("method", ["grpo", "rloo"])
@pytest.mark.parametrize("use_pad", [False, True])
def test_reward_verifier_and_finish_at_limit(train, reward, method, monkeypatch, use_pad):
    verifier = {"tests": "assert answer() == 2"}
    row = {"prompt": "Question", "reference": "2", "verifier": verifier}
    train.write_text(json.dumps(row) + "\n")
    samples = []
    score = TrainingRewardClient.score

    def capture(self, batch, **kwargs):
        samples.extend(batch)
        return score(self, batch, **kwargs)

    class AtLimit(MockRollout):
        def __init__(self, trainer):
            super().__init__(trainer)
            self.eos = trainer.eos_token_ids[-1]
            self.pad = trainer.processing_class.pad_token_id
            assert self.pad not in trainer.eos_token_ids
            self.source.generate = self.generate

        def generate(self, input_ids, **kwargs):
            last = self.pad if use_pad else 9
            tokens = input_ids.new_tensor([[9, 9, 9, self.eos], [9, 9, 9, last]])
            return torch.cat([input_ids, tokens], dim=1)

    monkeypatch.setattr(CpuEngine, "_peer", lambda self, trainer, *_: AtLimit(trainer))
    monkeypatch.setattr(TrainingRewardClient, "score", capture)
    events = run(train.parent / "limit", config(method, 1, reward=reward[1]), reward, train)
    assert [s.finish_reason for s in samples] == ["stop", "length"]
    assert all(s.reference == {"answer": "2", "verifier": verifier} for s in samples)
    (batch,) = [e.summary for e in events if isinstance(e, RolloutBatch)]
    assert batch.truncated_frac == 0.5


@pytest.mark.parametrize(
    ("size", "values", "lengths", "expected"),
    [
        (4, [4, 2, 2, 1], [1, 2, 2, 4], -1.0),
        (4, [1, 2, 3, 4], [1, 2, 2, 4], 0.9486832980505138),
        (4, [1, 2], [1, 2], None),
        (None, [1, 2], [1, 2], None),
        (2, [1, 1], [1, 2], None),
        (2, [1, 2], [1, 1], None),
    ],
)
def test_spearman_requires_a_complete_nonconstant_optimizer_batch(size, values, lengths, expected):
    client = create_autospec(TrainingRewardClient, instance=True)
    client.version = "test"
    client.score.return_value = [
        RewardOutcome(str(i), value, "SCORED", {}, {}, {}, ()) for i, value in enumerate(values)
    ]
    events = []
    sync = PolicySync("test", 0, None, events.append)
    sync.active = 8
    rewards = Rewards(client, sync, 2, 8, events.append)
    rewards.optimizer_batch_size = size
    n = len(values)
    assert (
        rewards.score(
            ["prompt"] * n,
            ["answer"] * n,
            [[1] * k for k in lengths],
            SimpleNamespace(global_step=17),
            ["reference"] * n,
        )
        == values
    )
    key = "rl/completion/reward_length_spearman"
    metrics = [e for e in events if isinstance(e, Metrics) and key in e.values]
    if expected is None:
        assert not metrics
        return
    (reading,) = metrics
    manifest = installed_manifest()
    mapper = MetricsMapper(manifest.algorithms["grpo"], manifest.namespaces)
    (point,) = [p for p in mapper.batch(reading).points if p.name == key]
    assert point.name == "rl/completion/reward_length_spearman"
    assert not point.undeclared
    assert point.split == "train"
    assert point.step == 17
    assert point.value == pytest.approx(expected)


@pytest.mark.parametrize("method", ["grpo", "rloo"])
def test_resume_uses_patched_rate_after_restoring_schedule(
    method, tmp_path, reward, train, monkeypatch
):
    from torch.optim.optimizer import register_optimizer_step_pre_hook  # noqa: PLC0415

    monkeypatch.setattr(CpuEngine, "_peer", TrlEngine._peer)
    rates = []

    def record(optimizer, args, kwargs):
        rates.append({group["lr"] for group in optimizer.param_groups})

    cfg = config(method, 4, reward=reward[1])
    cfg = replace(cfg, engine={**cfg.engine, "learning_rate": 0.0002})
    with register_optimizer_step_pre_hook(record):
        events = run(tmp_path / "parent", cfg, reward, train, pause=True)
        checkpoint = next(e for e in events if isinstance(e, CheckpointReady))
        (checkpoint.path / "checkpoint-manifest.json").write_text(
            json.dumps({"format": "hf-trainer-v1", "step": 1, "policy_version": 1}),
            encoding="utf-8",
        )
        for name, rate in [("resume", 0.0002), ("rollback", 0.0001)]:
            child = config(
                method, 4, reward=reward[1], policy_version_base=2, parent_policy_version=1
            )
            child = replace(child, engine={**child.engine, "learning_rate": rate})
            run(tmp_path / name, child, reward, train, resume=checkpoint.path)
    assert all(len(group) == 1 for group in rates)
    assert [next(iter(group)) for group in rates] == pytest.approx(
        [0.0002, 0.00015, 0.00010, 0.00005, 0.000075, 0.000050, 0.000025]
    )


@pytest.mark.parametrize("method", ["grpo", "rloo"])
@pytest.mark.parametrize("after_score", [False, True])
def test_hf_stale_blocks_optimizer(  # noqa: PLR0913, PLR0917
    method, tmp_path, reward, train, monkeypatch, after_score
):
    from torch.optim.optimizer import register_optimizer_step_pre_hook  # noqa: PLC0415

    from mrl_adapter_trl.rl.peer import SharedModel, StaleRolloutError  # noqa: PLC0415

    peers = []
    updates = []
    score = Rewards.score

    def capture(self, trainer, *_):
        peers.append(SharedModel(trainer))
        generate = trainer.model.generate

        def stale(*args, **kwargs):
            result = generate(*args, **kwargs)
            peers[-1].version = "m2:6"
            return result

        if not after_score:
            trainer.model.generate = stale
        return peers[-1]

    def invalidate(self, *args, **kwargs):
        result = score(self, *args, **kwargs)
        peers[-1].version = "m2:6"
        return result

    monkeypatch.setattr(CpuEngine, "_peer", capture)
    if after_score:
        monkeypatch.setattr(Rewards, "score", invalidate)
    cfg = config(method, 1, reward=reward[1], policy_version_base=7)
    with (
        register_optimizer_step_pre_hook(lambda *args: updates.append(1)),
        pytest.raises(StaleRolloutError, match=r"m2:7.*m2:6"),
    ):
        run(tmp_path / "stale", cfg, reward, train)
    assert not updates


@pytest.mark.parametrize("method", ["grpo", "rloo"])
def test_reference_kl_uses_logged_token_kl(method, tmp_path, reward, train):
    cfg = config(method, 2, reward=reward[1])
    cfg = replace(cfg, engine={**cfg.engine, "beta": 0.1})
    events = run(tmp_path / "with_ref", cfg, reward, train)
    manifest = installed_manifest()
    mapper = MetricsMapper(manifest.algorithms[method], manifest.namespaces)
    (checkpoint,) = [e for e in events if isinstance(e, CheckpointReady)]
    logs = json.loads((checkpoint.path / "trainer_state.json").read_text())["log_history"]
    for source, name in [
        ("kl", "rl/kl_ref"),
        ("entropy", "rl/entropy"),
        ("clip_ratio/region_mean", "rl/clip_fraction"),
    ]:
        points = [
            point
            for event in events
            if isinstance(event, Metrics)
            for point in mapper.batch(event).points
            if point.name == name
        ]
        assert [point.step for point in points] == [1, 2]
        assert all(not point.undeclared and point.split == "train" for point in points)
        assert [point.value for point in points] == [log[source] for log in logs if source in log]


@pytest.mark.parametrize("masked", [False, True])
def test_failure_counts_samples_and_zero_variance_counts_groups(masked):
    client = create_autospec(TrainingRewardClient, instance=True)
    client.version = "test"
    client.score.return_value = [
        RewardOutcome(
            "1",
            None if masked else 1,
            "MASKED" if masked else "FALLBACK_APPLIED",
            {},
            {"x": "ERROR", "y": "TIMEOUT"},
            {},
            (),
        ),
        *[
            RewardOutcome(str(i), value, "SCORED", {}, {}, {}, ())
            for i, value in enumerate([1, 1, 0], start=2)
        ],
    ]
    events = []
    sync = PolicySync("test", 0, None, events.append)
    sync.active = 8
    rewards = Rewards(client, sync, 2, 8, events.append)
    rewards.optimizer_batch_size = 4
    args = (["p"] * 4, ["a"] * 4, [[1]] * 4, SimpleNamespace(global_step=17), ["r"] * 4)
    if masked:
        with pytest.raises(ConfigError, match="MRL-CAP-383"):
            rewards.score(*args)
    else:
        rewards.score(*args)
    (reading,) = [e for e in events if isinstance(e, Metrics)]
    assert reading.step == 17
    expected = {"rl/reward/failure_rate": 0.25}
    if not masked:
        expected.update({"rl/reward/mean": 0.75, "rl/reward/frac_zero_std_groups": 0.5})
    assert reading.values == expected


def check_components(agent, step, policy):
    (readings,) = [
        e.metrics.points
        for e in agent.of("metrics")
        if any(p.name == "rl/reward/mean" for p in e.metrics.points)
    ]
    assert all(not p.undeclared and p.step == step and p.split == "train" for p in readings)
    values = {p.name: p.value for p in readings}
    if policy == POLICY:
        assert not any("/component/" in key for key in values)
        assert "rl/reward/normalized_mean" not in values
        return
    for component in policy["spec"]["components"]:
        prefix = f"rl/reward/component/{component['id']}"
        assert values[f"{prefix}/primary"] == float(component.get("primary", False))
        assert values[f"{prefix}/weight_share"] == component["weight"] / 10
        assert f"{prefix}/mean" in values
    assert values["rl/reward/normalized_mean"] == pytest.approx(values["rl/reward/mean"] / 10)


def test_component_metrics_bind_only_complete_scores_and_pinned_ids():
    pin = {"policy": composite_policy()}
    manifest = installed_manifest()
    mapper = MetricsMapper(
        expand_reward_metrics(manifest.algorithms["grpo"], pin), manifest.namespaces
    )
    client = create_autospec(TrainingRewardClient, instance=True)
    sync = PolicySync("test", 1, None, lambda _: None)
    rewards = Rewards(client, sync, 2, 8, lambda _: None)
    rewards.components = reward_inputs(pin).components
    scores = {"format": [0.0, 1.0], "correct": [1.0, 1.0]}
    values = rewards._component_metrics(scores, [9.0, 10.0])
    assert values["rl/reward/component/format/mean"] == 0.5
    assert values["rl/reward/component/correct/mean"] == 1.0
    assert values["rl/reward/normalized_mean"] == 0.95
    assert all(not p.undeclared for p in mapper.batch(Metrics(17, values)).points)
    assert mapper.canonical("rl/reward/component/other/mean")[1] is None
    assert not rewards._component_metrics(scores, [9.0, 9.0])
    assert not rewards._component_metrics({**scores, "format": [1.0]}, [9.0, 10.0])


@pytest.mark.parametrize(
    "change",
    [
        {"aggregation": {"method": "product", "where": "platform"}},
        {"normalization": {"per_component": "minmax"}},
        {"clipping": {"min": 0, "max": 1}},
        {
            "shaping": [
                {"id": "s", "component": "format", "schedule": [{"from_step": 0, "weight": 2}]}
            ]
        },
        {"gates": [{"id": "gate", "require": "components.format.value > 0", "else_value": 0}]},
    ],
)
def test_no_component_attribution_for_transformed_totals(change):
    policy = composite_policy()
    policy["spec"].update(change)
    assert not reward_inputs({"policy": policy}).components


@pytest.mark.parametrize(
    "change",
    [
        {"primary": False},
        {"weight": -1},
        {"when": 'sample.prompt == "Q"'},
    ],
)
def test_no_component_attribution_without_static_nonnegative_primary(change):
    policy = composite_policy()
    policy["spec"]["components"][1].update(change)
    assert not reward_inputs({"policy": policy}).components
