"""Exercise each trainer through WorkerControl, including the installed engine selection."""

# pyright: reportMissingImports=false

import asyncio
import json
import math
import tempfile
from pathlib import Path

import pytest

from mrl_adapter_trl.common import Device
from mrl_adapter_trl.preference import STATE, TrlEngine
from mrl_adapter_trl.preference.config import METHODS, PRECOMPUTE
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter import load_engine, resolve_engine
from mrl_runtime.harness.worker import Harness, HarnessOptions
from mrl_runtime.testkit.agent import AgentScript, FakeAgent
from mrl_runtime.testkit.runner import AttemptResult, job_spec, run_in_process, run_subprocess


def pairs(path, method):
    rows = []
    for i in range(8):
        row: dict[str, object] = {"prompt": f"Question {i}: one plus one is "}
        if method == "kto":
            row.update(completion=str(i), label=i % 2 == 0)
        elif method == "online_dpo":
            row.update(reference="2")
        else:
            row.update(chosen="two", rejected="three")
        rows.append(json.dumps(row))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    import torch  # noqa: PLC0415

    torch.set_num_threads(1)
    for module in ("sft", "preference"):
        monkeypatch.setattr(
            f"mrl_adapter_trl.{module}.detect_device", lambda: Device("cpu", "CPU", False)
        )


def script(tmp, model, method, *, strategy="lora", steps=2, **engine):
    tmp.mkdir(exist_ok=True)
    spec = job_spec(
        method,
        {"max_steps": steps, "max_length": 96, **engine},
        common={"seed": 11, "update": {"strategy": strategy, "lora": {"r": 4, "alpha": 8}}},
    )
    paths = {"model": str(model), "train": pairs(tmp / "input.jsonl", method)}
    return AgentScript(spec, tmp, paths)


def run(job, **kw):
    manifest = resolve_engine("trl")
    return asyncio.run(run_in_process(load_engine(manifest), manifest, job, **kw))


def completed(result, step):
    assert result.exit_code == 0, (result.prepared, result.exit_report)
    assert result.exit_report.kind == pb.EXIT_KIND_COMPLETED
    assert result.exit_report.final_step == step
    assert not result.agent.protocol_errors
    checkpoint, actual, folder = result.committed()[-1]
    assert actual == step
    assert checkpoint == result.exit_report.last_committed_checkpoint_id
    assert (folder / "optimizer.pt").is_file()
    return folder


def test_installed_entrypoint(tmp_path, model_dir):
    manifest = resolve_engine("trl")
    assert type(load_engine(manifest)) is TrlEngine
    assert manifest.entrypoint == "mrl_adapter_trl.preference:TrlEngine"
    attempt = asyncio.run(run_subprocess("trl", script(tmp_path, model_dir, "dpo"), timeout=180))
    completed(attempt, 2)


@pytest.mark.parametrize("method", METHODS)
def test_cpu_training(method, tmp_path, model_dir, monkeypatch):
    options = {}
    if method in PRECOMPUTE:
        options["precompute_ref_log_probs"] = True
    if method == "online_dpo":
        options["max_new_tokens"] = 4
    job = script(tmp_path, model_dir, method, **options)
    if method == "online_dpo":
        monkeypatch.setenv("MRL_WORKER_NONCE", "p42-test")
        result = asyncio.run(online(job))
    else:
        result = run(job)
    folder = completed(result, 2)
    assert json.loads((folder / STATE).read_text(encoding="utf-8"))["algorithm"] == method
    assert result.prepared is not None
    assert result.prepared.estimate.gpu_mem_gib_hi > 0
    for metric in ["train/loss", "train/learning_rate", "pref/rewards/margins"]:
        assert result.series(metric), result.points()
        assert all(math.isfinite(value) for _, value in result.series(metric))
    assert not any(p.undeclared for p in result.points() if p.name.startswith("pref/"))


async def online(job):
    """Serve a pinned P29 policy through the same Unix socket used by the agent."""
    start_local = pytest.importorskip("mrl_rewards.exec.testkit").start_local
    policy = {
        "apiVersion": "mrl.dev/reward/v1",
        "kind": "RewardPolicy",
        "metadata": {"name": "preference-test", "signal": "scalar.sequence"},
        "spec": {
            "components": [{"id": "correct", "use": "builtin/math.verify@1", "weight": 1.0}],
            "aggregation": {"method": "weighted_sum", "where": "platform"},
            "failure": {
                "on_timeout": {"action": "fallback", "fallback_value": 0.0},
                "on_error": {"action": "fallback", "fallback_value": 0.0},
                "max_failure_rate": 0.2,
            },
            "tests": "tests.yaml",
        },
    }
    version = "rwdv_00000000000000000000000001"
    bundle = job.staging_dir / "reward"
    bundle.mkdir()
    (bundle / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        socket = str(Path(tmp) / "reward.sock")
        service = start_local(
            bundle,
            address=f"unix:{socket}",
            nonce="p42-test",
            reward_version_id=version,
            allow_user_code=False,
        )
        job.job_spec["reward"] = {
            "version_id": version,
            "exec_sha256": service.bundle.content_sha256,
            "policy": policy,
        }

        class Agent(FakeAgent):
            def _prepare_msg(self):
                msg = super()._prepare_msg()
                msg.prepare.reward_socket = socket
                return msg

        agent = Agent(job)
        try:
            await agent.start()
            manifest = resolve_engine("trl")
            harness = Harness(
                load_engine(manifest),
                manifest,
                agent.target,
                HarnessOptions(attempt_id="att_online", nonce="p42-test", exit_ack_timeout_s=5),
            )
            return AttemptResult(agent, await asyncio.wait_for(harness.run(), 60))
        finally:
            await agent.close()
            service.close()


def at_step(request):
    async def control(agent, _process):
        await agent.wait_for(lambda msg: msg.HasField("progress") and msg.progress.step >= 2, 30)
        await agent.send(request)

    return control


@pytest.mark.parametrize(("method", "strategy"), [("dpo", "full"), ("reward_model", "lora")])
def test_committed_pause_resume_and_bad_state(tmp_path, model_dir, method, strategy):
    options = {"precompute_ref_log_probs": True} if method == "dpo" else {}

    def job(name):
        return script(tmp_path / name, model_dir, method, steps=10, strategy=strategy, **options)

    full = run(job("full"))
    completed(full, 10)
    pause = pb.AgentMessage(pause=pb.PauseRequest(request_id="pause"))
    first = run(job("first"), control=at_step(pause))
    assert first.exit_report is not None
    assert first.exit_report.kind == pb.EXIT_KIND_PAUSED, first.exit_report
    [(cid, step, folder)] = first.committed()
    assert 2 <= step < 10
    resumed = job("resumed")
    resumed.staged_paths = {**resumed.staged_paths, "resume_from": str(folder)}
    resumed.job_spec = {**resumed.job_spec, "resume_from_checkpoint_id": cid}
    second = run(resumed)
    last = completed(second, 10)
    assert (
        json.loads((last / "checkpoint-manifest.json").read_text(encoding="utf-8"))[
            "parent_checkpoint_id"
        ]
        == cid
    )
    assert dict(second.series("train/loss")) == pytest.approx(
        {i: v for i, v in full.series("train/loss") if i > step}, abs=1e-4
    )
    state = folder / STATE
    doc = json.loads(state.read_text(encoding="utf-8"))
    doc["algorithm"] = "cpo"
    state.write_text(json.dumps(doc), encoding="utf-8")
    refused = job("bad")
    refused.staged_paths = {**refused.staged_paths, "resume_from": str(folder)}
    prepared = run(refused).prepared
    assert prepared is not None
    assert prepared.issues[0].code == "MRL-CAP-251"


def test_cancel(tmp_path, model_dir):
    cancel = pb.AgentMessage(cancel=pb.CancelRequest(request_id="cancel", grace_s=5))
    result = run(script(tmp_path, model_dir, "ipo", steps=40), control=at_step(cancel))
    assert result.exit_report is not None
    assert result.exit_report.kind == pb.EXIT_KIND_CANCELLED
    assert not result.committed()


@pytest.mark.parametrize("method", ["dpo", "reward_model"])
def test_adapter_and_merged_exports(tmp_path, model_dir, method):
    checkpoint = completed(run(script(tmp_path / "train", model_dir, method)), 2)
    for fmt in ("hf-peft-adapter", "merged-safetensors"):
        spec = job_spec(method, {}, job_kind="EXPORT", export={"format": fmt})
        out = tmp_path / fmt
        out.mkdir()
        result = run(
            AgentScript(spec, out, {"checkpoint": str(checkpoint), "model": str(model_dir)})
        )
        assert result.exit_report is not None
        assert result.exit_report.kind == pb.EXIT_KIND_COMPLETED, result.exit_report
        dest = out / "outputs"
        assert (dest / "tokenizer.json").exists()
        if method == "reward_model":
            assert json.loads((dest / STATE).read_text(encoding="utf-8"))["role"] == "reward_model"
            manifest = json.loads((dest / "artifact-manifest.json").read_text(encoding="utf-8"))
            assert any(f["role"] == "reward_model" for f in manifest["files"])
    if method == "reward_model":
        check_score(
            model_dir,
            tmp_path / "hf-peft-adapter" / "outputs",
            tmp_path / "merged-safetensors" / "outputs",
        )


def check_score(model_dir, adapter, merged):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification as Classifier  # noqa: PLC0415

    model = PeftModel.from_pretrained(Classifier.from_pretrained(model_dir, num_labels=1), adapter)
    inputs = torch.tensor([[5, 6, 7]])
    expected = model.eval()(inputs).logits
    assert expected.shape == (1, 1)
    torch.testing.assert_close(Classifier.from_pretrained(merged).eval()(inputs).logits, expected)
