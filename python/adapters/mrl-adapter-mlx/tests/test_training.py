"""Training on the Mac with the tiny model: exact resume after a pause (full, LoRA, QLoRA),
cancel, on-demand checkpoints, eval loss and samples, refused resumes, and every export.
Skipped off Apple Silicon (MLX runs only there)."""

# pyright: reportMissingImports=false
# (the root type check runs without this adapter's environment)

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import needs_mlx
from helpers import FAST, FULL, LORA, QLORA, attempt, issue_codes

from mrl_adapter_mlx.data import MESSAGES, pad, tokenize
from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.testkit.agent import FakeAgent
from mrl_runtime.testkit.runner import AttemptResult

pytestmark = [needs_mlx, pytest.mark.slow]
STEPS = 10


def _losses(run: AttemptResult) -> dict[int, float]:
    return dict(run.series("train/loss"))


def _completed(run: AttemptResult) -> None:
    assert run.exit_report is not None
    assert run.exit_report.kind == pb.EXIT_KIND_COMPLETED, run.exit_report


def _failure(run: AttemptResult) -> tuple[str, str]:
    report = run.exit_report
    assert report is not None
    assert report.HasField("failure"), report
    return common.FailureClass.Name(getattr(report.failure, "class")), report.failure.sub_code


def _at_step(step: int, message: pb.AgentMessage) -> Any:
    async def control(agent: FakeAgent, _proc: object) -> None:
        await agent.wait_for(lambda m: m.HasField("progress") and m.progress.step >= step, 60)
        await agent.send(message)

    return control


def _manifest_of(where: Path) -> dict[str, Any]:
    return json.loads((where / "checkpoint-manifest.json").read_text(encoding="utf-8"))


def _outputs(run: AttemptResult) -> Path:
    return run.agent.script.staging_dir / "outputs"


@pytest.mark.parametrize("common_config", [FULL, LORA, QLORA], ids=["full", "lora", "qlora"])
def test_pause_then_resume_continues_the_same_loss_series(
    tmp_path: Path, model_dir: Path, train_file: Path, common_config: dict[str, Any]
) -> None:
    staged = {"model": model_dir, "train": train_file}
    engine = {**FAST, "max_steps": STEPS, "save_steps": 100}
    reference = attempt(tmp_path, "sft", engine, staged, common=common_config)
    _completed(reference)
    assert sorted(_losses(reference)) == list(range(1, STEPS + 1))

    pause = pb.AgentMessage(pause=pb.PauseRequest(request_id="pause-1"))
    paused = attempt(
        tmp_path, "sft", engine, staged, common=common_config, control=_at_step(4, pause)
    )
    assert paused.exit_report is not None
    assert paused.exit_report.kind == pb.EXIT_KIND_PAUSED
    assert "pause-1" in paused.exit_report.acknowledged_requests
    [(_, step, where)] = paused.committed()
    assert 4 <= step < STEPS
    doc = _manifest_of(where)
    adapter = common_config is not FULL
    assert doc["kind"] == ("adapter_only" if adapter else "full_resume")
    assert doc["format"] == "mlx-sft-v1"
    assert not doc["is_final"]
    roles = {f["role"] for f in doc["files"]}
    assert {"adapter" if adapter else "weights", "optimizer", "trainer_state"} <= roles
    if adapter:
        assert doc["adapter"]["method"] == common_config["update"]["strategy"]

    resumed = attempt(
        tmp_path, "sft", engine, {**staged, "resume_from": where}, common=common_config
    )
    _completed(resumed)
    after = _losses(resumed)
    assert sorted(after) == list(range(step + 1, STEPS + 1))
    ref = _losses(reference)
    assert max(abs(after[s] - ref[s]) for s in after) < 1e-5
    assert _manifest_of(resumed.committed()[-1][2])["parent_checkpoint_id"] == doc["checkpoint_id"]


def test_resume_with_other_settings_is_refused(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    staged = {"model": model_dir, "train": train_file}
    engine = {**FAST, "max_steps": 2, "save_steps": 100}
    first = attempt(tmp_path, "sft", engine, staged, common=LORA)
    [(_, _, where)] = first.committed()
    wider = {**LORA, "update": {"strategy": "lora", "lora": {"r": 8, "alpha": 8}}}
    again = attempt(tmp_path, "sft", engine, {**staged, "resume_from": where}, common=wider)
    assert "MRL-CAP-251" in issue_codes(again)
    # The batch plan is known only once the data is read, so prepare() refuses that one.
    bigger = attempt(
        tmp_path,
        "sft",
        {**engine, "per_device_train_batch_size": 4},
        {**staged, "resume_from": where},
        common=LORA,
    )
    assert _failure(bigger) == ("FAILURE_CLASS_USER_CONFIG", "MRL-CAP-251")


def test_cancel_stops_at_the_next_step_without_a_final_checkpoint(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    cancel = pb.AgentMessage(cancel=pb.CancelRequest(request_id="c1", grace_s=5))
    run = attempt(
        tmp_path,
        "sft",
        {**FAST, "max_steps": 400, "save_steps": 1000},
        {"model": model_dir, "train": train_file},
        control=_at_step(2, cancel),
    )
    assert run.exit_report is not None
    assert run.exit_report.kind == pb.EXIT_KIND_CANCELLED
    assert run.exit_report.final_step < 400
    assert not run.committed()


def test_on_demand_checkpoint_is_taken_at_the_next_step(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    ask = pb.AgentMessage(checkpoint_request=pb.CheckpointRequest(request_id="k1"))
    run = attempt(
        tmp_path,
        "sft",
        {**FAST, "max_steps": 30, "save_steps": 100},
        {"model": model_dir, "train": train_file},
        control=_at_step(2, ask),
    )
    _completed(run)
    steps = sorted(step for _, step, _ in run.committed())
    assert len(steps) == 2
    assert steps[0] < 30
    assert steps[1] == 30
    assert run.exit_report is not None
    assert "k1" in run.exit_report.acknowledged_requests


def _mlx_eval_loss(folder: Path, tokenizer_dir: Path, data: Path) -> float:
    """The masked mean loss of the model in `folder` on `data`, the way the trainer computes
    eval/loss."""
    import mlx.core as mx  # noqa: PLC0415
    from mlx_lm.utils import load  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from mrl_adapter_mlx.trainer import _loss  # noqa: PLC0415

    model, _ = load(str(folder))
    model.eval()
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    examples, _ = tokenize(data, MESSAGES, tok, mask_prompt=True, max_length=128, limit=None)
    ce, n = mx.array(0.0), mx.array(0.0)
    for start in range(0, len(examples), 8):
        x, m = pad(examples[start : start + 8], int(tok.pad_token_id or tok.eos_token_id or 0))
        c, k = _loss(model, mx.array(x), mx.array(m))
        ce, n = ce + c, n + k
    return (ce / n).item()


def test_lora_run_reports_eval_and_samples_and_every_export_works(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    staged = {"model": model_dir, "train": train_file, "eval": train_file}
    engine = {**FAST, "learning_rate": 0.01, "max_steps": 6, "save_steps": 100, "samples_every": 3}
    run = attempt(tmp_path, "sft", engine, staged, common=LORA)
    _completed(run)
    [(_, step, where)] = run.committed()
    doc = _manifest_of(where)
    assert (step, doc["kind"], doc["is_final"]) == (6, "adapter_only", True)
    assert (doc["adapter"]["method"], doc["adapter"]["rank"]) == ("lora", 4)
    assert "model.safetensors" not in {f["path"] for f in doc["files"]}
    names = {p.name for p in run.points()}
    assert {
        "train/loss",
        "train/learning_rate",
        "train/grad_norm",
        "train/tokens_per_second",
        "train/mlx_peak_memory_gib",
        "eval/loss",
    } <= names
    [(_, eval_loss)] = run.series("eval/loss")
    samples = [s for m in run.agent.of("samples") for s in m.samples.samples]
    assert len(samples) == 4  # two prompts at steps 3 and 6
    assert all(s.prompt for s in samples)

    adapter = attempt(
        tmp_path, "sft", {}, {"checkpoint": where}, job_kind="EXPORT",
        export={"format": "hf-peft-adapter"},
    )  # fmt: skip
    _completed(adapter)
    cfg = json.loads((_outputs(adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    assert (cfg["peft_type"], cfg["r"], cfg["lora_alpha"]) == ("LORA", 4, 8.0)
    assert (_outputs(adapter) / "tokenizer.json").is_file()

    merged = attempt(
        tmp_path, "sft", {}, {"checkpoint": where, "model": model_dir}, job_kind="EXPORT",
        export={"format": "merged-safetensors"},
    )  # fmt: skip
    _completed(merged)
    out = _outputs(merged)
    assert (out / "model.safetensors").is_file()
    assert (out / "config.json").is_file()
    # The merged model scores the eval set exactly as the adapter did in training.
    assert _mlx_eval_loss(out, model_dir, train_file) == pytest.approx(eval_loss, abs=1e-4)
    assert _mlx_eval_loss(model_dir, model_dir, train_file) > eval_loss + 0.1

    quantized = attempt(
        tmp_path, "sft", {}, {"checkpoint": where, "model": model_dir}, job_kind="EXPORT",
        export={"format": "mlx"},
    )  # fmt: skip
    _completed(quantized)
    from mlx_lm.generate import generate  # noqa: PLC0415
    from mlx_lm.utils import load  # noqa: PLC0415

    config = json.loads((_outputs(quantized) / "config.json").read_text(encoding="utf-8"))
    assert config["quantization"]["bits"] == 4
    model, tok = load(str(_outputs(quantized)))
    assert generate(model, tok, "Repeat: a b c", max_tokens=4, verbose=False) is not None


def test_full_run_exports_hugging_face_weights(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    staged = {"model": model_dir, "train": train_file, "eval": train_file}
    run = attempt(tmp_path, "sft", {**FAST, "max_steps": 4, "save_steps": 100}, staged)
    _completed(run)
    [(_, _, where)] = run.committed()
    [(_, eval_loss)] = run.series("eval/loss")
    peft = attempt(
        tmp_path, "sft", {}, {"checkpoint": where}, job_kind="EXPORT",
        export={"format": "hf-peft-adapter"},
    )  # fmt: skip
    assert _failure(peft)[0] == "FAILURE_CLASS_USER_CONFIG"
    export = attempt(
        tmp_path, "sft", {}, {"checkpoint": where}, job_kind="EXPORT",
        export={"format": "hf-safetensors"},
    )  # fmt: skip
    _completed(export)
    out = _outputs(export)
    assert {"model.safetensors", "config.json", "tokenizer.json"} <= {p.name for p in out.iterdir()}
    assert _mlx_eval_loss(out, model_dir, train_file) == pytest.approx(eval_loss, abs=1e-4)


def test_qlora_checkpoint_merges_into_the_full_precision_base(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    staged = {"model": model_dir, "train": train_file}
    run = attempt(
        tmp_path, "sft", {**FAST, "max_steps": 3, "save_steps": 100}, staged, common=QLORA
    )
    _completed(run)
    [(_, _, where)] = run.committed()
    assert _manifest_of(where)["adapter"]["method"] == "qlora"
    merged = attempt(
        tmp_path, "sft", {}, {"checkpoint": where, "model": model_dir}, job_kind="EXPORT",
        export={"format": "hf-safetensors"},
    )  # fmt: skip
    _completed(merged)
    config = json.loads((_outputs(merged) / "config.json").read_text(encoding="utf-8"))
    assert "quantization" not in config
    assert "quantization_config" not in config


def test_dry_run_prepares_without_training(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    run = attempt(
        tmp_path,
        "sft",
        {**FAST, "max_steps": 2, "save_steps": 100},
        {"model": model_dir, "train": train_file},
        dry_run=True,
    )
    assert run.exit_report is not None
    assert run.exit_report.kind == pb.EXIT_KIND_DRY_RUN_OK
    assert not issue_codes(run)
    assert not _losses(run)
    assert not run.committed()


def test_common_step_budget_limits_training(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    run = attempt(
        tmp_path,
        "sft",
        FAST,
        {"model": model_dir, "train": train_file},
        common={**FULL, "max_steps": 2},
    )
    _completed(run)
    assert run.prepared is not None
    assert run.prepared.estimate.total_steps == 2
    assert [step for _, step, _ in run.committed()] == [2]


def test_resume_rejects_changed_or_unknown_optimizer(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    staged = {"model": model_dir, "train": train_file}
    # Match the original data order for this legacy checkpoint fixture.
    engine = {**FAST, "max_steps": 4, "save_steps": 2, "optim": "adamw"}
    first = attempt(tmp_path, "sft", engine, staged)
    _completed(first)
    _, _, where = first.committed()[0]
    changed = attempt(
        tmp_path, "sft", {**engine, "optim": "adam"}, {**staged, "resume_from": where}
    )
    assert "MRL-CAP-251" in issue_codes(changed)

    # Older batch plans still resume when the optimizer is known.
    old = where / "trainer_state.json"
    state = json.loads(old.read_text(encoding="utf-8"))
    del state["plan"]["epoch_bounded"]
    old.write_text(json.dumps(state), encoding="utf-8")
    resumed = attempt(tmp_path, "sft", engine, {**staged, "resume_from": where})
    _completed(resumed)
    assert sorted(_losses(resumed)) == [3, 4]
    assert max(abs(_losses(first)[step] - loss) for step, loss in _losses(resumed).items()) < 1e-5

    # The tensor layout is identical for Adam and AdamW.
    del state["optimizer"]
    old.write_text(json.dumps(state), encoding="utf-8")
    legacy = attempt(tmp_path, "sft", {**engine, "optim": "adam"}, {**staged, "resume_from": where})
    assert "MRL-CAP-251" in issue_codes(legacy)
    assert legacy.prepared is not None
    assert any("optimizer" in issue.message for issue in legacy.prepared.issues)


@pytest.mark.parametrize("explicit", [True, False])
def test_eval_uses_all_declared_versions_or_the_internal_split(
    tmp_path: Path, staged_datasets: dict[str, Path], explicit: bool
) -> None:
    if not explicit:
        del staged_datasets["dataset_1"], staged_datasets["dataset_2"]
    run = attempt(tmp_path, "sft", {**FAST, "max_steps": 1}, staged_datasets)
    _completed(run)
    effective = json.loads(
        (run.agent.script.staging_dir / "effective-config.json").read_text(encoding="utf-8")
    )
    assert effective["effective"]["examples"] == 1
    assert effective["effective"]["eval_examples"] == (3 if explicit else 1)
    assert len(run.series("eval/loss")) == 1
