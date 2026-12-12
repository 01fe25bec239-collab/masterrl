"""probe and validate: what the engine refuses before any training, and why (no MLX needed:
validation runs for a target Mac, the way the scheduler asks a machine that isn't the one
answering)."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from helpers import FULL, LORA, QLORA, request

from mrl_adapter_mlx import engine as mlx_engine
from mrl_adapter_mlx.config import parse
from mrl_adapter_mlx.engine import MlxEngine
from mrl_adapter_mlx.memory import fit, precision
from mrl_runtime.adapter import (
    EnvInfo,
    HardwareProfile,
    ResolvedConfig,
    TargetDevice,
    ValidationRequest,
)
from mrl_runtime.data.adapter import ShardWriter, write_manifest
from mrl_runtime.model import inspect_model

MAC_24GB = HardwareProfile(target=TargetDevice("mps", "Apple M4 Pro", 24.0, bf16=True))
GOOD = {"max_steps": 4, "max_length": 128}


def _codes(issues: Any, severity: str = "error") -> list[tuple[str, str]]:
    return [(i.code, i.path) for i in issues if i.severity == severity]


def _staged(model_dir: Path, train_file: Path, **more: Path) -> dict[str, Path]:
    return {"model": model_dir, "train": train_file, **more}


def test_probe_off_apple_silicon_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlx_engine, "on_apple_silicon", lambda: False)
    report = MlxEngine().probe(EnvInfo("linux/x86_64", "3.12", "0.1.0"))
    assert not report.ok
    [issue] = report.issues
    assert issue.code == "MRL-ENV-400"
    assert "Apple Silicon" in issue.message


def test_validate_off_apple_silicon_refuses_a_local_run(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, train_file: Path
) -> None:
    monkeypatch.setattr(mlx_engine, "on_apple_silicon", lambda: False)
    report = MlxEngine().validate(request(GOOD, _staged(model_dir, train_file)))
    assert ("MRL-ENV-400", "/resources") in _codes(report.issues)


def test_a_good_job_for_a_24gb_mac_passes(model_dir: Path, train_file: Path) -> None:
    for common in (FULL, LORA):
        report = MlxEngine().validate(
            request(GOOD, _staged(model_dir, train_file), common=common, hardware=MAC_24GB)
        )
        assert report.ok, report.issues


@pytest.mark.parametrize("strategy", ["lora", "qlora"])
@pytest.mark.parametrize("targets", [["q_proj"], ["q_projj"], ["q_proj", "q_projj"]])
def test_preflight_checks_each_lora_target(
    model_dir: Path, train_file: Path, strategy: str, targets: list[str]
) -> None:
    common = {"update": {"strategy": strategy, "lora": {"target_modules": targets}}}
    report = MlxEngine().validate(
        request(GOOD, _staged(model_dir, train_file), common=common, hardware=MAC_24GB)
    )
    if "q_projj" in targets:
        [issue] = [i for i in report.issues if i.severity == "error"]
        assert issue.code == "MRL-VAL-003"
        assert issue.path == "/common/update/lora/target_modules"
        assert "q_projj" in issue.message
    else:
        assert report.ok, report.issues


def test_missing_inputs_and_unknown_methods_are_named() -> None:
    report = MlxEngine().validate(request(GOOD, {}, hardware=MAC_24GB))
    assert _codes(report.issues) == [
        ("MRL-VAL-002", "/inputs/model"),
        ("MRL-VAL-002", "/inputs/train"),
    ]
    dpo = ValidationRequest(ResolvedConfig("dpo", {}, {}, {}, {}), {}, MAC_24GB)
    assert _codes(MlxEngine().validate(dpo).issues) == [("MRL-CAP-001", "/algorithm")]


def test_fp16_is_refused(model_dir: Path, train_file: Path) -> None:
    common = {**LORA, "precision": "fp16"}
    report = MlxEngine().validate(
        request(GOOD, _staged(model_dir, train_file), common=common, hardware=MAC_24GB)
    )
    assert ("MRL-VAL-003", "/common/precision") in _codes(report.issues)


def test_full_fine_tuning_of_a_big_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, train_file: Path
) -> None:
    monkeypatch.setattr(mlx_engine, "FULL_MAX_PARAMS", 1000)
    report = MlxEngine().validate(
        request(GOOD, _staged(model_dir, train_file), common=FULL, hardware=MAC_24GB)
    )
    assert ("MRL-CAP-401", "/common/update/strategy") in _codes(report.issues)
    lora = MlxEngine().validate(
        request(GOOD, _staged(model_dir, train_file), common=LORA, hardware=MAC_24GB)
    )
    assert lora.ok


def test_a_run_that_does_not_fit_the_mac_is_refused(model_dir: Path, train_file: Path) -> None:
    tiny_mac = HardwareProfile(target=TargetDevice("mps", "small", 0.01))
    report = MlxEngine().validate(
        request(GOOD, _staged(model_dir, train_file), common=FULL, hardware=tiny_mac)
    )
    [issue] = [i for i in report.issues if i.code == "MRL-CAP-402"]
    assert issue.severity == "error"
    assert "GiB" in issue.message


def test_max_length_past_the_context_is_a_warning(model_dir: Path, train_file: Path) -> None:
    report = MlxEngine().validate(
        request({**GOOD, "max_length": 4096}, _staged(model_dir, train_file), hardware=MAC_24GB)
    )
    assert report.ok
    assert ("MRL-VAL-003", "/engine/max_length") in _codes(report.issues, "warning")


def test_resuming_another_engines_checkpoint_is_refused(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    ckpt = tmp_path / "trl-ckpt"
    ckpt.mkdir()
    doc = {"engine": {"name": "trl", "version": "1"}, "format": "hf-trainer-v1"}
    (ckpt / "checkpoint-manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    staged = _staged(model_dir, train_file, resume_from=ckpt)
    report = MlxEngine().validate(request(GOOD, staged, hardware=MAC_24GB))
    assert ("MRL-CAP-020", "/inputs/resume_from") in _codes(report.issues)


def test_a_dataset_with_tools_is_refused(tmp_path: Path, model_dir: Path) -> None:
    record = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    path = tmp_path / "tools.jsonl"
    path.write_text(json.dumps({**record, "tools": []}) + "\n", encoding="utf-8")
    report = MlxEngine().validate(request(GOOD, _staged(model_dir, path), hardware=MAC_24GB))
    assert [c for c, _ in _codes(report.issues)] == ["MRL-DATA-001"]


def test_export_needs_a_checkpoint_and_a_base_for_merging(tmp_path: Path) -> None:
    def export(staged: dict[str, Path], fmt: str) -> list[tuple[str, str]]:
        req = request({}, staged, job_kind="EXPORT", export={"format": fmt})
        return _codes(MlxEngine().validate(req).issues)

    assert export({}, "hf-safetensors") == [("MRL-VAL-002", "/inputs/checkpoint")]
    ckpt = tmp_path / "adapter"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    (ckpt / "adapter_model.safetensors").write_bytes(b"x")
    assert export({"checkpoint": ckpt}, "hf-peft-adapter") == []
    assert export({"checkpoint": ckpt}, "mlx") == [("MRL-VAL-002", "/inputs/model")]
    (ckpt / "adapter_model.safetensors").unlink()
    (ckpt / "adapter_model.bin").write_bytes(b"x")
    assert ("MRL-MODEL-001", "/inputs/checkpoint") in export({"checkpoint": ckpt}, "mlx")


def test_precision_auto_follows_the_strategy_and_the_model() -> None:
    def settings(common: dict[str, Any]) -> Any:
        s, issues = parse("sft", common, {}, {}, {})
        assert not issues
        return s

    assert precision(settings(FULL), "bfloat16") == "fp32"
    assert precision(settings(LORA), "bfloat16") == "bf16"
    assert precision(settings(LORA), "float32") == "fp32"
    assert precision(settings({**LORA, "precision": "fp32"}), "bfloat16") == "fp32"


def test_the_estimate_keeps_a_quarter_of_the_mac_for_macos(model_dir: Path) -> None:
    s, _ = parse("sft", LORA, {"max_length": 128}, {}, {})
    assert s is not None
    result = fit(inspect_model(model_dir), s, 24.0, "fp32", working_set=17.8)
    device = result.estimate.devices[0]
    assert device.usable_gib == pytest.approx(17.8)
    assert fit(inspect_model(model_dir), s, 24.0, "fp32").estimate.devices[0].usable_gib == 18
    low, expected, high = result.peak
    assert 0 < low <= expected <= high < 2  # a fixed runtime overhead dominates a tiny model
    assert any("17.8 GiB" in note for note in result.notes())


def test_unverified_architecture_fails_preflight(
    tmp_path: Path, model_dir: Path, train_file: Path
) -> None:
    other = tmp_path / "gpt2"
    shutil.copytree(model_dir, other)
    config = other / "config.json"
    doc = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(json.dumps({**doc, "model_type": "gpt2"}), encoding="utf-8")
    report = MlxEngine().validate(request(GOOD, _staged(other, train_file), hardware=MAC_24GB))
    assert ("MRL-CAP-400", "/inputs/model") in _codes(report.issues)


def test_working_set_can_refuse_a_model_that_fits_the_mac(model_dir: Path) -> None:
    settings, _ = parse("sft", LORA, GOOD, {}, {})
    assert settings is not None
    result = fit(inspect_model(model_dir), settings, 24.0, "fp32", working_set=0.01)
    assert result.estimate.verdict == "does_not_fit"


def test_estimate_uses_the_selected_quantization_width(model_dir: Path) -> None:
    inspection = inspect_model(model_dir)
    sizes = []
    for bits in (4, 8):
        settings, _ = parse("sft", QLORA, {**GOOD, "quantization_bits": bits}, {}, {})
        assert settings is not None
        result = fit(inspection, settings, 24.0, "fp32")
        update = next(p for p in result.estimate.devices[0].phases if p.name == "update")
        sizes.append(next(c.gib.expected for c in update.components if c.name == "base weights"))
    quantized = sum(
        t.numel for t in inspection.tensors if len(t.shape) == 2 and t.shape[-1] % 64 == 0
    )
    assert sizes[1] - sizes[0] == pytest.approx(quantized / 2 / 2**30)


def test_estimate_counts_nonstandard_linear_names_in_all_linear(model_dir: Path) -> None:
    inspection = inspect_model(model_dir)
    renamed = replace(
        inspection,
        tensors=tuple(
            replace(t, name=t.name.replace(".q_proj.", ".other_linear."))
            for t in inspection.tensors
        ),
    )
    settings, _ = parse("sft", LORA, GOOD, {}, {})
    assert settings is not None
    assert fit(inspection, settings, 24.0, "fp32").peak == fit(renamed, settings, 24.0, "fp32").peak
    result = fit(renamed, settings, 24.0, "fp32")
    reference = fit(inspection, settings, 24.0, "fp32")
    assert result.estimate.devices[0].phases == reference.estimate.devices[0].phases


@pytest.mark.parametrize(("stored_width", "train_dtype"), [(2, "bf16"), (4, "bf16"), (2, "fp32")])
def test_qlora_loads_full_weights_before_quantization(
    model_dir: Path, stored_width: int, train_dtype: str
) -> None:
    inspection = inspect_model(model_dir)
    # A large, group-aligned embedding makes the load peak visible without allocating it.
    embedding = replace(
        inspection.tensors[0], name="model.embed_tokens.weight", shape=(1645500, 4096)
    )
    tensors = (*inspection.tensors, embedding)
    count = sum(t.numel for t in tensors)
    inspection = replace(
        inspection, tensors=tensors, param_count=count, weight_bytes=count * stored_width
    )
    settings, _ = parse("sft", QLORA, {"max_length": 1024}, {}, {})
    assert settings is not None
    result = fit(inspection, settings, 16.0, train_dtype)
    device = result.estimate.devices[0]
    load = next(p for p in device.phases if p.name == "load")
    base = next(c for c in load.components if c.name == "base weights")
    width = max(stored_width, 2 if train_dtype == "bf16" else 4)
    assert base.gib.expected == pytest.approx(count * width / 2**30)
    assert result.peak[1] >= base.gib.expected > 12
    assert result.estimate.verdict != "fits"
    assert fit(inspection, settings, 16.0, train_dtype, 12.0).estimate.verdict == "does_not_fit"


def test_validation_checks_every_explicit_eval(staged_datasets: dict[str, Path]) -> None:
    report = MlxEngine().validate(request(GOOD, staged_datasets, hardware=MAC_24GB))
    assert report.ok, report.issues
    (staged_datasets["dataset_2"] / "dataset.json").unlink()
    report = MlxEngine().validate(request(GOOD, staged_datasets, hardware=MAC_24GB))
    assert _codes(report.issues) == [("MRL-DATA-150", "/inputs/dataset_2")]


@pytest.mark.parametrize("empty", [True, False])
def test_explicit_eval_must_have_valid_examples(
    staged_datasets: dict[str, Path], empty: bool
) -> None:
    folder = staged_datasets["dataset_1"]
    writer = ShardWriter(folder)
    if not empty:
        writer.add({"messages": "not a conversation"})
    write_manifest(folder, "sft.messages.v1", writer.close())
    report = MlxEngine().validate(request(GOOD, staged_datasets, hardware=MAC_24GB))
    assert _codes(report.issues) == [("MRL-DATA-001", "/inputs/dataset_1")]
