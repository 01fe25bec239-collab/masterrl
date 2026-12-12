"""Manifest, lock pin, committed schema, presets and config parsing (no MLX needed)."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from mrl_adapter_mlx import MANIFEST_DIR, __version__, manifest
from mrl_adapter_mlx.config import ENGINE_MODELS, parse, schema_path, schema_text
from mrl_runtime.protocol.schemas import schema_errors

PROJECT = Path(__file__).resolve().parents[1]
SIZES = ("16gb", "24gb", "32gb", "64gb", "128gb", "192gb")


def _sft() -> dict[str, Any]:
    return next(a for a in manifest().raw["spec"]["algorithms"] if a["id"] == "sft")


def _merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7386 JSON Merge Patch."""
    if not isinstance(patch, dict):
        return patch
    out = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = _merge_patch(out.get(key), value)
    return out


def test_manifest_matches_schema_and_declares_only_sft() -> None:
    m = manifest()
    assert not schema_errors(dict(m.raw), "engine-manifest/v1")
    assert m.raw["metadata"]["version"] == __version__
    assert set(m.algorithms) == {"sft"}  # mlx-lm has no preference method to offer
    assert m.checkpoint_format == "mlx-sft-v1"
    spec = m.raw["spec"]
    assert spec["capabilities"]["quantizedTraining"] == ["mlx-4bit"]
    assert spec["hardware"]["apple_silicon"] is True
    assert spec["hardware"]["os"] == ["macos"]
    assert "mlx" in spec["exports"]
    assert "hf-safetensors" in spec["exports"]
    envs = {e["id"]: e for e in spec["runtime"]["environments"]}
    assert envs["mlx-uv"]["accelerator"] == {"vendor": "apple", "runtime": "mlx"}
    # The settings check runs processor-only, from the same lock, still on a Mac.
    assert envs["mlx-check-uv"]["accelerator"] == {"vendor": "cpu"}
    assert {e["platform"] for e in envs.values()} == {"darwin/arm64"}
    assert len({e["lockSha256"] for e in envs.values()}) == 1
    sft = _sft()
    assert sft["fidelity"] == "full"
    assert sft["maturity"] == "beta"
    assert sft["requires"]["modelFamilies"] == ["decoder"]
    assert {c["error"]["code"] for c in spec["constraints"]} == {"MRL-CAP-401"}


def test_every_environment_pins_the_current_lock() -> None:
    for env in manifest().raw["spec"]["runtime"]["environments"]:
        lock = PROJECT / env["lockfile"]
        assert hashlib.sha256(lock.read_bytes()).hexdigest() == env["lockSha256"], env["id"]


def test_lock_pins_mlx_for_macos_only() -> None:
    text = (PROJECT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "mlx"\nversion = "0.32.4"' in text
    assert 'name = "mlx-lm"\nversion = "0.32.2"' in text


def test_committed_schema_is_generated_from_the_models() -> None:
    for algorithm in ENGINE_MODELS:
        assert schema_path(algorithm).read_text(encoding="utf-8") == schema_text(algorithm), (
            "run: uv run python -m mrl_adapter_mlx.config"
        )
        ref = _sft()["config"]["schema"]
        assert (MANIFEST_DIR / ref).resolve() == schema_path(algorithm).resolve()


def test_one_preset_per_memory_size_and_only_24gb_is_tested() -> None:
    presets = {p["id"]: p for p in _sft()["config"]["presets"]}
    assert {f"mlx-{s}" for s in SIZES} <= set(presets)
    for size in SIZES:
        title = presets[f"mlx-{size}"]["title"]
        if size == "24gb":
            assert "measured at 0.5B and 256 tokens" in title
            assert title.endswith("estimated)")
        else:
            assert "(estimated)" in title
    assert presets["mlx-16gb"]["patch"]["common"]["update"]["strategy"] == "qlora"
    # bf16 LoRA on MLX diverged at 1e-4 on the M4 Pro (P40 E2E); 5e-5 trained smoothly.
    for size in SIZES:
        assert presets[f"mlx-{size}"]["patch"]["engine"]["learning_rate"] <= 5e-5


@pytest.mark.parametrize("preset", [f"mlx-{s}" for s in SIZES] + ["mlx-full-small"])
def test_every_preset_resolves_to_a_valid_config(preset: str) -> None:
    sft = _sft()
    patch = next(p for p in sft["config"]["presets"] if p["id"] == preset)["patch"]
    doc = _merge_patch({"common": {"seed": 1}, "engine": {}}, patch)
    settings, issues = parse("sft", doc["common"], doc["engine"], {}, sft["switch"])
    assert not issues
    assert settings is not None
    assert settings.strategy == doc["common"]["update"]["strategy"]


def test_schema_marks_pinned_fields_and_ui_tiers() -> None:
    schema = json.loads(schema_text("sft"))
    fields = schema["$defs"]["SftEngine"]["properties"]
    assert fields["loss_type"]["x-mrl-ui"]["pinned"] is True
    assert fields["num_train_epochs"]["x-mrl-ui"]["tier"] == "beginner"


def test_pinned_values_cannot_change() -> None:
    switch = _sft()["switch"]
    _, issues = parse("sft", {}, {"loss_type": "dft"}, {}, switch)
    assert issues
    assert issues[0].path == "/engine/loss_type"
    _, issues = parse("sft", {}, {}, {"loss_type": "dft"}, switch)
    assert issues[0].code == "MRL-CAP-012"
    _, issues = parse("sft", {}, {}, {"beta": 0.1}, switch)
    assert [(i.code, i.path) for i in issues] == [("MRL-VAL-003", "/switch/beta")]
    settings, issues = parse("sft", {}, {"loss_type": "nll"}, switch, switch)
    assert not issues
    assert settings is not None
    assert settings.engine.loss_type == "nll"


def test_engine_block_is_closed_and_common_block_is_open() -> None:
    switch = _sft()["switch"]
    _, issues = parse("sft", {}, {"learning_rat": 0.1}, {}, switch)
    assert [(i.code, i.path) for i in issues] == [("MRL-VAL-003", "/engine/learning_rat")]
    settings, issues = parse("sft", {"budget": {"hours": 2}, "seed": 4}, {}, {}, switch)
    assert not issues
    assert settings is not None
    assert settings.common.seed == 4
    assert settings.adapter  # LoRA is the default strategy


@pytest.mark.parametrize(
    ("engine", "path"),
    [
        ({"learning_rate": 0}, "/engine/learning_rate"),
        ({"max_steps": 0}, "/engine/max_steps"),
        ({"per_device_train_batch_size": True}, "/engine/per_device_train_batch_size"),
        ({"optim": "lion"}, "/engine/optim"),
        ({"quantization_bits": 3}, "/engine/quantization_bits"),
        ({"max_length": 8}, "/engine/max_length"),
    ],
)
def test_bad_engine_values_name_their_field(engine: dict[str, Any], path: str) -> None:
    _, issues = parse("sft", {}, engine, {}, _sft()["switch"])
    assert [i.path for i in issues] == [path]


def test_hostile_lora_targets_are_refused() -> None:
    common = {"update": {"strategy": "lora", "lora": {"target_modules": ["q_proj", "../x"]}}}
    _, issues = parse("sft", common, {}, {}, {})
    assert issues
    assert issues[0].path.startswith("/common/update/lora/target_modules")


def test_conflicting_step_budgets_are_refused() -> None:
    settings, issues = parse("sft", {"max_steps": 2}, {"max_steps": 4}, {}, {})
    assert settings is None
    assert [(i.code, i.path) for i in issues] == [("MRL-VAL-003", "/engine/max_steps")]


@pytest.mark.parametrize("optim", ["adam", "adafactor"])
def test_optimizers_cannot_silently_ignore_weight_decay(optim: str) -> None:
    settings, issues = parse("sft", {}, {"optim": optim, "weight_decay": 0.1}, {}, {})
    assert settings is None
    assert [(i.code, i.path) for i in issues] == [("MRL-VAL-003", "/engine/weight_decay")]
