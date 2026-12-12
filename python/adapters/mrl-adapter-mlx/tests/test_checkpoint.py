"""The mlx-sft-v1 folder: PEFT names, file copies and the resume checks (no MLX needed)."""

import json
from pathlib import Path
from typing import Any

import pytest

from mrl_adapter_mlx import checkpoint as ck

FIXED: dict[str, Any] = {
    "strategy": "lora",
    "precision": "bf16",
    "lora": {"r": 4, "alpha": 8.0, "dropout": 0.0, "target_modules": "all-linear"},
    "quantization": None,
}


def _checkpoint(
    tmp: Path, *, name: str = "ckpt", engine: str = "mlx", fmt: str = ck.FORMAT, **state: Any
) -> Path:
    path = tmp / name
    path.mkdir()
    for file in (*ck.ADAPTER_FILES, ck.OPTIMIZER):
        (path / file).write_bytes(b"x")
    doc = {"format": ck.FORMAT, "step": 4, **FIXED, **state}
    (path / ck.TRAINER_STATE).write_text(json.dumps(doc), encoding="utf-8")
    manifest = {"engine": {"name": engine, "version": "0.1.0"}, "format": fmt}
    (path / ck.CHECKPOINT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_peft_names_round_trip() -> None:
    name = "model.layers.0.self_attn.q_proj.lora_a"
    assert ck.peft_key(name) == "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    assert ck.mlx_key(ck.peft_key(name)) == name
    assert ck.mlx_key(ck.peft_key(name.replace("lora_a", "lora_b"))).endswith(".lora_b")


def test_peft_config_is_a_plain_lora() -> None:
    cfg = ck.peft_config(
        r=8, alpha=16, dropout=0.0, modules=["v_proj", "q_proj", "q_proj"], base="m"
    )
    assert cfg["peft_type"] == "LORA"
    assert cfg["target_modules"] == ["q_proj", "v_proj"]
    assert (cfg["r"], cfg["lora_alpha"]) == (8, 16)


def test_copy_files_skips_links_and_missing_names(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "secret").write_text("no", encoding="utf-8")
    (src / "vocab.json").symlink_to(tmp_path / "secret")
    assert ck.copy_files(src, out, ck.TOKENIZER_FILES) == ["tokenizer.json"]
    assert not (out / "vocab.json").exists()


def test_a_matching_checkpoint_resumes(tmp_path: Path) -> None:
    assert ck.resume_issues(_checkpoint(tmp_path), FIXED) == []


def test_another_engines_checkpoint_is_refused(tmp_path: Path) -> None:
    [issue] = ck.resume_issues(_checkpoint(tmp_path, engine="trl", fmt="hf-trainer-v1"), FIXED)
    assert issue.code == "MRL-CAP-020"
    assert "trl" in issue.message


def test_a_checkpoint_without_training_state_is_refused(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path)
    (path / ck.OPTIMIZER).unlink()
    [issue] = ck.resume_issues(path, FIXED)
    assert issue.code == "MRL-CAP-251"
    assert ck.OPTIMIZER in issue.message
    full = {**FIXED, "strategy": "full"}
    [issue] = ck.resume_issues(_checkpoint(tmp_path, name="full", **full), full)
    assert "model.safetensors" in issue.message


@pytest.mark.parametrize(
    ("changed", "key"),
    [
        ({"precision": "fp32"}, "precision"),
        ({"lora": {**FIXED["lora"], "r": 8}}, "lora"),
        ({"plan": {"examples": 10, "batch_size": 2, "accumulation": 1, "seed": 1}}, "plan"),
    ],
)
def test_changed_settings_are_named(tmp_path: Path, changed: dict[str, Any], key: str) -> None:
    path = _checkpoint(
        tmp_path, plan={"examples": 10, "batch_size": 4, "accumulation": 1, "seed": 1}
    )
    [issue] = ck.resume_issues(path, {**FIXED, **changed})
    assert issue.code == "MRL-CAP-251"
    assert key in issue.message


def test_keys_the_caller_does_not_know_yet_are_not_compared(tmp_path: Path) -> None:
    path = _checkpoint(
        tmp_path, plan={"examples": 10, "batch_size": 4, "accumulation": 1, "seed": 1}
    )
    assert ck.resume_issues(path, FIXED) == []  # validate() has no batch plan yet


@pytest.mark.parametrize("state", ["not json", json.dumps({"format": "x", "step": 1}),
                                   json.dumps({"format": ck.FORMAT, "step": -1}),
                                   json.dumps({"format": ck.FORMAT, "step": True})])  # fmt: skip
def test_unreadable_or_foreign_state_is_refused(tmp_path: Path, state: str) -> None:
    path = _checkpoint(tmp_path)
    (path / ck.TRAINER_STATE).write_text(state, encoding="utf-8")
    [issue] = ck.resume_issues(path, FIXED)
    assert issue.code == "MRL-CAP-251"
