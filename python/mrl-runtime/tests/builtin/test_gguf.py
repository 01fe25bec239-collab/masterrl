"""Offline export checks reject untrusted inputs before starting external tools."""

import json
from pathlib import Path

import make_fixtures
import pytest

from mrl_runtime.builtin import discover_tasks, load_builtin_manifest
from mrl_runtime.builtin.gguf import CONVERT
from mrl_runtime.builtin.quantize import QUANTIZE
from mrl_runtime.builtin.tasks import TaskContext


def test_tasks_require_data_prep():
    tasks, errors = discover_tasks()
    assert not errors
    assert tasks["gguf"] is CONVERT
    assert tasks["quantize"] is QUANTIZE
    for task in (CONVERT, QUANTIZE):
        assert load_builtin_manifest().job_kinds[task.job_kind].sandbox == "data_prep"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    make_fixtures.build_models(tmp_path)
    return tmp_path / "tiny-llama"


def test_cancel_does_not_publish_files(source: Path, tmp_path: Path):
    out = tmp_path / "out"
    for task, fmt in ((CONVERT, "f16"), (QUANTIZE, "q4_0"), (QUANTIZE, "q8_0")):
        ctx = TaskContext({"format": fmt}, {"model": source}, out, lambda: True)
        assert not task.validate(ctx.inputs, ctx.staged_paths)
        assert not list(task.run(ctx))
        assert not out.exists()


@pytest.mark.parametrize("field", ["auto_map", "tokenizer_file", "model_file", "vocab_file"])
def test_rejects_dynamic_loads(source: Path, field: str):
    file = source / "tokenizer_config.json"
    doc = json.loads(file.read_text(encoding="utf-8"))
    doc[field] = "../untrusted"
    file.write_text(json.dumps(doc), encoding="utf-8")
    assert CONVERT.validate({"format": "f16"}, {"model": source})


def test_rejects_unsafe_format_and_extra_files(source: Path):
    assert QUANTIZE.validate({"format": "--help"}, {"model": source})
    assert CONVERT.validate({"format": "f16", "path": "../bad"}, {"model": source})
    (source / "pytorch_model.bin").write_bytes(b"pickle")
    assert CONVERT.validate({"format": "f16"}, {"model": source})
