"""The offline branch of the production generate task, using real tiny HF weights."""

import importlib
import json
from pathlib import Path

import make_fixtures
import pytest

from mrl_runtime.builtin.tasks import TaskContext, TaskOutput
from mrl_runtime.providers.tasks.generate import GENERATE


@pytest.mark.parametrize(("models", "samples"), [(1, 2), (2, 1)])
def test_local_generation(tmp_path: Path, models: int, samples: int) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    make_fixtures.build_models(tmp_path)
    model = tmp_path / "tiny-llama"
    (tmp_path / "prompts.jsonl").write_text('"one two"\n"three four"\n', encoding="utf-8")
    versions = ["mv_a", "mv_b"][:models]
    inputs = {
        "model_version_ids": versions,
        "seed": 21,
        "temperature": 0.8,
        "samples": samples,
        "prompts": 2,
        "max_tokens": 6,
    }
    staged = {"prompts": tmp_path, "model": model}
    if models == 2:
        assert GENERATE.validate(inputs, staged)
        staged["model_b"] = model
    assert not GENERATE.validate(inputs, staged)
    assert GENERATE.validate(inputs | {"provider": {}}, staged)
    assert GENERATE.validate(inputs | {"samples": 99}, staged)
    ctx = TaskContext(inputs, staged, tmp_path, lambda: False)
    paths = [e.path for e in GENERATE.run(ctx) if isinstance(e, TaskOutput)]
    assert paths == ["generations.jsonl", "generations.parquet"]
    rows = [json.loads(line) for line in (tmp_path / paths[0]).read_bytes().splitlines()]
    assert len(rows) == 4
    assert {(r["prompt"], r["model"], r["sample"]) for r in rows} == {
        (n, i, j) for n in range(2) for i in range(models) for j in range(samples)
    }
    pq = importlib.import_module("pyarrow.parquet")
    table = pq.read_table(tmp_path / paths[1])
    assert table.column_names == [
        "prompt",
        "model",
        "sample",
        "completion",
        "model_version_id",
        "tokens",
        "finish",
    ]
    assert all(not field.nullable for field in table.schema)
    assert table.to_pylist() == [row | {"model_version_id": versions[row["model"]]} for row in rows]
    assert all(r["completion"].strip() and "\x00" not in r["completion"] for r in rows)
