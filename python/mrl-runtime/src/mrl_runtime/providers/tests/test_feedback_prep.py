"""Production DATA_PREP checks on feedback rows, including bounded MinHash samples."""

import json
from pathlib import Path
from typing import Any

import pytest

from mrl_runtime.builtin.data_prep import DATA_PREP
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.data.checks.prep import SAMPLE
from mrl_runtime.data.validate import text_hash


def _prep(root: Path, schema: str, splits: dict[str, list[dict[str, Any]]], **extra: Any) -> Any:
    src = root / "source"
    src.mkdir()
    for split, rows in splits.items():
        (src / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    staged = {"source": src, "against_0": root / "against_0"}
    inputs = {"schema_id": schema, **extra}
    out = root / "outputs"
    assert DATA_PREP.validate(inputs, staged) == []
    list(DATA_PREP.run(TaskContext(inputs, staged, out, lambda: False)))
    return json.loads((out / "validation_report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("schema", ["pref.pairwise.v1", "rm.pairwise.v1"])
def test_production_pair_checks(tmp_path: Path, schema: str) -> None:
    row = {"prompt": "q", "chosen": "yes", "rejected": "no"}
    report = _prep(
        tmp_path,
        schema,
        {
            "train": [
                row,
                row,
                row | {"chosen": "no", "rejected": "yes"},
                row | {"chosen": " NO "},
                row | {"chosen": "  "},
                row | {"chosen": [{"role": "assistant", "content": "yes"}]},
            ]
        },
    )
    assert report["passed"] is False
    assert report["invalid"] == 3
    assert report["duplicates"] == 1
    assert report["preference"]["counts"]["duplicate_pair"] == 1
    assert report["preference"]["counts"]["contradicting_pair"] == 1
    assert report["preference"]["counts"]["identical_pair"] == 1


def test_kto_balance(tmp_path: Path) -> None:
    report = _prep(
        tmp_path,
        "pref.unpaired.v1",
        {"train": [{"prompt": "q", "completion": "yes", "label": True}]},
    )
    assert report["passed"]
    assert report["preference"]["class_imbalance"]


def test_sampled_splits_and_full_exact_leakage(tmp_path: Path) -> None:
    base = " ".join(f"word{n}" for n in range(100))
    near = base.replace("word99", "changed")
    holdout = tmp_path / "against_0"
    holdout.mkdir()
    (holdout / "content_hashes.txt").write_text(text_hash(base) + "\n", encoding="utf-8")
    (holdout / "00000.jsonl").write_text(json.dumps({"input": base}), encoding="utf-8")
    row = {"chosen": "yes", "rejected": "no"}
    train = [row | {"prompt": f"unique {n}"} for n in range(SAMPLE)]
    train.append(row | {"prompt": base})
    report = _prep(
        tmp_path,
        "pref.pairwise.v1",
        {
            "train": train,
            "validation": [row | {"prompt": near}],
            "test": [row | {"prompt": base, "chosen": "also"}],
        },
        against={"against_0": "holdout"},
        eval_schemas={"against_0": "eval.v1"},
    )
    assert report["leakage"]["holdout"]["records"] == 2
    assert report["minhash"]["holdout"]["sampled_rows"] == SAMPLE + 2
    assert report["minhash"]["holdout"]["records"] == 2
    assert report["checks"]["minhash"] == "sampled"
    cross = report["near_duplicates"]["comparisons"]
    assert len(cross) == 3
    assert any(set(c["splits"]) == {"test", "validation"} and c["pairs"] for c in cross)
    assert len((tmp_path / "outputs/minhash.jsonl").read_bytes().splitlines()) == SAMPLE + 2


def test_single_split_preference_near_duplicate_and_threshold(tmp_path: Path) -> None:
    prompt = " ".join(f"word{n}" for n in range(100))
    rows = [
        {"prompt": q, "chosen": "a", "rejected": "b"}
        for q in (prompt, prompt.replace("word99", "changed"))
    ]
    for threshold, count in [(0.85, 1), (1.0, 0)]:
        root = tmp_path / str(threshold)
        root.mkdir()
        report = _prep(root, "pref.pairwise.v1", {"train": rows}, minhash_threshold=threshold)
        assert report["near_duplicates"]["within"][0]["pairs"] == count
