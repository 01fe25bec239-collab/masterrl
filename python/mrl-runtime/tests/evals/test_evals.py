"""mrl_runtime.evals: metrics, the eval.v1 item model, results files and statistics."""

import json
import math
from pathlib import Path

import pytest

from mrl_runtime.data.adapter import DatasetAdapter, ShardWriter, write_manifest
from mrl_runtime.evals import metrics as m
from mrl_runtime.evals.items import item, items
from mrl_runtime.evals.results import Scored, resume, write
from mrl_runtime.evals.stats import SplitMix, bootstrap, paired, seed_of

FIXTURE = Path(__file__).parent / "fixtures" / "stats.json"


@pytest.mark.parametrize(
    ("name", "answer", "reference", "params", "want"),
    [
        ("exact_match", " Paris ", "Paris", {}, 1.0),
        ("exact_match", "paris", "Paris", {}, 0.0),
        ("exact_match", "paris", "Paris", {"ignore_case": True}, 1.0),
        ("exact_match", "Café", "Café", {}, 1.0),  # NFC
        ("normalized_match", "The  Paris!", "paris", {}, 1.0),
        ("contains", "It is Paris, France", "paris", {"ignore_case": True}, 1.0),
        ("contains", "anything", "", {}, 0.0),
        ("regex", "Answer: yes", "", {"pattern": r"\byes\b"}, 1.0),
        ("regex", "YES", "", {"pattern": "yes", "ignore_case": True}, 1.0),
        ("numeric_tolerance", "so it is 3,001.5 total", "3001.4", {"abs": 0.2}, 1.0),
        ("numeric_tolerance", "about 105", "100", {"rel": 0.04}, 0.0),
        ("numeric_tolerance", "no number", "1", {"abs": 10}, 0.0),
        ("token_f1", "the cat sat", "a cat sat down", {}, 0.8),
        ("token_f1", "", "", {}, 1.0),
        ("rouge_l", "w x y z", "w y z", {}, 2 * (3 / 4) * 1.0 / (3 / 4 + 1.0)),
        ("bleu", "the quick brown fox jumps", "the quick brown fox jumps", {}, 1.0),
        ("bleu", "dog", "the quick brown fox", {}, 0.0),
    ],
)
def test_builtin_metrics(
    name: str, answer: str, reference: str, params: dict[str, object], want: float
) -> None:
    assert m.score(name, answer, reference, params) == pytest.approx(want)


def test_the_metric_list_matches_the_server() -> None:
    server = (Path(__file__).parents[4] / "crates/mrl-server/src/modules/evals/spec.rs").read_text()
    for name in [*m.METRICS, *m.MODEL_METRICS, *m.CHOICE_METRICS]:
        assert f'name: "{name}"' in server, name


def test_statistics_match_the_shared_fixture_bit_for_bit() -> None:
    doc = json.loads(FIXTURE.read_text())
    for case in doc["splitmix"]:
        r = SplitMix(case["seed"])
        assert [str(r.next_u64()) for _ in range(3)] == case["first"]
    for case in doc["seeds"]:
        assert str(seed_of(case["text"])) == case["seed"]
    for case in doc["bootstrap"]:
        i = bootstrap(case["values"], case["resamples"], int(case["seed"]))
        assert i is not None
        assert (i.mean, i.lo, i.hi) == (case["mean"], case["lo"], case["hi"])


def test_paired_comparison() -> None:
    base = [(f"s{i}", 1.0) for i in range(30)]
    lower = [(f"s{i}", 0.5) for i in range(30)]
    p = paired(lower, base, higher_is_better=False, min_paired=20, resamples=300, seed=1)
    assert (p.verdict, p.n_paired, p.delta.mean) == ("better", 30, -0.5)
    few = paired(lower[:5], base, higher_is_better=False, min_paired=20, resamples=300, seed=1)
    assert few.verdict == "inconclusive"
    assert bootstrap([], 10, 0) is None
    assert bootstrap([math.nan], 10, 0) is None


def test_items_read_text_messages_ids_and_choices(tmp_path: Path) -> None:
    rec = {
        "input": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ],
        "reference": "b",
        "meta": {"id": 7, "choices": ["a", "b"]},
    }
    it = item(rec, 3)
    assert (it.sample_id, it.text, it.choices, it.reference) == ("7", "hi", ("a", "b"), "b")
    assert item({"input": "x"}, 4).sample_id == "item-000004"
    writer = ShardWriter(tmp_path)
    for i in range(3):
        writer.add({"input": f"train {i}"}, "train")
    writer.add({"input": "test 0"}, "test")
    write_manifest(tmp_path, "eval.v1", writer.close())
    got = [x.text for x in items(DatasetAdapter(tmp_path), 3)]
    assert got == ["test 0", "train 0", "train 1"], "test split first, then the limit"


def test_results_round_trip_and_resume_only_the_same_evaluation(tmp_path: Path) -> None:
    rows = [
        Scored("t", f"s{i}", i, "in", "ref", "out", {"exact_match": float(i % 2)}) for i in range(4)
    ]
    means = write(tmp_path / "c", "evr_A", rows, final=True, versions={"lm-eval": "0.4.13"})
    assert means == {"t": {"exact_match": 0.5}}
    assert json.loads((tmp_path / "c" / "results.json").read_text())["items"] == {"t": 4}
    assert resume(tmp_path / "c", "evr_A") == rows
    assert resume(tmp_path / "c", "evr_B") == [], "another evaluation's progress is ignored"
    assert resume(None, "evr_A") == []
    with pytest.raises(ValueError, match="not finite"):
        write(
            tmp_path / "d",
            "evr_A",
            [Scored("t", "s", 0, "", None, "", {"loss": math.inf})],
            final=False,
            versions={},
        )
