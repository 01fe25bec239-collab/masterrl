"""The preference and near-duplicate data checks (``mrl_runtime.data.checks``)."""

from __future__ import annotations

import pytest

# The checks ship as typed source in an implicit namespace package.
from mrl_runtime.data.checks.neardup import (  # pyright: ignore[reportMissingTypeStubs]
    estimate,
    near_duplicates,
    signature,
)
from mrl_runtime.data.checks.preference import check_pairs  # pyright: ignore[reportMissingTypeStubs]


def test_preference_findings() -> None:
    rows = [
        {"prompt": "q", "chosen": "Yes, because…", "rejected": "No"},
        {"prompt": "q", "chosen": "  yes,   BECAUSE… ", "rejected": "yes, because…"},
        {"prompt": "q", "chosen": "", "rejected": "No"},
        {"prompt": "q", "chosen": "Yes, because…", "rejected": "No"},
        {"prompt": "q", "chosen": "No", "rejected": "Yes, because…"},
        {"prompt": "r", "chosen": "a", "rejected": "b", "margin": -1},
        {
            "prompt": "m",
            "chosen": [{"role": "assistant", "content": "same"}],
            "rejected": [{"role": "assistant", "content": "Same"}],
        },
    ]
    r = check_pairs(rows)
    assert r.rows == 7
    by_row = {(f.code, f.row) for f in r.findings}
    assert by_row == {
        ("identical_pair", 1),
        ("empty_side", 2),
        ("duplicate_pair", 3),
        ("contradicting_pair", 4),
        ("margin_out_of_range", 5),
        ("identical_pair", 6),
    }


def test_length_bias_needs_enough_rows() -> None:
    long_wins = [{"prompt": str(i), "chosen": "long answer", "rejected": "no"} for i in range(25)]
    assert check_pairs(long_wins).counts["length_bias"] == 1
    assert check_pairs(long_wins[:10]).counts["length_bias"] == 0
    mixed = long_wins[:12] + [
        {"prompt": f"x{i}", "chosen": "ok", "rejected": "a longer one"} for i in range(13)
    ]
    report = check_pairs(mixed)
    assert report.counts["length_bias"] == 0
    assert report.chosen_longer == pytest.approx(12 / 25)


BASE = (
    "The quick brown fox jumps over the lazy dog while the farmer watches from the old red "
    "barn near the river and the children play in the tall grass all afternoon long"
)


def test_near_duplicates_inside_and_across_sets() -> None:
    texts = [
        BASE,
        BASE.replace("afternoon", "evening"),
        "Completely different text about training reward models with human preferences.",
        BASE,
    ]
    pairs = near_duplicates(texts, threshold=0.8)
    found = {(p.first, p.second) for p in pairs}
    assert (0, 3) in found
    assert (0, 1) in found
    assert all(2 not in (p.first, p.second) for p in pairs)
    assert pairs[0].similarity == 1.0
    eval_set = ["unrelated question", BASE.upper()]
    across = near_duplicates(texts, against=eval_set, threshold=0.9)
    assert {(p.first, p.second) for p in across} == {(0, 1), (3, 1)}
    with pytest.raises(ValueError, match="threshold"):
        near_duplicates(texts, threshold=0)


def test_signatures_estimate_jaccard() -> None:
    a = signature(BASE)
    assert estimate(a, a) == 1.0
    assert estimate(a, signature("short")) < 0.1
    assert signature("hi") == signature("HI")
    assert estimate(a, ()) == 0.0
