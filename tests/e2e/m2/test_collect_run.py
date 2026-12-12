"""Check the laptop collector against the two run-history pagination contracts."""

from pathlib import Path
from runpy import run_path

import pytest

collect_pages = run_path(str(Path(__file__).parents[2] / "gpu/m2/collect_run.py"))["collect_pages"]


@pytest.mark.parametrize(
    ("endpoint", "key", "first", "second"),
    [
        ("attempts", "cursor", "a+b", "c/d"),
        ("checkpoints", "cursor", "a+b", "c/d"),
        ("policy-versions", "after", 100, 200),
        ("rollout-batches", "after", 100, 200),
    ],
)
def test_collect_history(endpoint, key, first, second):
    path = f"/runs/run_1/{endpoint}"
    pages = {
        path: ([1], first),
        f"{path}?{key}={'a%2Bb' if key == 'cursor' else '100'}": ([2], second),
        f"{path}?{key}={'c%2Fd' if key == 'cursor' else '200'}": ([3], None),
    }

    def get(url):
        items, cursor = pages.pop(url)
        return {"items": items, f"next_{key}": cursor}

    assert collect_pages(get, path, f"next_{key}") == [1, 2, 3]
    assert not pages
