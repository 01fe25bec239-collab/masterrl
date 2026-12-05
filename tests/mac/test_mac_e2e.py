"""The Mac E2E (e2e_mac.py) under pytest, plus checks of its recorded numbers.

It needs an Apple Silicon Mac, the dev stack (`just dev`), the built binaries and the cached
Qwen2.5-0.5B-Instruct, so it runs only when asked: MRL_MAC_E2E=1. Elsewhere it skips and says
why, so `uv run --locked pytest -q tests/mac` is green on Linux CI.
"""

import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ON_MAC = sys.platform == "darwin" and platform.machine() == "arm64"
ASKED = os.environ.get("MRL_MAC_E2E") == "1"

pytestmark = [
    pytest.mark.skipif(not ON_MAC, reason="the Mac E2E needs an Apple Silicon Mac"),
    pytest.mark.skipif(
        not ASKED,
        reason="set MRL_MAC_E2E=1 to run the Mac E2E (needs `just dev`, built binaries and "
        "the cached Qwen2.5-0.5B-Instruct)",
    ),
]


@pytest.fixture(scope="module")
def summary() -> dict:
    run = subprocess.run(
        ["uv", "run", "--script", str(HERE / "e2e_mac.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    found = re.findall(r"^SUMMARY (.+)$", run.stdout, re.MULTILINE)
    assert found, f"the E2E wrote no summary:\n{run.stdout[-4000:]}\n{run.stderr[-4000:]}"
    doc = json.loads(Path(found[-1]).read_text(encoding="utf-8"))
    assert doc.get("ok"), json.dumps(doc, indent=2)[-4000:]
    return doc


def test_every_stage_holds(summary: dict) -> None:
    assert list(summary["steps"]) == [
        "stack",
        "seed",
        "import L2",
        "preflight",
        "submit",
        "checkpoint",
        "cancel",
        "resume → COMPLETED",
        "promote+merge",
        "export",
        "generate",
        "evaluate",
        "registry",
    ]


def test_resume_continues_the_loss_curve(summary: dict) -> None:
    resumed = summary["steps"]["resume → COMPLETED"]
    cancel = summary["steps"]["cancel"]
    assert resumed["first_step"] == cancel["latest_step"] + 1
    assert resumed["max_delta_vs_reference"] <= 1e-3
    assert resumed["loss_last10_mean"] < resumed["loss_first10_mean"]


def test_numbers_are_recorded(summary: dict) -> None:
    numbers = summary["numbers"]
    assert 0 < numbers["peak_memory_gib"] < 18  # within 75% of a 24 GB Mac
    assert numbers["step_time_s_median"] > 0
    assert numbers["tokens_per_second_median"] > 0
