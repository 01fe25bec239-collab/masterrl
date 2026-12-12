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


@pytest.fixture(scope="module")
def summary() -> dict:
    if not ON_MAC:
        pytest.skip("the Mac E2E needs an Apple Silicon Mac")
    if not ASKED:
        pytest.skip("set MRL_MAC_E2E=1 to run the Mac E2E (needs the dev stack and cached model)")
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
    assert run.returncode == 0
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
    evaluation = summary["steps"]["evaluate"]
    assert evaluation["evaluation"] != evaluation["baseline"]
    assert evaluation["candidate_loss"] >= 0
    assert evaluation["baseline_loss"] >= 0


def test_resume_continues_the_loss_curve(summary: dict) -> None:
    resumed = summary["steps"]["resume → COMPLETED"]
    cancel = summary["steps"]["cancel"]
    assert resumed["first_step"] == cancel["latest_step"] + 1
    assert resumed["max_delta_vs_reference"] == 0
    assert resumed["loss_last10_mean"] < resumed["loss_first10_mean"]


def test_numbers_are_recorded(summary: dict) -> None:
    numbers = summary["numbers"]
    assert 0 < numbers["peak_memory_gib"] < 18  # within 75% of a 24 GB Mac
    assert numbers["step_time_s_median"] > 0
    assert numbers["tokens_per_second_median"] > 0


@pytest.mark.parametrize("state", ["READY", "FAILED"])
def test_evaluation_reads_p32_state_and_results(tmp_path: Path, monkeypatch, state: str) -> None:
    monkeypatch.syspath_prepend(str(HERE))
    from e2e_mac import MacRun, MacStack  # noqa: PLC0415

    class EvaluationStack(MacStack):
        def api(self, method, path, body=None, key=None, ok=(200, 201, 202, 204)):
            return {
                "/evaluations/evr_candidate": {"state": state, "state_reason": "install failed"},
                "/evaluations/evr_candidate/results": [
                    {"metric": "loss", "primary": True, "n": 50, "value": 1.5},
                ],
                "/projects/prj_test/evaluations?model_version=mv_candidate": {
                    "items": [{"id": "evr_candidate"}],
                },
            }[path]

        @staticmethod
        def wait(check, seconds, what, every=1.0):
            result = check()
            assert result, "terminal evaluation state must stop polling"
            return result

    run = MacRun(EvaluationStack(work=tmp_path, db_name="mac-eval-contract"))
    if state == "READY":
        assert run.evaluation_loss("prj_test", "evr_candidate", "mv_candidate") == 1.5
    else:
        with pytest.raises(RuntimeError, match="install failed"):
            run.evaluation_loss("prj_test", "evr_candidate", "mv_candidate")


@pytest.mark.parametrize("defect", ["late", "missing", "duplicate", "nonfinite", "gap", "none"])
def test_resume_checks_the_entire_reference(monkeypatch, defect: str) -> None:
    monkeypatch.syspath_prepend(str(HERE))
    from e2e_mac import MAX_STEPS, compare_losses  # noqa: PLC0415

    reference = [(step, 1.0) for step in range(1, MAX_STEPS + 1)]
    resumed = reference[20:]
    if defect == "none":
        assert compare_losses(resumed, reference, 20) == 0
        return
    if defect == "late":
        resumed[-1] = (MAX_STEPS, 1.0001)
    elif defect == "gap":
        resumed.pop()
    elif defect == "missing":
        reference.pop()
    elif defect == "duplicate":
        reference.append(reference[-1])
    else:
        reference[-1] = (MAX_STEPS, float("nan"))
    with pytest.raises(RuntimeError, match="loss"):
        compare_losses(resumed, reference, 20)
