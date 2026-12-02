"""M1 before/after (P32): tiny-llama before and after a short SFT, on CPU.

The SFT runs in the TRL environment (train_sft.py); both evaluations run the real `lmeval`
engine through the harness against the FakeAgent: one on the base model (subject `model`),
one on the SFT checkpoint (subject `subject`). The same eval.v1 items are paired and the mean
loss change gets a 95% bootstrap interval, computed exactly as the server does
(mrl_runtime.evals.stats). Run from the lm-eval environment:

    cd python/adapters/mrl-adapter-lmeval && uv run pytest ../../../tests/e2e/evals -q
"""

# pyright: reportMissingImports=false

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/adapters/mrl-adapter-lmeval/tests"))

from helpers import EVR, TINY, attempt, fixture, samples, stage, suite  # noqa: E402

from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb  # noqa: E402
from mrl_runtime.evals.stats import paired, seed_of  # noqa: E402

TASK = {
    "id": "repeat",
    "provider": "custom",
    "input": "dataset_0",
    "metrics": [{"name": "loss"}, {"name": "token_f1"}, {"name": "exact_match"}],
    "primary_metric": "loss",
}


def _evaluate(tmp: Path, staged: dict[str, Path], subject: str) -> list[dict[str, object]]:
    engine = {"evaluation_id": EVR, "subject": subject, "suite": suite([TASK], min_paired=20)}
    run = attempt(tmp, engine, staged)
    report = run.exit_report
    assert report is not None
    assert report.kind == pb.EXIT_KIND_COMPLETED, report
    _, _, final = max(run.committed(), key=lambda c: c[1])
    return samples(final)


@pytest.mark.skipif(not TINY.is_dir(), reason="run tools/fixtures/make_fixtures.py first")
def test_sft_lowers_the_loss_with_an_interval_that_excludes_no_change(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sft-checkpoint"
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    done = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(ROOT / "python/adapters/mrl-adapter-trl"),
            "--locked",
            "python",
            str(Path(__file__).with_name("train_sft.py")),
            str(checkpoint),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = stage(tmp_path / "dataset_0", fixture())
    before = _evaluate(tmp_path, {"model": TINY, "dataset_0": data}, "model")
    after = _evaluate(
        tmp_path, {"model": TINY, "subject": checkpoint, "dataset_0": data}, "subject"
    )
    again = _evaluate(tmp_path, {"model": TINY, "dataset_0": data}, "model")
    assert again == before, "the same model and suite give the same per-item results"
    assert len(before) == len(after) == 50

    def loss(rows: list[dict[str, object]]) -> list[tuple[str, float]]:
        return [(str(r["sample_id"]), float(r["scores"]["loss"])) for r in rows]  # type: ignore[index]

    result = paired(
        loss(after),
        loss(before),
        higher_is_better=False,
        min_paired=20,
        resamples=2000,
        seed=seed_of(f"{EVR}\nrepeat\nloss"),
    )
    print(
        f"loss before {result.baseline:.3f}, after {result.candidate:.3f}, change "
        f"{result.delta.mean:.3f} [{result.delta.lo:.3f}, {result.delta.hi:.3f}], "
        f"n={result.n_paired}"
    )
    assert result.n_paired == 50
    assert result.delta.hi < 0, "the 95% interval of the loss change is entirely below 0"
    assert result.verdict == "better"
