"""Before/after evaluation with the real P32 `lmeval` engine, in process (the harness against
the FakeAgent), as `tests/e2e/evals/m1_before_after.py` does. The Mac E2E uses it when the
platform can't install the lm-eval environment on the node (see `e2e_mac.Run.evaluate`).

Scores `base` (subject `model`) and `trained` (subject `subject`, full weights) on the same
eval.v1 items, pairs them and computes the loss change exactly as the server does
(mrl_runtime.evals.stats). Run from the lm-eval environment:

    uv run --project python/adapters/mrl-adapter-lmeval --locked \
        python tests/mac/lmeval_pair.py <base> <trained> <eval.v1.jsonl> <out.json>
"""

# pyright: reportMissingImports=false

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/adapters/mrl-adapter-lmeval/tests"))

from helpers import EVR, attempt, samples, stage, suite  # noqa: E402

from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb  # noqa: E402
from mrl_runtime.evals.stats import paired, seed_of  # noqa: E402
from mrl_runtime.testkit import runner  # noqa: E402

TASK = {
    "id": "repeat",
    "provider": "custom",
    "input": "dataset_0",
    "metrics": [{"name": "loss"}, {"name": "exact_match"}],
    "primary_metric": "loss",
}
MIN_PAIRED = 20
# A 0.5B model scores 50 items on the CPU in a few minutes; the harness default is 60 s.
TIMEOUT_S = 1800.0


def _evaluate(tmp: Path, staged: dict[str, Path], subject: str) -> list[tuple[str, float]]:
    engine = {"evaluation_id": EVR, "subject": subject, "suite": suite([TASK], min_paired=20)}
    run = attempt(tmp, engine, staged)
    report = run.exit_report
    if report is None or report.kind != pb.EXIT_KIND_COMPLETED:
        raise SystemExit(f"the {subject} evaluation did not complete: {report}")
    _, _, final = max(run.committed(), key=lambda c: c[1])
    return [(str(r["sample_id"]), float(r["scores"]["loss"])) for r in samples(final)]


def main(base: Path, trained: Path, items: Path, out: Path) -> None:
    """Writes the paired loss change of `trained` against `base` to `out`."""
    runner.IN_PROCESS_TIMEOUT_S = TIMEOUT_S
    records = [json.loads(x) for x in items.read_text(encoding="utf-8").splitlines() if x]
    with tempfile.TemporaryDirectory(prefix="mac-lmeval-") as tmp_dir:
        tmp = Path(tmp_dir)
        data = stage(tmp / "dataset_0", records)
        before = _evaluate(tmp, {"model": base, "dataset_0": data}, "model")
        after = _evaluate(tmp, {"model": base, "subject": trained, "dataset_0": data}, "subject")
    result = paired(
        after,
        before,
        higher_is_better=False,
        min_paired=MIN_PAIRED,
        resamples=2000,
        seed=seed_of(f"{EVR}\nrepeat\nloss"),
    )
    summary = {
        "n": result.n_paired,
        "loss_before": result.baseline,
        "loss_after": result.candidate,
        "delta": result.delta.mean,
        "delta_95": [result.delta.lo, result.delta.hi],
        "verdict": result.verdict,
    }
    out.write_text(json.dumps(summary), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*(Path(a) for a in sys.argv[1:]))
