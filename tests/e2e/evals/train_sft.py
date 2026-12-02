"""Runs a short full SFT of tiny-llama on the SFT fixture (in the TRL environment) and copies
its final committed checkpoint to the folder given as the only argument.

uv run --project python/adapters/mrl-adapter-trl --locked python tests/e2e/evals/train_sft.py OUT
"""

# pyright: reportMissingImports=false

import asyncio
import shutil
import sys
import tempfile
from pathlib import Path

from mrl_adapter_trl import manifest
from mrl_adapter_trl.sft import TrlSftEngine
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import job_spec, run_in_process

ROOT = Path(__file__).resolve().parents[3]
STEPS = 40


def main(out: Path) -> int:
    staged = {
        "model": str(ROOT / "tests/fixtures/models/.cache/tiny-llama"),
        "train": str(ROOT / "tests/fixtures/datasets/sft.messages.v1.jsonl"),
    }
    engine = {
        "learning_rate": 0.003,
        "per_device_train_batch_size": 8,
        "max_length": 128,
        "logging_steps": 5,
        "warmup_ratio": 0.1,
        "max_steps": STEPS,
        "save_steps": 1000,
    }
    with tempfile.TemporaryDirectory() as tmp:
        script = AgentScript(
            job_spec=job_spec("sft", engine, common={"seed": 3, "update": {"strategy": "full"}}),
            staging_dir=Path(tmp),
            staged_paths=staged,
        )
        result = asyncio.run(run_in_process(TrlSftEngine(), manifest(), script))
        report = result.exit_report
        if report is None or report.kind != pb.EXIT_KIND_COMPLETED:
            print(f"training did not complete: {report}", file=sys.stderr)
            return 1
        _, step, where = max(result.committed(), key=lambda c: c[1])
        shutil.copytree(where, out)
        print(f"step {step}: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
