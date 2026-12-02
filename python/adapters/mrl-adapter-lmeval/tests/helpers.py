"""Test helpers: staged eval.v1 datasets and one in-process attempt of the real engine."""

# pyright: reportMissingImports=false

import asyncio
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from mrl_adapter_lmeval import manifest
from mrl_adapter_lmeval.engine import LmEvalEngine
from mrl_runtime.data.adapter import ShardWriter, write_manifest
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import AttemptResult, Control, job_spec, run_in_process

ROOT = Path(__file__).resolve().parents[4]
DATASETS = ROOT / "tests" / "fixtures" / "datasets"
TINY = ROOT / "tests" / "fixtures" / "models" / ".cache" / "tiny-llama"
EVR = "evr_01JD8X3F4G5H6J7K8M9N0PQRST"


def stage(folder: Path, records: Iterable[Mapping[str, Any]], split: str = "test") -> Path:
    """A staged eval.v1 dataset version folder (what P27 stages as `dataset_<n>`)."""
    folder.mkdir(parents=True, exist_ok=True)
    writer = ShardWriter(folder)
    for r in records:
        writer.add(dict(r), split)
    write_manifest(folder, "eval.v1", writer.close())
    return folder


def fixture(name: str = "eval.v1.jsonl") -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATASETS / name).read_text(encoding="utf-8").splitlines()]


def suite(tasks: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    s: dict[str, Any] = {
        "schema_version": "eval-suite/v1",
        "tasks": tasks,
        "generation": {
            "max_new_tokens": 8,
            "temperature": 0.0,
            "seed": 0,
            "use_chat_template": True,
        },
        "limits": {"max_samples": 500, "batch_size": 8, "checkpoint_every": 200},
        "min_paired": 10,
    }
    s.update(over)
    return s


def attempt(
    tmp: Path,
    engine: Mapping[str, Any],
    staged: Mapping[str, Path],
    *,
    control: Control | None = None,
    resume_from: Path | None = None,
) -> AttemptResult:
    """One attempt of the real `lmeval` engine against the FakeAgent."""
    staging = tmp / f"attempt-{len(list(tmp.glob('attempt-*')))}"
    staging.mkdir(parents=True)
    paths = {k: str(v) for k, v in staged.items()}
    if resume_from is not None:
        paths["resume_from"] = str(resume_from)
    spec = job_spec("eval", engine, common={"seed": 0}, job_kind="EVAL")
    script = AgentScript(job_spec=spec, staging_dir=staging, staged_paths=paths)
    return asyncio.run(run_in_process(LmEvalEngine(), manifest(), script, control=control))


def samples(folder: Path) -> list[dict[str, Any]]:
    return [
        json.loads(x) for x in (folder / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
