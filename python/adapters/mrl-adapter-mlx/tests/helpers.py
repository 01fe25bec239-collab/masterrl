"""Test helpers: one in-process attempt of the real engine against the FakeAgent."""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrl_adapter_mlx import manifest
from mrl_adapter_mlx.engine import MlxEngine
from mrl_runtime.adapter import HardwareProfile, ResolvedConfig, ValidationRequest
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import AttemptResult, Control, job_spec, run_in_process

DATASETS = Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "datasets"
# Full fine-tune of the tiny model: the loss falls fast and a step takes milliseconds.
FAST: dict[str, Any] = {
    "learning_rate": 0.003,
    "per_device_train_batch_size": 8,
    "max_length": 128,
    "logging_steps": 1,
    "warmup_ratio": 0.1,
}
FULL = {"seed": 3, "update": {"strategy": "full"}}
LORA = {"seed": 3, "update": {"strategy": "lora", "lora": {"r": 4, "alpha": 8}}}
QLORA = {"seed": 3, "update": {"strategy": "qlora", "lora": {"r": 4, "alpha": 8}}}


def attempt(  # noqa: PLR0913 (keyword-only job settings)
    tmp: Path,
    algorithm: str,
    engine: Mapping[str, Any],
    staged: Mapping[str, Path],
    *,
    common: Mapping[str, Any] = FULL,
    control: Control | None = None,
    dry_run: bool = False,
    **extra: Any,
) -> AttemptResult:
    """One attempt of the real `mlx` engine, in this process, against the FakeAgent."""
    staging = tmp / f"attempt-{len(list(tmp.glob('attempt-*')))}"
    staging.mkdir(parents=True)
    script = AgentScript(
        job_spec=job_spec(algorithm, engine, common=common, **extra),
        staging_dir=staging,
        staged_paths={k: str(v) for k, v in staged.items()},
        dry_run=dry_run,
    )
    return asyncio.run(run_in_process(MlxEngine(), manifest(), script, control=control))


def request(
    engine: Mapping[str, Any],
    staged: Mapping[str, Path],
    *,
    common: Mapping[str, Any] = FULL,
    hardware: HardwareProfile | None = None,
    **raw: Any,
) -> ValidationRequest:
    """A validate() request for `sft` with these blocks and staged inputs."""
    cfg = ResolvedConfig("sft", dict(common), dict(engine), {}, {"algorithm": "sft", **raw})
    return ValidationRequest(cfg, dict(staged), hardware or HardwareProfile())


def issue_codes(run: AttemptResult) -> list[str]:
    return [i.code for i in run.prepared.issues] if run.prepared else []
