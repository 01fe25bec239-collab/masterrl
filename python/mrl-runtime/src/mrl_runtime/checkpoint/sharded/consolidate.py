"""Build a Transformers folder from a verified sharded SFT checkpoint."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from mrl_runtime.adapter import Issue, Progress
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.checkpoint.sharded import INDEX, WEIGHTS, materialize
from mrl_runtime.errors import TASK_INPUT_INVALID


def validate(_inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    root = staged.get("checkpoint")
    if root is None or not (root / INDEX).is_file():
        return [Issue(TASK_INPUT_INVALID, "Choose a sharded training checkpoint.")]
    return []


def run(ctx: TaskContext) -> Iterator[TaskEvent]:
    if ctx.cancelled():
        return
    yield Progress(0, 1, phase="consolidate")
    names = materialize(ctx.staged_paths["checkpoint"], ctx.output_dir / "model")
    for name in names:
        if ctx.cancelled():
            return
        yield TaskOutput(f"model/{name}", "weights" if name == WEIGHTS else "config")
    yield Progress(1, 1, phase="consolidate")


CONSOLIDATE = BuiltinTask("consolidate", "CONVERT", "model", validate, run)
