"""The ``generate`` task (GENERATE jobs): answers from an AI provider for a list of prompts.

Inputs::

    {"provider": {…ProviderSpec}, "samples": 1, "max_tokens": 512, "temperature": 0.7,
     "system": "optional system text"}

Staged file ``prompts/prompts.jsonl``: ``{"id": "…", "prompt": "…"}`` per line (at most
:data:`MAX_PROMPTS`). Output ``generations.jsonl``: ``{"id", "sample", "completion",
"tokens_in", "tokens_out"}`` per answer, or ``{"id", "sample", "error": "<code>"}`` for a call
that failed. With more than one sample per prompt the answer cache is off, so samples are
separate requests.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.providers import ProviderClient, ProviderError
from mrl_runtime.providers.tasks import local_generate
from mrl_runtime.providers.tasks.common import (
    client_for,
    input_file,
    provider_issues,
    read_jsonl,
    run_all,
)

__all__ = ["GENERATE", "MAX_PROMPTS", "OUTPUT", "PROMPTS"]

PROMPTS = "prompts"
OUTPUT = "generations.jsonl"
MAX_PROMPTS = 20_000
MAX_SAMPLES = 8


def _number(inputs: Mapping[str, Any], name: str, default: float) -> float | None:
    v: object = inputs.get(name, default)
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return float(v)


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    if "model_version_ids" in inputs:
        return local_generate.validate(inputs, staged)
    issues = provider_issues(inputs)
    samples = _number(inputs, "samples", 1)
    if samples is None or not samples.is_integer() or not 1 <= samples <= MAX_SAMPLES:
        issues.append(Issue(TASK_INPUT_INVALID, "Samples must be 1 to 8.", path="/inputs/samples"))
    tokens = _number(inputs, "max_tokens", 512)
    if tokens is None or not tokens.is_integer() or not 1 <= tokens <= 32_768:
        issues.append(
            Issue(TASK_INPUT_INVALID, "max_tokens must be 1 to 32768.", path="/inputs/max_tokens")
        )
    temperature = _number(inputs, "temperature", 0.7)
    if temperature is None or not 0 <= temperature <= 2:
        issues.append(
            Issue(TASK_INPUT_INVALID, "Temperature must be 0 to 2.", path="/inputs/temperature")
        )
    system: object = inputs.get("system")
    if system is not None and not isinstance(system, str):
        issues.append(Issue(TASK_INPUT_INVALID, "system must be text.", path="/inputs/system"))
    if input_file(staged, PROMPTS, "prompts.jsonl") is None:
        issues.append(Issue(TASK_INPUT_INVALID, "The job has no prompts.", path="/inputs/prompts"))
    return issues


def _one(
    client: ProviderClient, settings: tuple[str | None, int, float], work: tuple[str, str, int]
) -> dict[str, Any]:
    system, max_tokens, temperature = settings
    pid, prompt, sample = work
    try:
        a = client.complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
    except ProviderError as exc:
        return {"id": pid, "sample": sample, "error": exc.code}
    return {
        "id": pid,
        "sample": sample,
        "completion": a.text,
        "tokens_in": a.tokens_in,
        "tokens_out": a.tokens_out,
    }


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    if "model_version_ids" in ctx.inputs:
        yield from local_generate.run(ctx)
        return
    path = input_file(ctx.staged_paths, PROMPTS, "prompts.jsonl")
    if path is None:
        raise ProviderError(TASK_INPUT_INVALID, "The job has no prompts.")
    samples = int(ctx.inputs.get("samples", 1))
    settings = (
        ctx.inputs.get("system"),
        int(ctx.inputs.get("max_tokens", 512)),
        float(ctx.inputs.get("temperature", 0.7)),
    )
    client = client_for(ctx.inputs, cache=samples == 1)
    prompts: list[tuple[str, str]] = []
    for row in read_jsonl(path):
        pid, prompt = row.get("id"), row.get("prompt")
        if isinstance(pid, str) and isinstance(prompt, str):
            prompts.append((pid, prompt))
        if len(prompts) >= MAX_PROMPTS:
            break
    work = [(pid, prompt, s) for pid, prompt in prompts for s in range(samples)]
    if ctx.inputs.get("probe") is True:
        if len(work) != 1:
            raise ProviderError(TASK_INPUT_INVALID, "A connection check needs one prompt.")
        result = _one(client, settings, work[0])
        if "error" in result:
            raise ProviderError(result["error"], "The provider did not answer on this machine.")
        (ctx.output_dir / OUTPUT).write_text('{"connected":true}\n', encoding="utf-8")
        yield TaskOutput(path=OUTPUT, role="data", format="jsonl")
        return
    total = len(work)
    yield Progress(step=0, total_steps=total, phase="generate")
    done = 0
    with (ctx.output_dir / OUTPUT).open("w", encoding="utf-8") as f:
        for row in run_all(
            work,
            lambda w: _one(client, settings, w),
            workers=client.spec.limits.max_concurrency,
            cancelled=ctx.cancelled,
        ):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            yield Progress(step=done, total_steps=total, phase="generate")
    yield TaskOutput(path=OUTPUT, role="data", format="jsonl")


GENERATE = BuiltinTask(
    name="generate",
    job_kind="GENERATE",
    artifact_kind="dataset",
    validate=_validate,
    run=_run,
)
