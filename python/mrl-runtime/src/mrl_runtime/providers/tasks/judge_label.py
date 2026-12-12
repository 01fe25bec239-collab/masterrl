"""The ``judge_label`` task (GENERATE jobs): an AI provider labels pairwise feedback items.

Inputs (written by the core's feedback module)::

    {"provider": {…ProviderSpec}, "template": "<the judge template>",
     "template_version": 1, "max_tokens": 8}

Staged file ``items/items.jsonl``: ``{"item": "fbi_…", "prompt", "a", "b"}`` per line.

Each pair is asked twice, with the answers as (a, b) and as (b, a). The output
``labels.jsonl`` holds the raw replies, ``{"item", "ab", "ba"}`` (each clipped to 64
characters), or ``{"item", "error": "<code>"}`` when a call failed. The core reads the replies
with its own rules: a label counts only when both orders agree, so a judge that favours a
position, or follows an answer telling it what to reply, is dropped there.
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
from mrl_runtime.providers.judge import TEMPLATE_VERSION, fill
from mrl_runtime.providers.tasks.common import (
    client_for,
    input_file,
    provider_issues,
    read_jsonl,
    run_all,
)

__all__ = ["ITEMS", "JUDGE_LABEL", "OUTPUT", "label_one"]

ITEMS = "items"
OUTPUT = "labels.jsonl"
MAX_REPLY = 64
_SLOTS = ("{prompt}", "{first}", "{second}")


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    issues = provider_issues(inputs)
    template: object = inputs.get("template")
    if not isinstance(template, str) or not all(s in template for s in _SLOTS):
        issues.append(
            Issue(
                TASK_INPUT_INVALID,
                "The judge template must contain {prompt}, {first} and {second}.",
                path="/inputs/template",
            )
        )
    if inputs.get("template_version") != TEMPLATE_VERSION:
        issues.append(
            Issue(
                TASK_INPUT_INVALID,
                f"This runtime reads judge template version {TEMPLATE_VERSION}.",
                path="/inputs/template_version",
                hint="Update the MasterRL runtime on this machine.",
            )
        )
    if input_file(staged, ITEMS, "items.jsonl") is None:
        issues.append(
            Issue(TASK_INPUT_INVALID, "The job has no items to label.", path="/inputs/items")
        )
    return issues


def label_one(
    client: ProviderClient, template: str, max_tokens: int, item: Mapping[str, Any]
) -> dict[str, Any]:
    """The raw replies for one item, in both orders."""
    prompt, a, b = str(item.get("prompt", "")), str(item.get("a", "")), str(item.get("b", ""))
    out: dict[str, Any] = {"item": item.get("item")}
    try:
        for key, first, second in (("ab", a, b), ("ba", b, a)):
            answer = client.complete(
                fill(prompt, first, second, template), max_tokens=max_tokens, temperature=0.0
            )
            out[key] = answer.text[:MAX_REPLY]
    except ProviderError as exc:
        return {"item": item.get("item"), "error": exc.code}
    return out


def _run(ctx: TaskContext) -> Iterator[TaskEvent]:
    path = input_file(ctx.staged_paths, ITEMS, "items.jsonl")
    if path is None:
        raise ProviderError(TASK_INPUT_INVALID, "The job has no items to label.")
    items = [i for i in read_jsonl(path) if isinstance(i.get("item"), str)]
    client = client_for(ctx.inputs)
    template = str(ctx.inputs["template"])
    max_tokens = int(ctx.inputs.get("max_tokens") or 8)
    total = len(items)
    yield Progress(step=0, total_steps=total, phase="label")
    out = ctx.output_dir / OUTPUT
    done = 0
    with out.open("w", encoding="utf-8") as f:
        for row in run_all(
            items,
            lambda i: label_one(client, template, max_tokens, i),
            workers=client.spec.limits.max_concurrency,
            cancelled=ctx.cancelled,
        ):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            yield Progress(step=done, total_steps=total, phase="label")
    yield TaskOutput(path=OUTPUT, role="data", format="jsonl")


JUDGE_LABEL = BuiltinTask(
    name="judge_label",
    job_kind="GENERATE",
    artifact_kind="dataset",
    validate=_validate,
    run=_run,
)
