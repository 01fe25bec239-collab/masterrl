"""Offline GENERATE for feedback. Only registered, staged model folders are opened."""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.reward_preview import Generator
from mrl_runtime.builtin.tasks import TaskContext, TaskEvent, TaskOutput
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.model._json import arr, integer, number, text
from mrl_runtime.model.errors import MrlError
from mrl_runtime.providers.tasks.common import input_file

_MODELS = ("model", "model_b")
_JSON = "generations.jsonl"
_PARQUET = "generations.parquet"


def validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    versions = arr(inputs.get("model_version_ids")) or []
    samples = integer(inputs.get("samples")) or 0
    prompts = integer(inputs.get("prompts")) or 0
    temperature = number(inputs.get("temperature"))
    seed = integer(inputs.get("seed"))
    if (
        len(versions) not in (1, 2)
        or not all((text(v) or "").startswith("mv_") for v in versions)
        or not 1 <= samples <= 8
        or not 1 <= prompts * len(versions) * samples <= 4000
        or not 1 <= (integer(inputs.get("max_tokens")) or 0) <= 2048
        or temperature is None
        or not 0 <= temperature <= 2
        or (temperature == 0 and samples > 1)
        or seed is None
        or not 0 <= seed < 2**32
        or "provider" in inputs
    ):
        return [Issue(TASK_INPUT_INVALID, "Check the registered models and sampling settings.")]
    if input_file(staged, "prompts", "prompts.jsonl") is None or any(
        key not in staged or not staged[key].is_dir() for key in _MODELS[: len(versions)]
    ):
        return [Issue(TASK_INPUT_INVALID, "Stage the prompts and each model folder.")]
    return []


def run(ctx: TaskContext) -> Iterator[TaskEvent]:
    inputs = ctx.inputs
    if issues := validate(inputs, ctx.staged_paths):
        raise MrlError(TASK_INPUT_INVALID, issues[0].message)
    path = input_file(ctx.staged_paths, "prompts", "prompts.jsonl")
    if path is None or path.stat().st_size > 16 << 20:
        raise MrlError(TASK_INPUT_INVALID, "The prompt file is missing or too large.")
    versions = inputs["model_version_ids"]
    samples = int(inputs["samples"])
    total = len(versions) * int(inputs["prompts"]) * samples
    rows: list[dict[str, Any]] = []
    yield Progress(step=0, total_steps=total, phase="generate")
    with (ctx.output_dir / _JSON).open("wb") as answers:
        for i, version in enumerate(versions):
            # Release one model before loading the next.
            generate = Generator(ctx.staged_paths[_MODELS[i]], int(inputs["seed"]) + i)
            with path.open(encoding="utf-8") as f:
                for n, line in enumerate(f):
                    if ctx.cancelled():
                        return
                    prompt = text(json.loads(line))
                    if not prompt or n >= inputs["prompts"]:
                        raise MrlError(TASK_INPUT_INVALID, "The staged prompt list is invalid.")
                    parts = generate(
                        prompt,
                        samples,
                        int(inputs["max_tokens"]),
                        temperature=float(inputs["temperature"]),
                    )
                    for j, (decoded, tokens, finish) in enumerate(parts):
                        # Byte-level tokenizers can decode a NUL. PostgreSQL text cannot
                        # store one. Use the same replacement in both output formats.
                        answer = decoded.replace("\x00", "\ufffd")
                        row = {
                            "prompt": n,
                            "model": i,
                            "sample": j,
                            "completion": answer,
                            "tokens": tokens,
                            "finish": finish,
                        }
                        answers.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                        if answers.tell() > 32 << 20:
                            raise MrlError(
                                TASK_INPUT_INVALID, "Use fewer prompts or shorter answers."
                            )
                        rows.append(row | {"model_version_id": version})
                    yield Progress(step=len(rows), total_steps=total, phase="generate")
            del generate
    if len(rows) != total:
        raise MrlError(TASK_INPUT_INVALID, "The staged prompt count changed.")
    pa = importlib.import_module("pyarrow")
    pq = importlib.import_module("pyarrow.parquet")
    # One required, plain page per column. The core derives this exact layout from
    # the accepted answers without decompressing or parsing untrusted Parquet.
    schema = pa.schema(
        [
            pa.field(name, dtype, nullable=False)
            for name, dtype in (
                ("prompt", pa.int64()),
                ("model", pa.int64()),
                ("sample", pa.int64()),
                ("completion", pa.string()),
                ("model_version_id", pa.string()),
                ("tokens", pa.int64()),
                ("finish", pa.string()),
            )
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(rows, schema=schema),
        ctx.output_dir / _PARQUET,
        compression=None,
        use_dictionary=False,
        write_statistics=False,
        store_schema=False,
        data_page_size=64 << 20,
    )
    yield TaskOutput(path=_JSON, role="data", format="jsonl")
    yield TaskOutput(path=_PARQUET, role="data", format="parquet")
