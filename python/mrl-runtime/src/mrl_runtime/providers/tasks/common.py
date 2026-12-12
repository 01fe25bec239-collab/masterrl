"""What ``judge_label`` and ``generate`` share: reading inputs, the client, and running calls
within the provider's limits."""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, cast

from mrl_runtime.adapter.types import Issue
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.providers import ProviderClient, ProviderError, ProviderSpec

__all__ = ["MAX_LINE", "client_for", "input_file", "provider_issues", "read_jsonl", "run_all"]

MAX_LINE = 1 << 20
"""Longest input line read (bytes)."""


def provider_issues(inputs: Mapping[str, Any]) -> list[Issue]:
    """Problems with ``inputs.provider``."""
    raw: object = inputs.get("provider")
    if not isinstance(raw, dict):
        return [
            Issue(
                TASK_INPUT_INVALID,
                "The job names no provider.",
                path="/inputs/provider",
                hint="Start AI jobs from MasterRL, which fills this in.",
            )
        ]
    try:
        ProviderSpec.from_input(cast("Mapping[str, Any]", raw))
    except ProviderError as exc:
        return [Issue(TASK_INPUT_INVALID, exc.message, path="/inputs/provider")]
    return []


def client_for(inputs: Mapping[str, Any], *, cache: bool = True) -> ProviderClient:
    """The provider client, with the granted key when the provider has one. ``cache=False``
    turns the answer cache off (separate samples of the same prompt)."""
    spec = ProviderSpec.from_input(cast("Mapping[str, Any]", inputs["provider"]))
    if not cache:
        spec = dataclasses.replace(spec, limits=dataclasses.replace(spec.limits, cache=False))
    key = os.environ.get(spec.credential_env) if spec.credential_env else None
    return ProviderClient(spec, key=key)


def input_file(staged: Mapping[str, Path], name: str, file: str) -> Path | None:
    """The staged file ``name/file`` (the input may be staged as its folder or the file)."""
    p = staged.get(name)
    if p is None:
        return None
    if p.is_dir():
        p = p / file
    return p if p.is_file() else None


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """The JSON objects of ``path``, one per line; other lines are skipped."""
    with path.open("rb") as f:
        for line in f:
            if len(line) > MAX_LINE or not line.strip():
                continue
            try:
                v: object = json.loads(line)
            except ValueError:
                continue
            if isinstance(v, dict):
                yield cast("dict[str, Any]", v)


def run_all[T, R](
    work: Iterable[T],
    call: Callable[[T], R],
    *,
    workers: int,
    cancelled: Callable[[], bool],
) -> Iterator[R]:
    """``call`` on each item with up to ``workers`` at once, results as they finish. Stops
    handing out work once ``cancelled()``."""
    items = iter(work)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        running: set[Future[R]] = set()
        while True:
            while len(running) < workers and not cancelled():
                nxt = next(items, None)
                if nxt is None:
                    break
                running.add(pool.submit(call, nxt))
            if not running:
                return
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                yield f.result()
