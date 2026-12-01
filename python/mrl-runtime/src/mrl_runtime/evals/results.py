"""The files an evaluation engine writes in its checkpoints.

Progress checkpoints (every `limits.checkpoint_every` items) and the final one hold
`samples.jsonl`: one line per scored item, `{task, sample_id, position, input, reference,
prediction, scores}`, which the server reads. `eval-progress.json` names the evaluation and
what is done, so a restarted attempt continues; the final checkpoint adds `results.json`
(means per task and metric, for people; the server computes its own intervals).
"""

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

SAMPLES = "samples.jsonl"
PROGRESS = "eval-progress.json"
RESULTS = "results.json"
FORMAT = "mrl-eval-progress/1"


@dataclass(frozen=True)
class Scored:
    task: str
    sample_id: str
    position: int
    input: str
    reference: str | None
    prediction: str
    scores: Mapping[str, float]
    meta: Mapping[str, Any] = field(default_factory=dict[str, Any])
    predictions: tuple[str, ...] = ()


def write(
    folder: Path,
    evaluation_id: str,
    samples: Iterable[Scored],
    *,
    final: bool,
    versions: Mapping[str, str],
) -> dict[str, dict[str, float]]:
    """Writes the checkpoint files into `folder`; returns `{task: {metric: mean}}`."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(samples)
    sums: dict[str, dict[str, list[float]]] = {}
    with (folder / SAMPLES).open("w", encoding="utf-8") as f:
        for s in rows:
            if any(not math.isfinite(v) for v in s.scores.values()):
                raise ValueError(f"task {s.task} item {s.sample_id} has a score that is not finite")
            f.write(
                json.dumps(asdict(s), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            )
            for metric, value in s.scores.items():
                sums.setdefault(s.task, {}).setdefault(metric, []).append(value)
    means = {t: {m: sum(v) / len(v) for m, v in ms.items()} for t, ms in sums.items()}
    done: dict[str, int] = {}
    for s in rows:
        done[s.task] = done.get(s.task, 0) + 1
    progress = {"format": FORMAT, "evaluation_id": evaluation_id, "done": done, "final": final}
    (folder / PROGRESS).write_text(json.dumps(progress, sort_keys=True), encoding="utf-8")
    if final:
        summary = {
            "evaluation_id": evaluation_id,
            "tasks": means,
            "items": done,
            "versions": dict(versions),
        }
        (folder / RESULTS).write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    return means


def resume(folder: Path | None, evaluation_id: str) -> list[Scored]:
    """The items an earlier attempt of this evaluation saved; nothing for another folder."""
    if folder is None or not (folder / PROGRESS).is_file() or not (folder / SAMPLES).is_file():
        return []
    try:
        progress = cast(dict[str, Any], json.loads((folder / PROGRESS).read_text(encoding="utf-8")))
    except ValueError:
        return []
    if progress.get("format") != FORMAT or progress.get("evaluation_id") != evaluation_id:
        return []
    out: list[Scored] = []
    for line in (folder / SAMPLES).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = cast(dict[str, Any], json.loads(line))
            out.append(
                Scored(
                    str(d["task"]),
                    str(d["sample_id"]),
                    int(d["position"]),
                    str(d["input"]),
                    None if d.get("reference") is None else str(d["reference"]),
                    str(d["prediction"]),
                    {str(k): float(v) for k, v in cast(dict[str, Any], d["scores"]).items()},
                    cast(dict[str, Any], d.get("meta", {})),
                    tuple(cast(list[str], d.get("predictions", []))),
                )
            )
    return out
