"""Bounded DATA_PREP checks. Keep exact hashes on disk. MinHash uses the first 128
prompt texts per split, up to 2,048 characters each. Reports contain row numbers, never prompt text.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from mrl_runtime.data.checks.neardup import near_duplicates
from mrl_runtime.data.checks.preference import PairCheck
from mrl_runtime.data.readers import Limits, read_records
from mrl_runtime.data.validate import ValidationReport, prompt_texts
from mrl_runtime.errors import TASK_INPUT_INVALID
from mrl_runtime.model.errors import MrlError

SAMPLE = 128
CHARS = 2048
SAMPLE_FILE = "minhash.jsonl"
PAIRED = ("pref.pairwise.v1", "rm.pairwise.v1")


class HashIndex:
    """Protected prompt keys for one evaluation version in a shared scratch database."""

    def __init__(self, db: sqlite3.Connection, name: str, path: Path) -> None:
        self.db, self.name = db, name
        db.execute(
            "CREATE TABLE IF NOT EXISTS protected (name, hash, PRIMARY KEY(name,hash))"
            " WITHOUT ROWID"
        )
        with path.open("rb") as f:
            while line := f.readline(67):
                h = line.strip()
                if len(h) != 64 or any(c not in b"0123456789abcdef" for c in h):
                    raise MrlError(TASK_INPUT_INVALID, "The staged file has an invalid hash.")
                db.execute("INSERT OR IGNORE INTO protected VALUES (?,?)", (name, h.decode()))

    def __contains__(self, key: object) -> bool:
        return (
            self.db.execute(
                "SELECT 1 FROM protected WHERE name=? AND hash=?", (self.name, key)
            ).fetchone()
            is not None
        )

    def __iter__(self) -> Iterator[str]:
        for row in self.db.execute("SELECT hash FROM protected WHERE name=?", (self.name,)):
            yield row[0]

    def __len__(self) -> int:
        return int(
            self.db.execute("SELECT count(*) FROM protected WHERE name=?", (self.name,)).fetchone()[
                0
            ]
        )


def _eval_sample(folder: Path, schema: str) -> list[str]:
    sample: list[str] = []
    for path in sorted(folder.glob("*.jsonl")):
        for raw in read_records(path, None, Limits()):
            if raw.defect:
                raise MrlError(TASK_INPUT_INVALID, "An evaluation example could not be read.")
            for text in prompt_texts(
                "rl.prompt.v1" if path.name == SAMPLE_FILE else schema, raw.value
            ):
                sample.append(text[:CHARS])
                if len(sample) == 3 * SAMPLE:
                    return sample
    return sample


class Checks:
    def __init__(self, schema: str, db: sqlite3.Connection) -> None:
        self.schema = schema
        self.pairs = PairCheck(db) if schema in PAIRED else None
        self.duplicates: set[int] = set()
        self.labels: Counter[bool] = Counter()
        self.sample: dict[str, list[tuple[int, str]]] = defaultdict(list)

    def preference(self, n: int, row: Mapping[str, Any]) -> str | None:
        if self.pairs or self.schema == "pref.unpaired.v1":
            fields = ("chosen", "rejected") if self.pairs else ("completion",)
            if any(isinstance(row[k], str) != isinstance(row["prompt"], str) for k in fields):
                return "wrong_type"
        if self.pairs and (defect := self.pairs.add(n - 1, row)):
            return defect
        if self.schema == "pref.unpaired.v1":
            self.labels[row["label"]] += 1
        return None

    def add(self, n: int, split: str, row: Mapping[str, Any], *, duplicate: bool) -> None:
        bucket = self.sample[split]
        if len(bucket) < SAMPLE:
            for text in prompt_texts(self.schema, row):
                if duplicate:
                    self.duplicates.add(n)
                bucket.append((n, text[:CHARS]))
                if len(bucket) == SAMPLE:
                    break

    def write_sample(self, out: Path) -> bool:
        # A single split can use its existing browse pages. Preserve examples from every
        # split when browse order could otherwise hide validation/test behind training.
        if len(self.sample) < 2:
            return False
        with (out / SAMPLE_FILE).open("w", encoding="utf-8") as f:
            for bucket in self.sample.values():
                for _, text in bucket:
                    f.write(json.dumps({"prompt": text}, ensure_ascii=False) + "\n")
        return True

    def report(
        self, report: ValidationReport, evaluation: Mapping[str, tuple[Path, str]], threshold: float
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.pairs:
            p = self.pairs.finish()
            result["preference"] = {
                "counts": dict(p.counts),
                "examples": [dataclasses.asdict(f) for f in p.findings[:20]],
                "chosen_longer": p.chosen_longer,
            }
            report.checks["preference"] = "full"
            report.check_passed["preference"] = not p.counts
        if self.labels:
            share = self.labels[True] / self.labels.total()
            result["preference"] = {
                "positive_fraction": share,
                "class_imbalance": not 0.1 <= share <= 0.9,
            }
            report.checks["preference"] = "full"
            report.check_passed["preference"] = 0.1 <= share <= 0.9
        if len(self.sample) < 2 and not evaluation and "preference" not in result:
            return result
        report.checks["minhash"] = "sampled"
        within: list[dict[str, Any]] = []
        for name, bucket in self.sample.items():
            hits = near_duplicates((t for _, t in bucket), threshold=threshold)
            within.append(
                {
                    "split": name,
                    "pairs": len(hits),
                    "examples": [
                        [bucket[p.first][0], bucket[p.second][0], p.similarity] for p in hits[:20]
                    ],
                }
            )
        splits: list[dict[str, Any]] = []
        for (a, left), (b, right) in combinations(self.sample.items(), 2):
            pairs = near_duplicates(
                (t for _, t in left),
                against=(t for _, t in right),
                threshold=threshold,
                limit=SAMPLE * SAMPLE,
            )
            splits.append(
                {
                    "splits": [a, b],
                    "pairs": len(pairs),
                    "examples": [
                        [left[p.first][0], right[p.second][0], p.similarity] for p in pairs[:20]
                    ],
                }
            )
        result["near_duplicates"] = {
            "threshold": threshold,
            "per_split": SAMPLE,
            "max_chars": CHARS,
            "comparisons": splits,
            "within": within,
        }
        report.check_passed["near_duplicates"] = not any(c["pairs"] for c in within + splits)
        leaked: dict[str, Any] = {}
        for label, (folder, schema) in evaluation.items():
            other = _eval_sample(folder, schema)
            other = list(dict.fromkeys(other))
            if not other:
                continue
            found: set[int] = set()
            measured: set[int] = set()
            for bucket in self.sample.values():
                rows = [(n, t) for n, t in bucket if n not in self.duplicates]
                measured.update(n for n, _ in rows)
                for match in near_duplicates(
                    (t for _, t in rows),
                    against=other,
                    threshold=threshold,
                    limit=len(rows) * len(other),
                ):
                    found.add(rows[match.first][0])
            leaked[label] = {
                "records": len(found),
                "percent": round(100 * len(found) / max(1, len(measured)), 2),
                "examples": sorted(found)[:20],
                "sampled_rows": len(measured),
                "eval_texts": len(other),
            }
        if leaked:
            result["minhash"] = leaked
        return result
