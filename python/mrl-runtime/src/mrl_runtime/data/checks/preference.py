"""Checks for preference data (``pref.pairwise.v1`` and ``rm.pairwise.v1`` rows): problems a
schema can't see but that quietly spoil reward models and DPO.

- ``identical_pair``: chosen and rejected are the same text (after trimming space and case).
- ``empty_side``: chosen or rejected is blank.
- ``duplicate_pair``: the same prompt, chosen and rejected appear again.
- ``contradicting_pair``: another row prefers the other answer for the same prompt.
- ``length_bias`` (dataset-wide): chosen is longer than rejected in more than
  :data:`LENGTH_BIAS` (or fewer than ``1 - LENGTH_BIAS``) of at least :data:`MIN_ROWS` rows; a
  model trained on it learns "longer is better".
- ``margin_out_of_range``: a ``margin`` that is not a finite number from 0 to 1000.

Findings name the row (0-based) where it applies; nothing is changed or dropped here.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

__all__ = ["LENGTH_BIAS", "MIN_ROWS", "Finding", "Report", "check_pairs"]

LENGTH_BIAS = 0.8
MIN_ROWS = 20
MAX_FINDINGS = 1000


@dataclass(frozen=True)
class Finding:
    """One problem."""

    code: str
    message: str
    row: int | None = None
    severity: str = "warning"


@dataclass
class Report:
    """What the check found."""

    rows: int = 0
    findings: list[Finding] = field(default_factory=list[Finding])
    counts: Counter[str] = field(default_factory=Counter[str])
    chosen_longer: float | None = None

    def add(self, f: Finding) -> None:
        """Counts ``f`` and keeps it (up to :data:`MAX_FINDINGS`)."""
        self.counts[f.code] += 1
        if len(self.findings) < MAX_FINDINGS:
            self.findings.append(f)


def _content(m: object) -> object:
    return cast("Mapping[str, object]", m).get("content") if isinstance(m, Mapping) else m


def _norm(v: object) -> str:
    if isinstance(v, str):
        return " ".join(v.split()).casefold()
    if isinstance(v, list):
        # Message lists: compare their contents.
        return "\n".join(_norm(_content(m)) for m in cast("list[object]", v)).strip()
    return "" if v is None else str(v)


class PairCheck:
    """Incremental pair checks. DATA_PREP keeps the exact index in its scratch database."""

    def __init__(self, db: sqlite3.Connection | None = None) -> None:
        self.db = db
        if db is not None:
            db.execute("CREATE TABLE pairs (digest BLOB PRIMARY KEY, row_no INTEGER) WITHOUT ROWID")
        self.seen: dict[bytes, int] = {}
        self.report = Report()
        self.compared = self.longer = 0

    def lookup(self, key: bytes) -> int | None:
        if self.db is None:
            return self.seen.get(key)
        row = self.db.execute("SELECT row_no FROM pairs WHERE digest=?", (key,)).fetchone()
        return int(row[0]) if row else None

    def add(self, n: int, row: Mapping[str, Any]) -> str | None:
        report = self.report
        report.rows += 1
        prompt, chosen, rejected = (
            _norm(row.get("prompt")),
            _norm(row.get("chosen")),
            _norm(row.get("rejected")),
        )
        if not chosen or not rejected:
            report.add(Finding("empty_side", "Chosen or rejected is empty.", n, "error"))
            return "empty_field"
        if chosen == rejected:
            report.add(Finding("identical_pair", "Chosen and rejected are the same text.", n))
            return "chosen_equals_rejected"

        def digest(a: str, b: str) -> bytes:
            return hashlib.sha256(json.dumps([prompt, a, b]).encode()).digest()

        key = digest(chosen, rejected)
        prev = self.lookup(key)
        if prev is not None:
            report.add(Finding("duplicate_pair", f"The same pair is in row {prev}.", n, "info"))
        elif self.db is None:
            self.seen[key] = n
        else:
            self.db.execute("INSERT INTO pairs VALUES (?,?)", (key, n))
        flipped = self.lookup(digest(rejected, chosen))
        if flipped is not None:
            report.add(
                Finding(
                    "contradicting_pair",
                    f"Row {flipped} prefers the other answer for this prompt.",
                    n,
                )
            )
        margin: object = row.get("margin")
        if margin is not None and (
            isinstance(margin, bool)
            or not isinstance(margin, int | float)
            or (isinstance(margin, float) and not math.isfinite(margin))
            or not 0 <= margin <= 1000
        ):
            report.add(Finding("margin_out_of_range", "margin must be a number from 0 to 1000.", n))
        self.compared += 1
        if len(chosen) > len(rejected):
            self.longer += 1
        return None

    def finish(self) -> Report:
        report, compared, longer = self.report, self.compared, self.longer
        if compared:
            report.chosen_longer = longer / compared
        if compared >= MIN_ROWS and report.chosen_longer is not None:
            share = report.chosen_longer
            if share > LENGTH_BIAS or share < 1 - LENGTH_BIAS:
                report.add(
                    Finding(
                        "length_bias",
                        f"Chosen is the longer answer in {share:.0%} of pairs; a model may learn"
                        " that length is quality.",
                    )
                )
        return report


def check_pairs(rows: Iterable[Mapping[str, Any]]) -> Report:
    """Checks preference rows (prompt, chosen, rejected, optional margin)."""
    pairs = PairCheck()
    for n, row in enumerate(rows):
        pairs.add(n, row)
    return pairs.finish()
