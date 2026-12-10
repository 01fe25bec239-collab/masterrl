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

import math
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
        return "\n".join(_norm(_content(m)) for m in cast("list[object]", v))
    return "" if v is None else str(v)


def check_pairs(rows: Iterable[Mapping[str, Any]]) -> Report:
    """Checks preference rows (``prompt``, ``chosen``, ``rejected``, optional ``margin``)."""
    report = Report()
    seen: dict[tuple[str, str, str], int] = {}
    longer = 0
    compared = 0
    for n, row in enumerate(rows):
        report.rows += 1
        prompt, chosen, rejected = (
            _norm(row.get("prompt")),
            _norm(row.get("chosen")),
            _norm(row.get("rejected")),
        )
        if not chosen or not rejected:
            report.add(Finding("empty_side", "Chosen or rejected is empty.", n, "error"))
            continue
        if chosen == rejected:
            report.add(Finding("identical_pair", "Chosen and rejected are the same text.", n))
            continue
        key = (prompt, chosen, rejected)
        if key in seen:
            report.add(
                Finding("duplicate_pair", f"The same pair is in row {seen[key]}.", n, "info")
            )
        else:
            seen[key] = n
        flipped = seen.get((prompt, rejected, chosen))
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
            or not math.isfinite(margin)
            or not 0 <= margin <= 1000
        ):
            report.add(Finding("margin_out_of_range", "margin must be a number from 0 to 1000.", n))
        compared += 1
        if len(chosen) > len(rejected):
            longer += 1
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
