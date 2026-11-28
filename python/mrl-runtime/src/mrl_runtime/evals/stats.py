"""Evaluation statistics: 95% percentile-bootstrap intervals and paired comparisons.

Bit-identical to the server's `modules::evals::stats` (splitmix64 resampling, sequential
float sums); both test against tests/evals/fixtures/stats.json.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

MASK = (1 << 64) - 1
WORK_BUDGET = 20_000_000
MIN_RESAMPLES = 200

Verdict = Literal["better", "worse", "inconclusive"]


class SplitMix:
    """splitmix64."""

    def __init__(self, seed: int) -> None:
        self._state = seed & MASK

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)


def seed_of(text: str) -> int:
    """FNV-1a 64 of the UTF-8 text."""
    h = 0xCBF29CE484222325
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & MASK
    return h


def resamples_for(n: int, configured: int) -> int:
    fit = WORK_BUDGET // max(n, 1)
    return max(min(configured, fit), MIN_RESAMPLES)


@dataclass(frozen=True)
class Interval:
    mean: float
    lo: float
    hi: float


def _mean(values: Sequence[float]) -> float:
    s = 0.0
    for v in values:
        s += v
    return s / len(values)


def bootstrap(values: Sequence[float], resamples: int, seed: int) -> Interval | None:
    """Percentile bootstrap of the mean; None for no values or a non-finite one."""
    if not values or any(not math.isfinite(v) for v in values):
        return None
    m = _mean(values)
    n = len(values)
    if n == 1 or resamples == 0:
        return Interval(m, m, m)
    rng = SplitMix(seed)
    means: list[float] = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += values[rng.next_u64() % n]
        means.append(s / n)
    means.sort()
    last = resamples - 1
    lo = means[math.floor(0.025 * last)]
    hi = means[math.ceil(0.975 * last)]
    return Interval(m, min(lo, m), max(hi, m))


@dataclass(frozen=True)
class Paired:
    n_paired: int
    candidate: float
    baseline: float
    delta: Interval
    verdict: Verdict


def paired(  # noqa: PLR0913 (same parameters as the server's paired())
    candidate: Sequence[tuple[str, float]],
    baseline: Sequence[tuple[str, float]],
    *,
    higher_is_better: bool,
    min_paired: int,
    resamples: int,
    seed: int,
) -> Paired:
    """Pairs items by id and bootstraps the mean of candidate - baseline."""
    base = dict(baseline)
    cand: list[float] = []
    basev: list[float] = []
    diffs: list[float] = []
    seen: set[str] = set()
    for key, value in candidate:
        b = base.get(key)
        if b is None or key in seen or not (math.isfinite(value) and math.isfinite(b)):
            continue
        seen.add(key)
        cand.append(value)
        basev.append(b)
        diffs.append(value - b)
    n = len(diffs)
    delta = bootstrap(diffs, resamples_for(n, resamples), seed) or Interval(0.0, 0.0, 0.0)
    verdict: Verdict = "inconclusive"
    if n >= max(min_paired, 1) and (delta.lo > 0.0 or delta.hi < 0.0):
        verdict = "better" if (delta.lo > 0.0) == higher_is_better else "worse"
    return Paired(n, _mean(cand) if n else 0.0, _mean(basev) if n else 0.0, delta, verdict)
