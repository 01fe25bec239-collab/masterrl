"""Near-duplicate texts with MinHash and banded locality-sensitive hashing (standard library
only).

Each text becomes the set of its word 5-gram shingles (character 5-grams for texts under five
words), hashed once with BLAKE2b and then with :data:`PERMUTATIONS` seeded universal hashes
modulo the prime 2^61 - 1 into a signature. Signatures are
split into bands; texts sharing a band are candidates, and a candidate pair is reported when
its estimated Jaccard similarity is at least the threshold (default 0.85). Exact duplicates
are similarity 1.0.

Use it to find copies between train and eval data (contamination) and repeated rows inside a
dataset; it never changes data.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = ["PERMUTATIONS", "Pair", "estimate", "near_duplicates", "signature"]

PERMUTATIONS = 128
BANDS = 32
SHINGLE = 5
MAX_PAIRS = 10_000
_WORD = re.compile(r"\w+", re.UNICODE)
_PRIME = (1 << 61) - 1


def _coefficients(n: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for i in range(n):
        d = hashlib.blake2b(b"mrl-minhash", digest_size=16, salt=i.to_bytes(16, "little")).digest()
        a = int.from_bytes(d[:8], "little") % (_PRIME - 1) + 1
        out.append((a, int.from_bytes(d[8:], "little") % _PRIME))
    return out


_COEFFICIENTS = _coefficients(PERMUTATIONS)


@dataclass(frozen=True)
class Pair:
    """Two near-duplicate texts (indexes into the input) and their estimated similarity."""

    first: int
    second: int
    similarity: float


def _shingles(text: str) -> set[bytes]:
    words = _WORD.findall(text.casefold())
    if len(words) >= SHINGLE:
        grams = (" ".join(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1))
    else:
        joined = " ".join(words)
        if len(joined) <= SHINGLE:
            return {joined.encode()}
        grams = (joined[i : i + SHINGLE] for i in range(len(joined) - SHINGLE + 1))
    return {g.encode() for g in grams}


def signature(text: str, permutations: int = PERMUTATIONS) -> tuple[int, ...]:
    """The MinHash signature of ``text``."""
    coefficients = _COEFFICIENTS if permutations == PERMUTATIONS else _coefficients(permutations)
    hashes = [
        int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little")
        for s in _shingles(text)
    ]
    return tuple(min((a * h + b) % _PRIME for h in hashes) for a, b in coefficients)


def estimate(a: Sequence[int], b: Sequence[int]) -> float:
    """Estimated Jaccard similarity of two signatures."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def _key(x: tuple[int, int], y: tuple[int, int], *, across: bool) -> tuple[int, int] | None:
    """The pair of bucket members ``x`` and ``y`` ((side, index) each), or ``None`` when they
    don't make a pair."""
    (sa, a), (sb, b) = x, y
    if not across:
        return None if a == b else (min(a, b), max(a, b))
    if sa == sb:
        return None
    return (a, b) if sa == 0 else (b, a)


def near_duplicates(
    texts: Iterable[str],
    *,
    threshold: float = 0.85,
    against: Iterable[str] | None = None,
    limit: int = MAX_PAIRS,
) -> list[Pair]:
    """Pairs of near-duplicate texts.

    Without ``against``: pairs inside ``texts`` (``first < second``). With ``against``: pairs
    of a text of ``texts`` (``first``) and one of ``against`` (``second``), for example train
    rows found in an eval set. At most `limit` pairs, most similar first.
    """
    if not 0 < threshold <= 1:
        msg = "The threshold must be above 0 and at most 1."
        raise ValueError(msg)
    rows = PERMUTATIONS // BANDS
    left = [signature(t) for t in texts]
    right = [signature(t) for t in against] if against is not None else None
    buckets: dict[tuple[int, tuple[int, ...]], list[tuple[int, int]]] = defaultdict(list)
    for side, sigs in ((0, left), (1, right or [])):
        for n, sig in enumerate(sigs):
            for b in range(BANDS):
                buckets[(b, sig[b * rows : (b + 1) * rows])].append((side, n))
    found: dict[tuple[int, int], float] = {}
    for members in buckets.values():
        for i, (sa, a) in enumerate(members):
            for sb, b in members[i + 1 :]:
                key = _key((sa, a), (sb, b), across=right is not None)
                if key is None or key in found:
                    continue
                other = right[key[1]] if right is not None else left[key[1]]
                sim = estimate(left[key[0]], other)
                if sim >= threshold:
                    found[key] = sim
    pairs = [Pair(a, b, s) for (a, b), s in found.items()]
    pairs.sort(key=lambda p: (-p.similarity, p.first, p.second))
    return pairs[:limit]
