"""Built-in evaluation metrics: pure functions of (answer, reference, params) -> float.

The names and options match the server's suite check (`modules::evals::spec::METRICS`).
`loss` and `perplexity` are computed by the engine from the model (teacher forced), and
`acc` / `acc_norm` by lm-evaluation-harness; they are not here.
"""

import math
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

import re2  # pyright: ignore[reportMissingTypeStubs]

Params = Mapping[str, Any]
Scorer = Callable[[str, str, Params], float]

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_NUMBER = re.compile(r"[-+]?(?:\d+(?:[.,]\d+)*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_PUNCT = set(string.punctuation)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize(text: str) -> str:
    """Lowercase, no punctuation or articles, single spaces (SQuAD style)."""
    t = _nfc(text).casefold()
    t = "".join(" " if c in _PUNCT or unicodedata.category(c).startswith("P") else c for c in t)
    t = _ARTICLES.sub(" ", t)
    return " ".join(t.split())


def _words(text: str) -> list[str]:
    return normalize(text).split()


def exact_match(answer: str, reference: str, params: Params) -> float:
    a, r = _nfc(answer), _nfc(reference)
    if params.get("strip", True):
        a, r = a.strip(), r.strip()
    if params.get("ignore_case", False):
        a, r = a.casefold(), r.casefold()
    return float(a == r)


def normalized_match(answer: str, reference: str, params: Params) -> float:
    return float(normalize(answer) == normalize(reference))


def contains(answer: str, reference: str, params: Params) -> float:
    a, r = _nfc(answer), _nfc(reference).strip()
    if params.get("ignore_case", False):
        a, r = a.casefold(), r.casefold()
    return float(bool(r) and r in a)


def regex(answer: str, reference: str, params: Params) -> float:
    options = re2.Options()
    options.case_sensitive = not params.get("ignore_case", False)
    options.log_errors = False
    try:
        pattern = str(params.get("pattern", ""))
        match = re2.search(pattern, answer, options)  # pyright: ignore[reportUnknownMemberType]
        return float(match is not None)
    except Exception as exc:  # re2.error is untyped
        raise ValueError("The regex pattern is not supported.") from exc


def _number(text: str) -> float | None:
    found = _NUMBER.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def numeric_tolerance(answer: str, reference: str, params: Params) -> float:
    a, r = _number(answer), _number(reference)
    if a is None or r is None:
        return 0.0
    tol = max(float(params.get("abs", 0.0)), float(params.get("rel", 0.0)) * abs(r))
    return float(abs(a - r) <= tol)


def token_f1(answer: str, reference: str, params: Params) -> float:
    a, r = _words(answer), _words(reference)
    if not a and not r:
        return 1.0
    common = sum((Counter(a) & Counter(r)).values())
    if common == 0:
        return 0.0
    p, rec = common / len(a), common / len(r)
    return 2 * p * rec / (p + rec)


def _ngrams(words: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def bleu(answer: str, reference: str, params: Params) -> float:
    """Sentence BLEU-4 with add-one smoothing of the higher orders (0-1)."""
    a, r = _words(answer), _words(reference)
    if not a or not r:
        return float(a == r)
    logs = 0.0
    for n in range(1, 5):
        got, ref = _ngrams(a, n), _ngrams(r, n)
        total = max(sum(got.values()), 0)
        match = sum((got & ref).values())
        if n == 1:
            if match == 0:
                return 0.0
            logs += math.log(match / total)
        else:
            logs += math.log((match + 1) / (total + 1))
    brevity = 1.0 if len(a) > len(r) else math.exp(1 - len(r) / len(a))
    return brevity * math.exp(logs / 4)


def rouge_l(answer: str, reference: str, params: Params) -> float:
    """F1 of the longest common word subsequence."""
    a, r = _words(answer), _words(reference)
    if not a or not r:
        return float(a == r)
    prev = [0] * (len(r) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(r):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(a), lcs / len(r)
    return 2 * p * rec / (p + rec)


METRICS: dict[str, Scorer] = {
    "exact_match": exact_match,
    "normalized_match": normalized_match,
    "contains": contains,
    "regex": regex,
    "numeric_tolerance": numeric_tolerance,
    "token_f1": token_f1,
    "bleu": bleu,
    "rouge_l": rouge_l,
}
# Scored by the engine from the model's likelihood of the reference.
MODEL_METRICS = ("loss", "perplexity")
# Scored by lm-evaluation-harness for multiple-choice tasks.
CHOICE_METRICS = ("acc", "acc_norm")


def score(name: str, answer: str, reference: str, params: Params) -> float:
    """One built-in metric; KeyError for a name that isn't one."""
    return METRICS[name](answer, reference, params)
