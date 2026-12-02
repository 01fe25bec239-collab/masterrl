"""eval.v1 items as evaluation engines read them."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from mrl_runtime.data.adapter import DatasetAdapter

# Splits read for evaluation, in order: test data first when a dataset has several splits.
SPLIT_ORDER = ("test", "validation", "eval", "train")


@dataclass(frozen=True)
class Item:
    """One eval.v1 record: its id, the prompt (text or chat messages), reference, choices."""

    sample_id: str
    position: int
    text: str
    messages: tuple[Mapping[str, str], ...] = ()
    reference: str | None = None
    choices: tuple[str, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict[str, Any])


def _content(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [
            str(cast(Mapping[str, Any], p).get("text", ""))
            for p in cast(list[object], value)
            if isinstance(p, Mapping)
        ]
        return "\n".join(p for p in parts if p)
    return ""


def item(record: Mapping[str, Any], position: int) -> Item:
    """The item for one eval.v1 record at `position`."""
    raw = record.get("input")
    raw_meta = record.get("meta")
    meta: Mapping[str, Any] = (
        cast(Mapping[str, Any], raw_meta) if isinstance(raw_meta, Mapping) else {}
    )
    messages: tuple[Mapping[str, str], ...] = ()
    if isinstance(raw, list):
        msgs = [
            cast(Mapping[str, Any], m) for m in cast(list[object], raw) if isinstance(m, Mapping)
        ]
        messages = tuple(
            {"role": str(m.get("role", "")), "content": _content(m.get("content"))} for m in msgs
        )
        text = "\n".join(m["content"] for m in messages if m["role"] == "user")
    else:
        text = raw if isinstance(raw, str) else ""
    ref = record.get("reference")
    choices = meta.get("choices")
    choice_list: Sequence[object] = (
        cast(Sequence[object], choices) if isinstance(choices, list) else ()
    )
    sid = meta.get("id")
    return Item(
        sample_id=str(sid) if isinstance(sid, str | int) and str(sid) else f"item-{position:06d}",
        position=position,
        text=text,
        messages=messages,
        reference=ref if isinstance(ref, str) else None,
        choices=tuple(str(c) for c in choice_list),
        meta=meta,
    )


def ordered_splits(data: DatasetAdapter) -> list[str]:
    present = data.splits
    known = [s for s in SPLIT_ORDER if s in present]
    return known + sorted(s for s in present if s not in known)


def items(data: DatasetAdapter, limit: int) -> Iterator[Item]:
    """The first `limit` items of a staged eval.v1 dataset: test split first."""
    n = 0
    for split in ordered_splits(data):
        for record in data.records(split):
            if n >= limit:
                return
            yield item(record, n)
            n += 1
