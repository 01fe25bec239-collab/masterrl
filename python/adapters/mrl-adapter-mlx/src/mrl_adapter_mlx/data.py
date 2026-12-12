"""Datasets for MLX SFT: read and check records, turn them into tokens with a loss mask, and
plan a batch order that a resumed run can repeat exactly.

Everything here is plain Python and the Hugging Face tokenizer, no MLX, so `prepare()` can
tokenize on the harness thread and `run()` builds MLX arrays on its own thread.

Loss masks: a token counts toward the loss when its mask is true. Conversations are rendered
with the model's chat template one assistant turn at a time, so every assistant turn is
learned (not only the last one) and nothing else is; a template whose earlier render is not a
prefix of the full render can't mark turns and is refused (MRL-CAP-016).
"""

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mrl_adapter_mlx.failures import DATASET_INVALID, NO_CHAT_TEMPLATE, DatasetError
from mrl_runtime.data.adapter import DatasetAdapter, canonical_json
from mrl_runtime.data.adapter import input_name as dataset_input
from mrl_runtime.data.readers import Limits, read_records
from mrl_runtime.data.validate import RecordValidator
from mrl_runtime.model import MrlError

MESSAGES = "sft.messages.v1"
PROMPT_COMPLETION = "sft.prompt_completion.v1"
COLUMNS = {MESSAGES: ("messages",), PROMPT_COMPLETION: ("prompt", "completion")}
UNSUPPORTED_FIELDS = ("tools", "images")
PAD_TO = 32  # batch widths are rounded up to this, so MLX compiles few shapes


class Tokenizer(Protocol):
    """The parts of a Hugging Face tokenizer this module uses."""

    eos_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class Example:
    """One training example: token ids, and which of them the loss learns."""

    tokens: tuple[int, ...]
    mask: tuple[bool, ...]

    @property
    def targets(self) -> int:
        """Tokens the loss learns (the first token is never a target: nothing predicts it)."""
        return sum(self.mask[1:])


def dataset_schema(path: Path) -> str | None:
    """The canonical schema of a dataset file: conversations, or prompt and completion."""
    for record in read_records(path, limits=Limits(max_records=1)):
        value = record.value
        if isinstance(value, dict):
            if "messages" in value:
                return MESSAGES
            if "prompt" in value or "completion" in value:
                return PROMPT_COMPLETION
    return None


def unsupported(row: Mapping[str, Any], where: str) -> DatasetError | None:
    """A record field this engine doesn't train on, as an error (None: none)."""
    for key in UNSUPPORTED_FIELDS:
        if key in row:
            return DatasetError(
                DATASET_INVALID,
                f"{where} has {key}, which this engine version doesn't train on.",
                f"Remove the {key} field from the dataset.",
            )
    return None


def conversational(row: Mapping[str, Any]) -> bool:
    return any(isinstance(row.get(key), list) for key in ("messages", "prompt", "completion"))


def rows(path: Path, schema: str, limit: int | None) -> Iterator[dict[str, Any]]:
    """Every record as a training row; any record that fails its schema stops the run (DATA)."""
    validator = RecordValidator(schema)
    for record in read_records(path, limits=Limits(max_records=limit)):
        where = f"Record {record.number} of {path.name}"
        if record.defect is not None:
            raise DatasetError(DATASET_INVALID, f"{where} can't be read ({record.defect}).")
        defects = validator.defects(record.value)
        if defects:
            d = defects[0]
            raise DatasetError(
                DATASET_INVALID, f"{where}: {d.message} ({d.code} at {d.path or '/'})."
            )
        value: dict[str, Any] = record.value
        if error := unsupported(value, where):
            raise error
        yield {k: value[k] for k in COLUMNS[schema]}


def dataset_roles(
    staged: Mapping[str, Path], out: Path, limit: int | None = None
) -> dict[str, Path]:
    """Return training and evaluation files, preserving each evaluation's own schema."""
    roles = {key: staged[key] for key in ("train", "eval") if key in staged}
    first = dataset_input(0)
    versions = sorted(
        (key for key in staged if re.fullmatch(r"dataset_[0-9]+", key)),
        key=lambda key: (len(key), key),  # dataset_2 precedes dataset_10
    )
    for key in versions:
        try:
            dataset = DatasetAdapter(staged[key])
            if key == first:
                splits = {"train": "train"}
                if len(versions) == 1 and "eval" not in roles and dataset.splits.get("validation"):
                    splits["eval"] = "validation"
            else:
                # A separately supplied dataset can be an unsplit upload (train only).
                splits = {key: "validation" if dataset.splits.get("validation") else "train"}
            for role, split in splits.items():
                if not dataset.splits.get(split):
                    raise DatasetError(
                        DATASET_INVALID, f"{key} has no examples in its {split} split.", role=key
                    )
                path = out / f"{role}.jsonl"
                with path.open("w", encoding="utf-8") as f:
                    for record in islice(dataset.records(split), limit):
                        f.write(canonical_json(record) + "\n")
                roles[role] = path
        except MrlError as exc:
            raise DatasetError(exc.code, f"{key}: {exc.message}", role=key) from exc
    return roles


def _template(tokenizer: Tokenizer, messages: Sequence[Any], prompt: bool) -> list[int]:
    ids = tokenizer.apply_chat_template(
        list(messages), tokenize=True, add_generation_prompt=prompt, return_dict=False
    )
    return [int(i) for i in ids]


def _turn_masks(tokenizer: Tokenizer, messages: Sequence[Mapping[str, Any]]) -> Example:
    full = _template(tokenizer, messages, prompt=False)
    mask = [False] * len(full)
    for i, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        start = _template(tokenizer, messages[:i], prompt=True) if i else []
        through = _template(tokenizer, messages[: i + 1], prompt=False)
        if full[: len(start)] != start or full[: len(through)] != through:
            raise DatasetError(
                NO_CHAT_TEMPLATE,
                "This model's chat template can't mark the assistant's turns.",
                "Turn off assistant_only_loss, or pick a model whose template supports it.",
            )
        for j in range(len(start), len(through)):
            mask[j] = True
    return Example(tuple(full), tuple(mask))


def _with_eos(tokens: list[int], tokenizer: Tokenizer) -> list[int]:
    eos = tokenizer.eos_token_id
    return [*tokens, eos] if eos is not None and (not tokens or tokens[-1] != eos) else tokens


def encode(
    row: Mapping[str, Any], schema: str, tokenizer: Tokenizer, *, mask_prompt: bool
) -> Example:
    """One row as tokens and a loss mask. `mask_prompt`: learn only the assistant's turns
    (conversations) or only the completion (prompt/completion pairs)."""
    if schema == MESSAGES:
        messages = row["messages"]
        if mask_prompt:
            return _turn_masks(tokenizer, messages)
        tokens = _template(tokenizer, messages, prompt=False)
        return Example(tuple(tokens), (True,) * len(tokens))
    prompt, completion = row["prompt"], row["completion"]
    if conversational(row):
        turns = [
            *(prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]),
            *(
                completion
                if isinstance(completion, list)
                else [{"role": "assistant", "content": completion}]
            ),
        ]
        full = _template(tokenizer, turns, prompt=False)
        if not mask_prompt:
            return Example(tuple(full), (True,) * len(full))
        start = _template(tokenizer, turns[: len(turns) - _count(completion)], prompt=True)
        if full[: len(start)] != start:
            raise DatasetError(
                NO_CHAT_TEMPLATE,
                "This model's chat template can't mark where the completion starts.",
                "Turn off completion_only_loss, or pick a model whose template supports it.",
            )
    else:
        start = tokenizer.encode(str(prompt), add_special_tokens=True)
        full = _with_eos(
            start + tokenizer.encode(str(completion), add_special_tokens=False), tokenizer
        )
    cut = len(start) if mask_prompt else 0
    return Example(tuple(full), tuple(i >= cut for i in range(len(full))))


def _count(part: object) -> int:
    return len(part) if isinstance(part, list) else 1


def tokenize(  # noqa: PLR0913 (keyword-only settings)
    path: Path,
    schema: str,
    tokenizer: Tokenizer,
    *,
    mask_prompt: bool,
    max_length: int,
    limit: int | None,
) -> tuple[list[Example], int]:
    """Every record of `path` as an Example cut to `max_length`, and how many were dropped
    because the cut left nothing to learn. No usable example at all is a DATA error."""
    examples: list[Example] = []
    dropped = 0
    for row in rows(path, schema, limit):
        ex = encode(row, schema, tokenizer, mask_prompt=mask_prompt)
        ex = Example(ex.tokens[:max_length], ex.mask[:max_length])
        if len(ex.tokens) < 2 or not ex.targets:
            dropped += 1
            continue
        examples.append(ex)
    if not examples:
        raise DatasetError(
            DATASET_INVALID,
            f"{path.name} has no example with something to learn within max_length tokens.",
            "Raise max_length, or check that the examples have answers.",
        )
    return examples, dropped


@dataclass(frozen=True)
class BatchPlan:
    """Which examples each micro-batch holds. The order of epoch `e` is a permutation seeded by
    (seed, e), so step `s` always sees the same examples: a resumed run needs only the step."""

    examples: int
    batch_size: int
    accumulation: int
    seed: int
    epoch_bounded: bool = True

    @property
    def batches_per_epoch(self) -> int:
        return math.ceil(self.examples / self.batch_size)

    @property
    def steps_per_epoch(self) -> int:
        return math.ceil(self.batches_per_epoch / self.accumulation)

    def total_steps(self, epochs: float, max_steps: int | None) -> int:
        """Optimizer steps the run makes (the same formula as the TRL engine)."""
        if max_steps:
            return max_steps
        return math.ceil(epochs * self.steps_per_epoch)

    def epoch(self, step: int) -> float:
        """Epochs done after `step` optimizer steps."""
        batches = self.batches_per_epoch
        if not self.epoch_bounded:
            return step * self.accumulation / batches
        completed, remainder = divmod(step, self.steps_per_epoch)
        return completed + remainder * self.accumulation / batches

    def micro_batches(self, step: int) -> list[list[int]]:
        """Example indices of each micro-batch of optimizer step `step` (1-based)."""
        batches = self.batches_per_epoch
        if self.epoch_bounded:
            epoch, offset = divmod(step - 1, self.steps_per_epoch)
            first = epoch * batches + offset * self.accumulation
            stop = min(first + self.accumulation, (epoch + 1) * batches)
        else:
            # Old checkpoints packed an accumulation group across epoch boundaries.
            first = (step - 1) * self.accumulation
            stop = first + self.accumulation
        out: list[list[int]] = []
        orders: dict[int, np.ndarray] = {}
        for index in range(first, stop):
            epoch, k = divmod(index, batches)
            if epoch not in orders:
                orders[epoch] = np.random.default_rng([self.seed, epoch]).permutation(self.examples)
            order = orders[epoch]
            out.append(order[k * self.batch_size : (k + 1) * self.batch_size].tolist())
        return out


def pad(batch: Sequence[Example], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Token and mask arrays for one micro-batch, width rounded up to PAD_TO."""
    width = max(len(e.tokens) for e in batch)
    width = PAD_TO * math.ceil(width / PAD_TO)
    tokens = np.full((len(batch), width), pad_id, np.int32)
    mask = np.zeros((len(batch), width), np.float32)
    for i, e in enumerate(batch):
        tokens[i, : len(e.tokens)] = e.tokens
        mask[i, : len(e.mask)] = e.mask
    return tokens, mask
