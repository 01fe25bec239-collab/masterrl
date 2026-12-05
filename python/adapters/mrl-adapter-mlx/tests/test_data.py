"""Records, loss masks and the batch plan, with a small fake tokenizer (no MLX needed)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mrl_adapter_mlx.data import (
    MESSAGES,
    PAD_TO,
    PROMPT_COMPLETION,
    BatchPlan,
    Example,
    dataset_schema,
    encode,
    pad,
    rows,
    tokenize,
)
from mrl_adapter_mlx.failures import DatasetError

EOS = 2


class FakeTokenizer:
    """One token per character; a chat template that writes `<role>content` turns."""

    eos_token_id: int | None = EOS

    def __init__(self, prefix_safe: bool = True) -> None:
        self.prefix_safe = prefix_safe

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return ([1] if add_special_tokens else []) + [10 + ord(c) % 200 for c in text]

    def _render(self, messages: list[dict[str, Any]], prompt: bool) -> str:
        text = "".join(f"<{m['role'][0]}>{m['content']}|" for m in messages)
        if not self.prefix_safe:
            text = f"[{len(messages)}]" + text  # the header changes with the turn count
        return text + ("<a>" if prompt else "")

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        text = self._render(conversation, bool(kwargs.get("add_generation_prompt")))
        return self.encode(text, add_special_tokens=False) if kwargs.get("tokenize") else text


def _decode(tokens: tuple[int, ...]) -> str:
    return "".join(chr(t - 10) for t in tokens if t >= 10)


def _learned(ex: Example) -> str:
    return _decode(tuple(t for t, m in zip(ex.tokens, ex.mask, strict=True) if m))


def _write(tmp: Path, name: str, records: list[Any]) -> Path:
    path = tmp / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


CONVERSATION = {
    "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "AB"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "CD"},
    ]
}


def test_every_assistant_turn_is_learned_and_nothing_else() -> None:
    ex = encode(CONVERSATION, MESSAGES, FakeTokenizer(), mask_prompt=True)
    assert _learned(ex) == "AB|CD|"
    everything = encode(CONVERSATION, MESSAGES, FakeTokenizer(), mask_prompt=False)
    assert all(everything.mask)
    assert everything.tokens == ex.tokens


def test_a_template_that_rewrites_earlier_turns_is_refused() -> None:
    with pytest.raises(DatasetError) as err:
        encode(CONVERSATION, MESSAGES, FakeTokenizer(prefix_safe=False), mask_prompt=True)
    assert err.value.code == "MRL-CAP-016"


def test_text_prompt_and_completion_learn_the_completion_and_eos() -> None:
    row = {"prompt": "say x", "completion": "XY"}
    ex = encode(row, PROMPT_COMPLETION, FakeTokenizer(), mask_prompt=True)
    assert ex.tokens[0] == 1
    assert ex.tokens[-1] == EOS
    assert _learned(ex) == "XY"
    assert sum(ex.mask) == 3  # X, Y and the end token
    full = encode(row, PROMPT_COMPLETION, FakeTokenizer(), mask_prompt=False)
    assert all(full.mask)


def test_conversational_prompt_and_completion_use_the_template() -> None:
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "completion": [{"role": "assistant", "content": "ANS"}],
    }
    ex = encode(row, PROMPT_COMPLETION, FakeTokenizer(), mask_prompt=True)
    assert _learned(ex) == "ANS|"


def test_first_token_is_never_a_target() -> None:
    assert Example((5, 6, 7), (True, True, False)).targets == 1


def test_schema_is_detected_from_the_first_record(tmp_path: Path) -> None:
    assert dataset_schema(_write(tmp_path, "a.jsonl", [CONVERSATION])) == MESSAGES
    pc = _write(tmp_path, "b.jsonl", [{"prompt": "p", "completion": "c"}])
    assert dataset_schema(pc) == PROMPT_COMPLETION
    assert dataset_schema(_write(tmp_path, "c.jsonl", [{"text": "t"}])) is None


def test_records_with_tools_or_bad_shape_stop_the_run(tmp_path: Path) -> None:
    tools = _write(tmp_path, "t.jsonl", [{**CONVERSATION, "tools": []}])
    with pytest.raises(DatasetError, match="tools"):
        list(rows(tools, MESSAGES, None))
    bad = _write(tmp_path, "bad.jsonl", [{"messages": "not a list"}])
    with pytest.raises(DatasetError) as err:
        list(rows(bad, MESSAGES, None))
    assert err.value.code == "MRL-DATA-001"
    assert "Record 1" in err.value.message


def test_tokenize_cuts_to_max_length_and_drops_what_has_nothing_left(tmp_path: Path) -> None:
    long_prompt = {"prompt": "p" * 40, "completion": "c"}
    short = {"prompt": "p", "completion": "cc"}
    path = _write(tmp_path, "pc.jsonl", [long_prompt, short])
    examples, dropped = tokenize(
        path, PROMPT_COMPLETION, FakeTokenizer(), mask_prompt=True, max_length=16, limit=None
    )
    assert dropped == 1
    assert [len(e.tokens) for e in examples] == [5]
    with pytest.raises(DatasetError, match="max_length"):
        tokenize(
            _write(tmp_path, "none.jsonl", [long_prompt]),
            PROMPT_COMPLETION,
            FakeTokenizer(),
            mask_prompt=True,
            max_length=16,
            limit=None,
        )


def test_batch_plan_visits_every_example_once_per_epoch() -> None:
    plan = BatchPlan(examples=10, batch_size=3, accumulation=2, seed=5)
    assert plan.batches_per_epoch == 4
    assert plan.total_steps(1.0, None) == 2
    assert plan.total_steps(3.0, None) == 6
    assert plan.total_steps(3.0, 7) == 7
    first_epoch = [i for step in (1, 2) for batch in plan.micro_batches(step) for i in batch]
    assert sorted(first_epoch) == list(range(10))
    assert plan.epoch(2) == 1.0


def test_batch_plan_is_a_function_of_seed_and_step() -> None:
    plan = BatchPlan(examples=50, batch_size=4, accumulation=2, seed=5)
    again = BatchPlan(examples=50, batch_size=4, accumulation=2, seed=5)
    assert [plan.micro_batches(s) for s in range(1, 20)] == [
        again.micro_batches(s) for s in range(1, 20)
    ]
    other = BatchPlan(examples=50, batch_size=4, accumulation=2, seed=6)
    assert plan.micro_batches(1) != other.micro_batches(1)
    # The second epoch is shuffled differently from the first.
    per_epoch = plan.batches_per_epoch // plan.accumulation
    assert plan.micro_batches(1) != plan.micro_batches(1 + per_epoch)


def test_pad_rounds_the_width_and_masks_the_padding() -> None:
    tokens, mask = pad([Example((5, 6, 7), (False, True, True)), Example((8,), (True,))], 0)
    assert tokens.shape == (2, PAD_TO)
    assert tokens.dtype == np.int32
    assert tokens[0, :3].tolist() == [5, 6, 7]
    assert mask[0].sum() == 2
    assert mask[1].sum() == 1
    assert tokens[1, 1:].sum() == 0


def test_chat_template_prefix_is_only_needed_when_masking_completion() -> None:
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "completion": [{"role": "assistant", "content": "a"}],
    }
    tokenizer = FakeTokenizer(prefix_safe=False)
    with pytest.raises(DatasetError, match="can't mark where"):
        encode(row, PROMPT_COMPLETION, tokenizer, mask_prompt=True)
    ex = encode(row, PROMPT_COMPLETION, tokenizer, mask_prompt=False)
    assert all(ex.mask)
    assert _learned(ex) == "[2]<u>q|<a>a|"


def test_batch_plan_flushes_partial_accumulation_at_epoch_boundary() -> None:
    plan = BatchPlan(examples=10, batch_size=4, accumulation=2, seed=5)
    steps = plan.total_steps(1.0, None)
    assert steps == 2
    first_epoch = [i for step in range(1, steps + 1) for b in plan.micro_batches(step) for i in b]
    assert sorted(first_epoch) == list(range(10))
    assert [len(batch) for batch in plan.micro_batches(2)] == [2]
    assert [len(batch) for batch in plan.micro_batches(3)] == [4, 4]
    assert plan.epoch(2) == 1.0

    legacy = BatchPlan(examples=10, batch_size=4, accumulation=2, seed=5, epoch_bounded=False)
    assert [len(batch) for batch in legacy.micro_batches(2)] == [2, 4]
