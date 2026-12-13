"""Shared P42 training and scoring text preparation, independent of TRL."""

from typing import Any


def normalize_tokenizer(tokenizer: Any) -> None:
    """Keep automatic BOS while disabling a second EOS from the post-processor."""
    probe = tokenizer("x", return_special_tokens_mask=True)
    ids, special = probe["input_ids"], probe["special_tokens_mask"]
    if ids and special[-1] and ids[-1] == tokenizer.eos_token_id:
        tokenizer.add_bos_token = bool(special[0] and ids[0] == tokenizer.bos_token_id)
        tokenizer.add_eos_token = False


def render(tokenizer: Any, prompt: Any, answer: Any) -> tuple[str, str]:
    """Format message records with this model's template."""
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if isinstance(answer, str):
        answer = [{"role": "assistant", "content": answer}]
    prefix: str = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    full: str = tokenizer.apply_chat_template(prompt + answer, tokenize=False)
    if not full.startswith(prefix) or not full[len(prefix) :].strip():
        raise ValueError("The template did not preserve the prompt and answer.")
    return prefix, full[len(prefix) :]


def prefix_text(tokenizer: Any, prompt: str) -> str:
    """Remove a template BOS only if the tokenizer inserts another one."""
    bos = tokenizer.bos_token_id
    if (
        tokenizer.bos_token
        and prompt.startswith(tokenizer.bos_token)
        and tokenizer(prompt)["input_ids"][:2] == [bos, bos]
    ):
        return prompt.removeprefix(tokenizer.bos_token)
    return prompt


def answer_text(tokenizer: Any, answer: str) -> str:
    """TRL checks for an exact EOS suffix, even when a template adds a newline."""
    if answer.rstrip().endswith(tokenizer.eos_token):
        return answer.rstrip()
    return answer + str(tokenizer.eos_token)
