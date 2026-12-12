"""Read P27 splits or staged files, validate P15 records and render explicit prompts."""

# pyright: reportMissingImports=false

from collections.abc import Iterator, Mapping
from itertools import islice
from pathlib import Path
from typing import Any

from mrl_adapter_trl.failures import ConfigError, DatasetError
from mrl_adapter_trl.preference.config import Settings, dataset_schema
from mrl_adapter_trl.rl import _rows as online_rows
from mrl_adapter_trl.rl.rewards import reward_inputs
from mrl_adapter_trl.sft import DATASET_INVALID, NO_CHAT_TEMPLATE, dataset_roles
from mrl_runtime.adapter import ResolvedConfig
from mrl_runtime.data.adapter import DatasetAdapter, canonical_json
from mrl_runtime.data.readers import Limits, read_records
from mrl_runtime.data.validate import RecordValidator


def tokenizer_for(path: Path) -> Any:
    """Use only the inspected local tokenizer."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if not tokenizer.eos_token:
        raise ConfigError("MRL-VAL-003", "The tokenizer needs an end-of-sequence token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def columns(row: dict[str, Any], method: str, tokenizer: Any) -> dict[str, Any]:
    """Render mixed text/chat records to one Arrow layout and omit annotation metadata."""
    if method == "online_dpo":
        result = dict(row)
        keys = ()
    elif method == "kto":
        keys = ("completion",)
        result = {"prompt": row["prompt"], "completion": row["completion"], "label": row["label"]}
    else:
        keys = ("chosen", "rejected")
        result = {k: row[k] for k in ("prompt", *keys)}
        if method == "reward_model":
            result["margin"] = row.get("margin", 0.0)
            if not -1e30 <= result["margin"] <= 1e30:
                raise DatasetError(DATASET_INVALID, "The preference margin is out of range.")
    if not any(isinstance(result[k], list) for k in ("prompt", *keys)):
        return result
    from jinja2 import TemplateError  # noqa: PLC0415

    if not tokenizer.chat_template:
        raise ConfigError(NO_CHAT_TEMPLATE, "This model needs a chat template for message data.")
    prompt = result["prompt"]
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    try:
        prefix = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        result["prompt"] = prefix
        for key in keys:
            answer = result[key]
            if isinstance(answer, str):
                answer = [{"role": "assistant", "content": answer}]
            full = tokenizer.apply_chat_template(prompt + answer, tokenize=False)
            if not full.startswith(prefix) or not full[len(prefix) :].strip():
                raise DatasetError(
                    DATASET_INVALID, "The template did not preserve the prompt and answer."
                )
            result[key] = full[len(prefix) :]
    except (TemplateError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise DatasetError(
            DATASET_INVALID, "The chat template could not render this record."
        ) from exc
    return result


def _rows(path: Path, cfg: ResolvedConfig, limit: int | None) -> Iterator[dict[str, Any]]:
    if cfg.algorithm == "online_dpo":
        yield from online_rows(path, limit, needs=reward_inputs(cfg.raw.get("reward")))
        return
    validator = RecordValidator(dataset_schema(cfg.algorithm))
    for record in read_records(path, limits=Limits(max_records=limit)):
        if record.defect:
            raise DatasetError(DATASET_INVALID, f"Record {record.number} cannot be read.")
        if defects := validator.defects(record.value):
            raise DatasetError(DATASET_INVALID, f"Record {record.number}: {defects[0].message}")
        yield record.value


def _paths(
    staged: Mapping[str, Path], out: Path, cfg: ResolvedConfig, limit: int | None
) -> dict[str, Path]:
    schema = dataset_schema(cfg.algorithm)
    for role in ("dataset_0", "dataset_1"):
        if role in staged and DatasetAdapter(staged[role]).schema_id != schema:
            raise DatasetError(DATASET_INVALID, f"{cfg.algorithm} needs {schema} data.")
    paths = dataset_roles(staged, out, limit)
    if "dataset_2" in staged:
        raise DatasetError(DATASET_INVALID, "Choose at most one evaluation dataset.")
    if "dataset_1" in staged:
        dataset = DatasetAdapter(staged["dataset_1"])
        split = next((s for s in ("validation", "test", "train") if dataset.splits.get(s)), "train")
        paths["eval"] = out / "evaluation.jsonl"
        with paths["eval"].open("w", encoding="utf-8") as file:
            for row in islice(dataset.records(split), limit):
                file.write(canonical_json(row) + "\n")
    if "train" not in paths:
        raise ConfigError("MRL-VAL-002", "Stage a training dataset with a train split.")
    if "eval" in paths and cfg.algorithm == "online_dpo":
        raise DatasetError(DATASET_INVALID, "Online DPO supports training prompts only.")
    return paths


def read_data(  # noqa: PLR0913, PLR0917
    staged: Mapping[str, Path],
    out: Path,
    cfg: ResolvedConfig,
    settings: Settings,
    tokenizer: Any,
    limit: int | None,
) -> dict[str, list[dict[str, Any]]]:
    """Check every example used. Never train on an empty or truncated answer."""
    paths = _paths(staged, out, cfg, limit)
    result = {}
    for role in ("train", "eval"):
        if role not in paths:
            continue
        rows = []
        for index, raw in enumerate(_rows(paths[role], cfg, limit), 1):
            row = columns(raw, cfg.algorithm, tokenizer)
            _check_tokens(row, tokenizer, settings, index)
            rows.append(row)
        if not rows or (cfg.algorithm == "kto" and len(rows) < 2):
            raise DatasetError(DATASET_INVALID, f"Too few examples in the {role} dataset.")
        result[role] = rows
    return result


def _check_tokens(row: dict[str, Any], tokenizer: Any, settings: Settings, index: int) -> None:
    prompt = row["prompt"]
    answers = [row[k] for k in ("chosen", "rejected", "completion") if k in row]
    if not prompt.strip() or any(not a.strip() for a in answers):
        raise DatasetError(DATASET_INVALID, f"Record {index} has an empty prompt or answer.")
    if not answers:
        longest = len(tokenizer(prompt)["input_ids"]) + settings.max_new_tokens
    else:
        sequences = [
            tokenizer(
                prompt + a + ("" if a.endswith(tokenizer.eos_token) else tokenizer.eos_token),
                add_special_tokens=False,
            )["input_ids"]
            for a in answers
        ]
        if len(sequences) == 2 and sequences[0] == sequences[1]:
            raise DatasetError(
                DATASET_INVALID, f"Record {index} gives identical tokenized answers."
            )
        longest = max(map(len, sequences)) + int(tokenizer.bos_token_id is not None)
    if longest > settings.max_length:
        raise DatasetError(
            DATASET_INVALID, f"Record {index} exceeds max_length. Shorten it or increase the limit."
        )
