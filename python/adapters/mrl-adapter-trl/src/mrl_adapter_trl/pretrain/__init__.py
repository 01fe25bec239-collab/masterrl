"""Small-scale pre-training and continued-training checks."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
from pathlib import Path
from typing import Any

from mrl_adapter_trl.failures import ConfigError, DatasetError
from mrl_runtime.model import ModelInspection


def fresh_model(path: Path, inspection: ModelInspection) -> Any:
    """Initialize from the staged decoder shape without loading its weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    if sum(p.numel() for p in skeleton.parameters()) > min(
        250_000_000, inspection.param_count or 0
    ):
        raise ConfigError(
            "MRL-VAL-003", "Use a matching decoder configuration with up to 250 million parameters."
        )
    return AutoModelForCausalLM.from_config(cfg, trust_remote_code=False, dtype=torch.float32)


def check_context(model: ModelInspection, length: int) -> None:
    if model.context_length and length > model.context_length:
        raise ConfigError(
            "MRL-VAL-003", f"Set max_length to {model.context_length} tokens or fewer."
        )


def check_text(text: str) -> None:
    if not text.strip():
        raise DatasetError("MRL-DATA-001", "Remove blank documents before training.")
