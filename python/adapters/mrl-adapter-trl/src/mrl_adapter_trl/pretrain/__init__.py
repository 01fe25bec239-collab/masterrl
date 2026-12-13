"""Small-scale pre-training and continued-training checks."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
from pathlib import Path
from typing import Any

from mrl_adapter_trl.failures import ConfigError, DatasetError
from mrl_runtime.model import ModelInspection


def check_decoder(path: Path, inspection: ModelInspection, *, fresh: bool) -> None:
    """Compare the expected parameter shapes with safetensors headers, without weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if fresh and (inspection.param_count or 0) > 250_000_000:
        raise ConfigError("MRL-VAL-003", "Use a decoder with up to 250 million parameters.")
    if getattr(cfg, "num_hidden_layers", 0) > len(inspection.tensors):
        raise ConfigError("MRL-VAL-003", "Use weights matching the decoder layer count.")
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    shapes = {t.name: t.shape for t in inspection.tensors}
    if (fresh and sum(p.numel() for p in skeleton.parameters()) > 250_000_000) or any(
        shapes.get(name) != param.shape for name, param in skeleton.named_parameters()
    ):
        raise ConfigError("MRL-VAL-003", "Use complete weights matching the decoder configuration.")


def fresh_model(path: Path) -> Any:
    """Initialize the checked decoder without loading its weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return AutoModelForCausalLM.from_config(cfg, trust_remote_code=False, dtype=torch.float32)


def check_context(model: ModelInspection, length: int) -> None:
    if model.context_length and length > model.context_length:
        raise ConfigError(
            "MRL-VAL-003", f"Set max_length to {model.context_length} tokens or fewer."
        )


def check_text(text: str) -> None:
    if not text.strip():
        raise DatasetError("MRL-DATA-001", "Remove blank documents before training.")
