"""Small-scale pre-training and continued-training checks."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
from pathlib import Path
from typing import Any

from mrl_adapter_trl.failures import ConfigError, DatasetError
from mrl_runtime.model import ModelInspection


def _check_ties(
    path: Path,
    shards: dict[str, str],
    names: dict[str, str],
    ties: dict[str, str],
    invalid: ConfigError,
) -> None:
    """Only a duplicated tied parameter requires reading tensor data."""
    from safetensors import safe_open

    stored = {target: key for key, target in names.items()}

    def tensor(name: str) -> Any:
        key = stored[name]
        with safe_open(path / shards[key], framework="pt", device="cpu") as file:
            return file.get_tensor(key)

    for alias, original in ties.items():
        if alias in stored and original in stored:
            left, right = tensor(alias), tensor(original)
            if left.dtype != right.dtype or not left.equal(right):
                raise invalid


def check_weights(
    path: Path, *, base: Path | None = None, fresh: bool = False, adapter: Any = None
) -> dict[str, str]:
    """Match the exact HF single file or shard index to the model's native state dict."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, LlavaForConditionalGeneration
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightRenaming, rename_source_key

    from mrl_runtime.model import MrlError
    from mrl_runtime.model.headers import read_safetensors_header
    from mrl_runtime.model.inspection import confined_model_file, indexed_safetensors, read_json

    code = "MRL-CAP-251" if base else "MRL-VAL-003"
    invalid = ConfigError(
        code, "Use complete weights matching the model configuration and shard index."
    )
    try:
        index = indexed_safetensors(path)
        single = "adapter_model.safetensors" if adapter is not None else "model.safetensors"
        files = index or [confined_model_file(path, single)]
        if (index and (adapter is not None or (path / single).exists())) or set(
            path.glob("*.safetensors")
        ) != set(files):
            raise invalid
        shapes = {}
        shards = {}
        for file in files:
            for t in read_safetensors_header(file).tensors:
                if t.name in shapes:
                    raise invalid
                shapes[t.name] = t.shape
                shards[t.name] = file.name
        if index:
            layout = read_json(path / "model.safetensors.index.json")
            if not isinstance(layout.get("metadata"), dict) or layout["weight_map"] != shards:
                raise invalid
        if adapter is not None:
            from peft import get_peft_model_state_dict

            if shapes != {k: tuple(v.shape) for k, v in get_peft_model_state_dict(adapter).items()}:
                raise invalid
            return {}
        cfg = AutoConfig.from_pretrained(
            base or path, local_files_only=True, trust_remote_code=False
        )
        configs = (cfg, getattr(cfg, "text_config", None), getattr(cfg, "vision_config", None))
        if any(getattr(sub, "num_hidden_layers", 0) > len(shapes) for sub in configs):
            raise invalid
        with torch.device("meta"):
            skeleton = (
                LlavaForConditionalGeneration(cfg)
                if cfg.model_type == "llava"
                else AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
            )
        if fresh and sum(p.numel() for p in skeleton.parameters()) > 250_000_000:
            raise ConfigError(code, "Use a decoder with up to 250 million parameters.")
        expected = skeleton.state_dict()
        renames = [
            r for r in get_model_conversion_mapping(skeleton) if isinstance(r, WeightRenaming)
        ]
        names = {
            k: rename_source_key(k, renames, [], skeleton.base_model_prefix, expected)[0]
            for k in shapes
        }
        if (
            len(set(names.values())) != len(names)
            or not set(dict(skeleton.named_parameters())).issubset(names.values())
            or any(
                dst not in expected or expected[dst].shape != shapes[src]
                for src, dst in names.items()
            )
        ):
            raise invalid
        _check_ties(path, shards, names, skeleton.all_tied_weights_keys, invalid)
        return names
    except (OSError, ValueError, KeyError, TypeError, MrlError) as exc:
        raise invalid from exc


def restore_weights(
    trainer: Any, path: Path, names: dict[str, str], *, adapter: bool = False
) -> None:
    """Restore exactly the checked weights. Trainer still restores optimizer and RNG."""
    from safetensors.torch import load_file

    def restore(resume_from_checkpoint: str, model: Any = None) -> None:
        target = trainer.model if model is None else model
        if adapter:
            from peft import set_peft_model_state_dict

            weights = load_file(path / "adapter_model.safetensors")
            result = set_peft_model_state_dict(target, weights)
            if result.unexpected_keys:
                raise ConfigError("MRL-CAP-251", "Use adapter weights matching the training run.")
            return
        state = {
            names[k]: v for file in path.glob("*.safetensors") for k, v in load_file(file).items()
        }
        for key, source in target.all_tied_weights_keys.items():
            if key not in state:
                state[key] = state[source]
        target.load_state_dict(state, strict=True)

    trainer._load_from_checkpoint = restore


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
