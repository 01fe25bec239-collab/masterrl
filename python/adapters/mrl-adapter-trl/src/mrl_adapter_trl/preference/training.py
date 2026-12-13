"""Pinned trainer setup shared by the preference engine."""

# pyright: reportMissingImports=false

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from mrl_adapter_trl.common import Device, Flags, make_bridge
from mrl_adapter_trl.config import CommonBlock
from mrl_adapter_trl.failures import DatasetError
from mrl_adapter_trl.preference.config import METHODS, REFERENCE, Settings, excluded, trainer_types
from mrl_adapter_trl.rl import _resume_learning_rate
from mrl_adapter_trl.sft import OPTIMIZERS, _device_for, _metric_sources, _weight_dtype
from mrl_runtime.adapter import HardwareProfile, JobContext, ResourceEstimate
from mrl_runtime.estimate import DeviceSpec, Headroom, Topology, TrainConfig, estimate
from mrl_runtime.estimate.memory import DEFAULT_TARGETS
from mrl_runtime.model import ModelInspection
from mrl_runtime.rewards_client import RewardClient, Sample


def precision(common: CommonBlock, device: Device) -> str:
    """Use the actual or requested GPU's precision for both the job and its estimate."""
    if common.precision != "auto":
        return common.precision
    return ("bf16" if device.bf16 else "fp16") if device.kind == "cuda" else "fp32"


def memory(
    method: str,
    model: ModelInspection,
    common: CommonBlock,
    settings: Settings,
    hw: HardwareProfile,
) -> ResourceEstimate:
    """Count both answers in the paired forward pass and only live reference weights."""
    device = _device_for(hw)
    strategy = common.update.strategy
    dtype = _weight_dtype(precision(common, device), strategy)
    separate = method in REFERENCE and not settings.precompute_ref_log_probs
    targets = common.update.lora.target_modules
    if method == "reward_model":
        # The classification head emits one score, independent of the embedding vocabulary.
        model = replace(model, shape=replace(model.shape, vocab_size=1))
    config = TrainConfig(
        method=strategy,
        seq_len=settings.max_length,
        micro_batch=settings.per_device_train_batch_size * (1 if method == "kto" else 2),
        weight_dtype=dtype,
        activation_dtype=dtype,
        # These trainers upcast the unquantized weights during k-bit preparation.
        qlora_fp32_non_quantized=strategy == "qlora"
        and dtype == "float16"
        and method in {"orpo", "cpo", "simpo"},
        optimizer=OPTIMIZERS[settings.optim],
        grad_checkpointing=settings.gradient_checkpointing,
        lora_rank=common.update.lora.r,
        lora_targets=DEFAULT_TARGETS if isinstance(targets, str) else tuple(targets),
        reference=("separate" if strategy == "full" else "adapter_disabled")
        if separate
        else "none",
        reference_dtype=dtype,
    )
    kind = {"cuda": "gpu", "mps": "unified", "cpu": "cpu"}[device.kind]
    spec = DeviceSpec(kind, device.memory_gib, device.kind, Headroom())  # type: ignore[arg-type]
    result = estimate(model, config, Topology(spec))
    peak = result.devices[0].peak
    note = (
        "precomputed log probabilities" if settings.precompute_ref_log_probs else config.reference
    )
    return ResourceEstimate(
        (peak.low, peak.high),
        settings.max_steps,
        assumptions=(*result.assumptions, f"Reference: {note}"),
    )


def reward_function(client: RewardClient, eos_token_ids: set[int]) -> Callable[..., list[float]]:
    """OnlineDPO orders both halves by prompt. Keep each pair in one reward group."""

    def rank(
        prompts: list[str],
        completions: list[str],
        completion_ids: list[list[int]],
        trainer_state: Any,
        **columns: Any,
    ) -> list[float]:
        samples = []
        messages = columns.get("mrl_messages")
        half = len(prompts) // 2
        for i, (prompt, text, ids) in enumerate(
            zip(prompts, completions, completion_ids, strict=True)
        ):
            target = columns["reference"][i]
            if tests := columns["verifier_tests"][i]:
                target = {
                    **(target if isinstance(target, dict) else {"answer": target}),
                    "verifier": {"tests": tests},
                }
            stop = next((n for n, token in enumerate(ids, 1) if token in eos_token_ids), None)
            samples.append(
                Sample(
                    prompt,
                    text,
                    group_id=str(i % half),
                    reference=target,
                    episode={"mrl_messages": messages[i]} if messages and messages[i] else None,
                    completion_token_count=stop or len(ids),
                    finish_reason="stop" if stop else "length",
                )
            )
        scores = []
        for outcome in client.score(samples, trainer_step=trainer_state.global_step):
            if outcome.value is None or not math.isfinite(outcome.value):
                raise DatasetError("MRL-CAP-383", "Online DPO needs a score for both answers.")
            scores.append(outcome.value)
        return scores

    return rank


def build(  # noqa: PLR0913
    ctx: JobContext,
    *,
    common: CommonBlock,
    settings: Settings,
    device: Device,
    tokenizer: Any,
    data: dict[str, list[dict[str, Any]]],
    flags: Flags,
    client: RewardClient | None,
) -> tuple[Any, Any]:
    """Build one HF trainer and the standard pausable MasterRL callback."""
    from datasets import Dataset  # noqa: PLC0415
    from peft import LoraConfig  # noqa: PLC0415
    from transformers import BitsAndBytesConfig, PrinterCallback  # noqa: PLC0415

    method = ctx.config.algorithm
    config_type, trainer_type = trainer_types(method)
    strategy = common.update.strategy
    precision_name = precision(common, device)
    kwargs: dict[str, Any] = {
        "dtype": _weight_dtype(precision_name, strategy),
        "local_files_only": True,
        "device_map": {"": 0} if device.kind == "cuda" else None,
        "use_safetensors": True,
    }
    extra: dict[str, Any] = {}
    if strategy != "full":
        lora = common.update.lora
        rm = method == "reward_model"
        extra["peft_config"] = LoraConfig(
            r=lora.r,
            lora_alpha=lora.alpha,
            lora_dropout=lora.dropout,
            target_modules=lora.target_modules,
            task_type="SEQ_CLS" if rm else "CAUSAL_LM",
            modules_to_save=["score"] if rm else None,
        )
    if strategy == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=kwargs["dtype"],
            llm_int8_skip_modules=["score"] if method == "reward_model" else None,
        )
    eos_token_ids: set[int] = set()
    if client is not None:
        extra["reward_funcs"] = reward_function(client, eos_token_ids)
    if "eval" in data:
        extra["eval_dataset"] = Dataset.from_list(data["eval"])
    options = settings.model_dump(exclude=excluded(method))
    options.update(METHODS[method][1])
    if method in ("dpo", "ipo"):
        options["loss_type"] = [options["loss_type"]]
    args = config_type(
        output_dir=str(ctx.work_dir / "trainer"),
        seed=common.seed,
        data_seed=common.seed,
        model_init_kwargs=kwargs,
        trust_remote_code=False,
        use_cpu=device.kind == "cpu",
        bf16=precision_name == "bf16",
        fp16=precision_name == "fp16",
        report_to=[],
        disable_tqdm=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_nan_inf_filter=False,
        dataloader_pin_memory=device.kind == "cuda",
        eval_strategy="steps" if "eval" in data else "no",
        eval_steps=settings.save_steps,
        per_device_eval_batch_size=settings.per_device_train_batch_size,
        **options,
    )
    trainer = trainer_type(
        model=str(ctx.staged_paths["model"]),
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(data["train"]),
        **extra,
    )
    if client is not None:
        eos_token_ids.update(trainer.eos_token_ids)
    if not len(trainer.train_dataset):
        raise DatasetError("MRL-DATA-001", "No usable examples fit the context limit.")
    bridge = make_bridge(
        flags,
        sources=_metric_sources(method),
        kind="full_resume" if strategy == "full" else "adapter_only",
        method=strategy,
        sampler=None,
        samples_every=0,
    )
    bridge.on_train_begin = _resume_learning_rate
    trainer.remove_callback(PrinterCallback)
    trainer.add_callback(bridge)
    return trainer, bridge
