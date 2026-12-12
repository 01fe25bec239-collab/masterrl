"""Preference training and scalar reward models for the installed TRL worker."""

# pyright: reportMissingImports=false

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrl_adapter_trl.common import CHECKPOINT_MANIFEST, Device, Flags, detect_device
from mrl_adapter_trl.config import CommonBlock
from mrl_adapter_trl.failures import AdapterError, ConfigError, DatasetError
from mrl_adapter_trl.preference.config import (
    METHODS,
    PRECOMPUTE,
    Settings,
    dataset_schema,
    excluded,
    parse,
    trainer_types,
)
from mrl_adapter_trl.preference.data import read_data, tokenizer_for
from mrl_adapter_trl.preference.training import build, memory
from mrl_adapter_trl.rl import TrlEngine as OnlineEngine
from mrl_adapter_trl.rl import _reward_client
from mrl_adapter_trl.sft import (
    CANNOT_RESUME,
    DRY_RUN_RECORDS,
    EXPORT_JOBS,
    L1_SAMPLE_RECORDS,
    _device_for,
    _model_issues,
    _resume_issues,
    _resume_step,
    _role,
)
from mrl_runtime.adapter import (
    ExportContext,
    ExportResult,
    HardwareProfile,
    Issue,
    JobContext,
    PreparedJob,
    ResolvedConfig,
    ResourceEstimate,
    TargetDevice,
    ValidationReport,
    ValidationRequest,
)
from mrl_runtime.model import ModelInspection, MrlError, inspect_model

STATE = "preference.json"


def _export_job(cfg: ResolvedConfig) -> bool:
    return str(cfg.raw.get("job_kind", "TRAIN")).upper() in EXPORT_JOBS


def _inspect(
    cfg: ResolvedConfig,
    staged: Mapping[str, Path],
    device: Device,
    common: CommonBlock,
    settings: Settings,
) -> ModelInspection:
    inputs = cfg.raw.get("inputs")
    if "reference_model" in staged or (
        isinstance(inputs, Mapping) and "reference_model_version_id" in inputs
    ):
        raise ConfigError("MRL-VAL-003", "These trainers do not accept a separate reference model.")
    if "model_adapter" in staged or "model" not in staged:
        raise ConfigError("MRL-VAL-002", "Stage a full base model for preference training.")
    if device.kind != "cuda" and (
        common.update.strategy == "qlora"
        or settings.optim != "adamw_torch"
        or common.precision == "fp16"
    ):
        raise ConfigError("MRL-CAP-250", "QLoRA, 8-bit optimizers and fp16 require an NVIDIA GPU.")
    if common.precision == "bf16" and not device.bf16 and device.kind == "cuda":
        raise ConfigError("MRL-VAL-003", f"{device.name} cannot train in bf16.")
    if cfg.algorithm == "online_dpo" and not isinstance(cfg.raw.get("reward"), Mapping):
        raise ConfigError("MRL-CAP-242", "Online DPO needs a published reward.")
    model = inspect_model(staged["model"])
    if issues := _model_issues(model, cfg.algorithm):
        raise ConfigError(issues[0].code, issues[0].message)
    if model.context_length and settings.max_length > model.context_length:
        raise ConfigError(
            "MRL-VAL-003", f"Set max_length to {model.context_length} tokens or fewer."
        )
    targets = common.update.lora.target_modules
    if common.update.strategy != "full" and isinstance(targets, list):
        modules = {
            t.name.removesuffix(".weight")
            for t in model.tensors
            if len(t.shape) == 2 and t.name.endswith(".weight")
        }
        if model.shape.tie_word_embeddings:
            modules.add("lm_head")
        for target in targets:
            if target == "lm_head" and cfg.algorithm in PRECOMPUTE | {"reward_model"}:
                raise ConfigError(
                    "MRL-VAL-003", f"Remove lm_head from target_modules for {cfg.algorithm}."
                )
            if not any(name == target or name.endswith(f".{target}") for name in modules):
                raise ConfigError(
                    "MRL-VAL-003", f"No layer matches {target}. Choose a model layer or all-linear."
                )
    return model


def _identity(cfg: ResolvedConfig, common: CommonBlock) -> dict[str, Any]:
    reward = cfg.raw.get("reward") or {}
    return {
        "algorithm": cfg.algorithm,
        "switch": METHODS[cfg.algorithm][1],
        "role": "reward_model" if cfg.algorithm == "reward_model" else "policy",
        "seed": common.seed,
        "update": common.update.model_dump(),
        "base_model_sha256": cfg.raw.get("base_model_sha256"),
        "reward_hash": reward.get("exec_sha256") if cfg.algorithm == "online_dpo" else None,
    }


def _resume(path: Path, cfg: ResolvedConfig, common: CommonBlock) -> dict[str, Any]:
    if issues := _resume_issues(path, common.update.strategy != "full"):
        raise ConfigError(issues[0].code, issues[0].message)
    try:
        doc = json.loads((path / STATE).read_text(encoding="utf-8"))
        manifest = json.loads((path / CHECKPOINT_MANIFEST).read_text(encoding="utf-8"))
        if (
            not isinstance(doc, dict)
            or type(doc.get("step")) is not int
            or doc["step"] != _resume_step(path)
            or doc["step"] != manifest["step"]
            or any(doc[key] != value for key, value in _identity(cfg, common).items())
            or (cfg.algorithm == "online_dpo" and not isinstance(doc["reward"], dict))
        ):
            raise ValueError
    except (OSError, TypeError, KeyError, ValueError) as exc:
        raise ConfigError(
            CANNOT_RESUME, "This checkpoint lacks matching preference training state."
        ) from exc
    return doc


class TrlEngine(OnlineEngine):
    """Route preference methods here and retain the existing online, SFT and CPT paths."""

    def validate(self, req: ValidationRequest) -> ValidationReport:
        cfg = req.config
        if cfg.algorithm not in METHODS:
            return super().validate(req)
        if _export_job(cfg):
            return ValidationReport(tuple(self._export_issues(cfg, req.staged_paths)))
        try:
            common, settings = parse(cfg)
            self._inspection = _inspect(
                cfg, req.staged_paths, _device_for(req.hardware), common, settings
            )
            trainer_types(cfg.algorithm)
            tokenizer = tokenizer_for(req.staged_paths["model"])
            with tempfile.TemporaryDirectory() as scratch:
                read_data(
                    req.staged_paths, Path(scratch), cfg, settings, tokenizer, L1_SAMPLE_RECORDS
                )
            if "resume_from" in req.staged_paths:
                _resume(req.staged_paths["resume_from"], cfg, common)
        except (AdapterError, MrlError) as exc:
            return ValidationReport((Issue(exc.code, exc.message),))
        return ValidationReport()

    def estimate(self, cfg: ResolvedConfig, hw: HardwareProfile) -> ResourceEstimate:
        if cfg.algorithm not in METHODS:
            return super().estimate(cfg, hw)
        if _export_job(cfg):
            return ResourceEstimate()
        common, settings = parse(cfg)
        if self._inspection is None:
            return ResourceEstimate(total_steps=settings.max_steps)
        return memory(cfg.algorithm, self._inspection, common, settings, hw)

    def prepare(self, ctx: JobContext) -> PreparedJob:
        cfg = ctx.config
        method = cfg.algorithm
        if method not in METHODS or _export_job(cfg):
            return super().prepare(ctx)
        common, settings = parse(cfg)
        if ctx.smoke_steps:
            settings = settings.model_copy(
                update={"max_steps": min(settings.max_steps, ctx.smoke_steps)}
            )
        target = TargetDevice.from_spec(cfg.raw.get("target_device")) if ctx.dry_run else None
        device = detect_device()
        self._inspection = _inspect(
            cfg, ctx.staged_paths, _device_for(HardwareProfile(target=target)), common, settings
        )
        self._resume = ctx.resume_from
        state = _resume(ctx.resume_from, cfg, common) if ctx.resume_from else {}
        self._start_step = state.get("step", 0)
        self._total_steps = settings.max_steps
        tokenizer = tokenizer_for(ctx.staged_paths["model"])
        try:
            data = read_data(
                ctx.staged_paths,
                ctx.scratch_dir,
                cfg,
                settings,
                tokenizer,
                DRY_RUN_RECORDS if ctx.dry_run else None,
            )
        except MrlError as exc:
            raise DatasetError(exc.code, exc.message) from exc
        effective = {
            "algorithm": method,
            "common": common.model_dump(),
            "schema": dataset_schema(method),
            "engine": {**settings.model_dump(exclude=excluded(method)), **METHODS[method][1]},
        }
        if ctx.dry_run:
            return PreparedJob(effective, self._total_steps)
        if method == "online_dpo":
            self._rl_client = _reward_client(ctx)
            if state:
                self._rl_client.load_state_dict(state["reward"])
        self._trainer, self._bridge = build(
            ctx,
            common=common,
            settings=settings,
            device=device,
            tokenizer=tokenizer,
            data=data,
            flags=Flags(self.pause_requested, self.cancel_requested, self.checkpoint_requested),
            client=self._rl_client,
        )
        self._checkpoint(_identity(cfg, common))
        return PreparedJob(effective, self._total_steps)

    def _checkpoint(self, identity: dict[str, Any]) -> None:
        # The bridge blocks until the harness has hashed and moved the whole folder.
        emit = self._bridge.on_save

        def saved(args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            doc = {**identity, "step": state.global_step}
            if self._rl_client:
                doc["reward"] = self._rl_client.state_dict()
            (path / STATE).write_text(json.dumps(doc, allow_nan=False), encoding="utf-8")
            emit(args, state, control, **kwargs)

        self._bridge.on_save = saved

    def export(self, ctx: ExportContext) -> ExportResult:
        if ctx.config.algorithm not in METHODS:
            return super().export(ctx)
        try:
            doc = json.loads((ctx.checkpoint_path / STATE).read_text(encoding="utf-8"))
            if doc["algorithm"] != ctx.config.algorithm:
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ConfigError(
                "MRL-VAL-003", "Choose a checkpoint from the same training method."
            ) from exc
        if ctx.config.algorithm != "reward_model":
            return super().export(ctx)
        if (
            ctx.format != "hf-peft-adapter"
            and (ctx.checkpoint_path / "adapter_config.json").is_file()
        ):
            files = self._merge_reward(ctx)
        else:
            files = super().export(ctx).files
        (ctx.output_dir / STATE).write_text(json.dumps({"role": "reward_model"}), encoding="utf-8")
        return ExportResult(ctx.format, (*files, (STATE, "reward_model")))

    def _merge_reward(self, ctx: ExportContext) -> tuple[tuple[str, str], ...]:
        from peft import PeftModel  # noqa: PLC0415
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

        if self._export_model is None:
            raise ConfigError("MRL-VAL-002", "Stage the original base model to merge this adapter.")
        model = AutoModelForSequenceClassification.from_pretrained(
            self._export_model,
            num_labels=1,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            ctx.checkpoint_path, local_files_only=True, trust_remote_code=False
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        merged = PeftModel.from_pretrained(
            model, ctx.checkpoint_path, local_files_only=True
        ).merge_and_unload()
        merged.config.role = "reward_model"
        merged.save_pretrained(ctx.output_dir)
        tokenizer.save_pretrained(ctx.output_dir)
        return tuple(
            (p.name, _role(p.name)) for p in sorted(ctx.output_dir.iterdir()) if p.is_file()
        )
