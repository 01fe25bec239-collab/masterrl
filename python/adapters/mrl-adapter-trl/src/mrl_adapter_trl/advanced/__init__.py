"""Small, single-machine trainers on the existing TRL worker protocol."""

# pyright: reportMissingImports=false
# ruff: noqa: PLC0415 -- load trainer dependencies only in a worker or fixture
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mrl_adapter_trl.advanced.settings import LOGIT, MM, SCHEMAS, Common, Logit, Train, parse
from mrl_adapter_trl.common import CHECKPOINT_MANIFEST, Flags, detect_device, make_bridge
from mrl_adapter_trl.failures import AdapterError, ConfigError, DatasetError
from mrl_adapter_trl.multimodal import encode
from mrl_adapter_trl.preference import TrlEngine as PreferenceEngine
from mrl_adapter_trl.preference import _export_job
from mrl_adapter_trl.preference.data import tokenizer_for
from mrl_adapter_trl.pretrain import (
    check_context,
    check_text,
    check_weights,
    fresh_model,
    restore_weights,
)
from mrl_adapter_trl.sft import (
    CANNOT_RESUME,
    DRY_RUN_RECORDS,
    L1_SAMPLE_RECORDS,
    _metric_sources,
    _model_issues,
    _resume_issues,
    _resume_step,
    _rows,
    dataset_roles,
)
from mrl_runtime.adapter import (
    HardwareProfile,
    Issue,
    JobContext,
    PreparedJob,
    ResolvedConfig,
    ResourceEstimate,
    ValidationReport,
    ValidationRequest,
)
from mrl_runtime.data.readers import Limits, read_records
from mrl_runtime.data.validate import RecordValidator
from mrl_runtime.model import ModelInspection, MrlError, inspect_model

STATE = "advanced.json"


def _inspect(path: Path, method: str) -> ModelInspection:
    model = inspect_model(path)
    issues = _model_issues(model, method)
    if issues and not (method == MM and model.vision and issues[0].code == "MRL-CAP-001"):
        raise ConfigError(issues[0].code, issues[0].message)
    if method == MM and model.model_type != "llava":
        raise ConfigError("MRL-VAL-003", "Choose a LLaVA model with a CLIP tower.")
    if method != MM and not (model.architecture or "").endswith("ForCausalLM"):
        raise ConfigError("MRL-VAL-003", "Choose a causal language model.")
    check_weights(path, fresh=method == "pretrain_clm")
    return model


def _prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    return tokenizer.encode(prompt, add_special_tokens=False)


def _example(row: dict[str, Any], tokenizer: Any, settings: Train, config: Any) -> dict[str, Any]:
    if config is not None:
        return encode(row, tokenizer, config, settings.max_length)
    if "text" in row:
        check_text(row["text"])
        ids = tokenizer.encode(row["text"])
        if not ids or ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        ids = ids[: settings.max_length]
        if len(ids) < 2:
            raise DatasetError("MRL-DATA-001", "Each document needs at least two tokens.")
        return {"input_ids": ids, "labels": ids}
    prompt = row["prompt"]
    if isinstance(prompt, list):
        if not tokenizer.chat_template:
            raise ConfigError("MRL-CAP-016", "Choose a tokenizer with a chat template.")
        prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    check_text(prompt)
    ids = _prompt_ids(tokenizer, prompt)
    if isinstance(settings, Logit):
        if not ids or len(ids) + settings.max_completion_length > settings.max_length:
            raise DatasetError(
                "MRL-DATA-001", "Leave room in max_length for the prompt and generated tokens."
            )
        return {"prompt": prompt}
    answer = row.get("teacher_completion", "")
    check_text(answer)
    target = tokenizer.encode(answer, add_special_tokens=False)
    if not ids or not target or len(ids) + len(target) + 1 > settings.max_length:
        raise DatasetError(
            "MRL-DATA-001", "Fit a complete prompt and teacher answer in max_length."
        )
    target.append(tokenizer.eos_token_id)
    return {"input_ids": ids + target, "labels": [-100] * len(ids) + target}


def _identity(cfg: ResolvedConfig, common: Common) -> dict[str, Any]:
    return {
        "algorithm": cfg.algorithm,
        "seed": common.seed,
        "base": cfg.raw.get("base_model_sha256"),
        "teacher": cfg.common.get("teacher_model_version_id"),
        "teacher_hash": cfg.raw.get("teacher_model_sha256"),
    }


def _resume_at(path: Path, identity: dict[str, Any]) -> int:
    if issues := _resume_issues(path, False):
        raise ConfigError(issues[0].code, issues[0].message)
    try:
        step = _resume_step(path)
        manifest = json.loads((path / CHECKPOINT_MANIFEST).read_text(encoding="utf-8"))
        if manifest["step"] != step or json.loads((path / STATE).read_text(encoding="utf-8")) != {
            **identity,
            "step": step,
        }:
            raise ValueError
    except (ValueError, TypeError, OSError, KeyError) as exc:
        raise ConfigError(
            CANNOT_RESUME, "Choose a checkpoint from the same method, model, teacher and seed."
        ) from exc
    return step


def _cpt(cfg: ResolvedConfig, paths: Mapping[str, Path], limit: int | None) -> None:
    model = inspect_model(paths["model"])
    check_context(model, cfg.engine.get("max_length", 1024))
    check_weights(paths["model"])
    for split in ("train", "eval"):
        if split in paths:
            for row in _rows(paths[split], "pretrain.text.v1", limit):
                check_text(row["text"])


class TrlEngine(PreferenceEngine):
    """Dispatch advanced methods while retaining the installed training families."""

    _teacher_params = 0

    def validate(self, req: ValidationRequest) -> ValidationReport:
        cfg = req.config
        try:
            if cfg.algorithm not in SCHEMAS:
                report = super().validate(req)
                if (
                    cfg.algorithm == "cpt"
                    and report.ok
                    and not _export_job(cfg)
                    and "train" in req.staged_paths
                ):
                    _cpt(cfg, req.staged_paths, L1_SAMPLE_RECORDS)
                    cpt, _ = self._settings(cfg)
                    if "resume_from" in req.staged_paths and cpt and cpt.strategy == "full":
                        check_weights(
                            req.staged_paths["resume_from"], base=req.staged_paths["model"]
                        )
                return report
            if _export_job(cfg):
                return ValidationReport(
                    tuple(
                        self._export_issues(
                            cfg,
                            {
                                k: v
                                for k, v in req.staged_paths.items()
                                if k != "model" or cfg.algorithm != MM
                            },
                        )
                    )
                )
            common, settings = parse(cfg)
            with tempfile.TemporaryDirectory() as tmp:
                paths = dataset_roles(req.staged_paths, Path(tmp), L1_SAMPLE_RECORDS)
                self._data(cfg, paths, settings, L1_SAMPLE_RECORDS)
            if "resume_from" in paths:
                _resume_at(paths["resume_from"], _identity(cfg, common))
                check_weights(paths["resume_from"], base=paths["model"])
        except (AdapterError, MrlError) as exc:
            return ValidationReport((Issue(exc.code, exc.message),))
        return ValidationReport()

    def _data(
        self, cfg: ResolvedConfig, paths: Mapping[str, Path], settings: Train, limit: int | None
    ) -> tuple[Any, list[dict[str, Any]]]:
        from transformers import AutoConfig

        method = cfg.algorithm
        if "model" not in paths or "train" not in paths or "model_adapter" in paths:
            raise ConfigError("MRL-VAL-002", "Stage a full model and a training dataset.")
        self._inspection = model = _inspect(paths["model"], method)
        check_context(model, settings.max_length)
        tokenizer = tokenizer_for(paths["model"])
        self._teacher_params = 0
        if method == LOGIT:
            if "teacher" not in paths or not cfg.common.get("teacher_model_version_id"):
                raise ConfigError("MRL-VAL-002", "Choose a local teacher model version.")
            teacher = _inspect(paths["teacher"], method)
            check_context(teacher, settings.max_length)
            if (
                teacher.shape.vocab_size != model.shape.vocab_size
                or teacher.tokenizer_sha256 != model.tokenizer_sha256
            ):
                raise ConfigError(
                    "MRL-VAL-003", "Choose a teacher with the same vocabulary and tokenizer files."
                )
            self._teacher_params = teacher.param_count or 0
        config = (
            AutoConfig.from_pretrained(
                paths["model"], local_files_only=True, trust_remote_code=False
            )
            if method == MM
            else None
        )
        validator = RecordValidator(SCHEMAS[method])
        rows = []
        for record in read_records(paths["train"], limits=Limits(max_records=limit)):
            if record.defect or validator.defects(record.value):
                raise DatasetError(
                    "MRL-DATA-001", f"Record {record.number} must match {SCHEMAS[method]}."
                )
            rows.append(_example(record.value, tokenizer, settings, config))
        if not rows:
            raise DatasetError("MRL-DATA-001", "Add at least one training example.")
        return tokenizer, rows

    def estimate(self, cfg: ResolvedConfig, hw: HardwareProfile) -> ResourceEstimate:
        if cfg.algorithm not in SCHEMAS:
            return super().estimate(cfg, hw)
        if _export_job(cfg):
            return ResourceEstimate()
        common, settings = parse(cfg)
        model = self._inspection
        if model is None:
            return ResourceEstimate(
                total_steps=common.max_steps, assumptions=("Model not inspected.",)
            )
        weights = ((model.param_count or 0) * 16 + self._teacher_params * 4) / 2**30
        tokens = (
            settings.max_length
            * (
                (model.shape.hidden_size or 0) * (model.shape.num_layers or 0) * 32
                + (model.shape.vocab_size or 0) * 12
            )
            / 2**30
        )
        return ResourceEstimate(
            (weights, weights + tokens),
            common.max_steps,
            assumptions=("One example per step, full precision, Adam and any frozen teacher.",),
        )

    def prepare(self, ctx: JobContext) -> PreparedJob:
        cfg = ctx.config
        if cfg.algorithm not in SCHEMAS or _export_job(cfg):
            if cfg.algorithm == "cpt" and not _export_job(cfg):
                _cpt(
                    cfg,
                    dataset_roles(ctx.staged_paths, ctx.scratch_dir),
                    DRY_RUN_RECORDS if ctx.dry_run else None,
                )
                prepared = super().prepare(ctx)
                if ctx.resume_from:
                    settings, _ = self._settings(cfg)
                    adapter = (
                        self._trainer.model if settings and settings.strategy != "full" else None
                    )
                    names = check_weights(
                        ctx.resume_from, base=ctx.staged_paths["model"], adapter=adapter
                    )
                    restore_weights(
                        self._trainer, ctx.resume_from, names, adapter=adapter is not None
                    )
                return prepared
            return super().prepare(ctx)
        common, settings = parse(cfg)
        limit = DRY_RUN_RECORDS if ctx.dry_run else None
        paths = dataset_roles(ctx.staged_paths, ctx.scratch_dir, limit)
        tokenizer, rows = self._data(cfg, paths, settings, limit)
        identity = _identity(cfg, common)
        self._resume = ctx.resume_from
        self._start_step = _resume_at(ctx.resume_from, identity) if ctx.resume_from else 0
        names = check_weights(ctx.resume_from, base=paths["model"]) if ctx.resume_from else {}
        self._total_steps = min(common.max_steps, ctx.smoke_steps or common.max_steps)
        effective = {
            "algorithm": cfg.algorithm,
            "schema": SCHEMAS[cfg.algorithm],
            "common": {
                **common.model_dump(),
                "max_steps": self._total_steps,
                "teacher_model_version_id": identity["teacher"],
            },
            "engine": settings.model_dump(),
        }
        if not ctx.dry_run:
            self._bridge = make_bridge(
                Flags(self.pause_requested, self.cancel_requested, self.checkpoint_requested),
                sources=_metric_sources(cfg.algorithm),
                kind="full_resume",
                method="full",
                sampler=None,
                samples_every=0,
            )
            self._trainer = self._build_advanced(ctx, settings, common.seed, tokenizer, rows)
            if ctx.resume_from:
                restore_weights(self._trainer, ctx.resume_from, names)
            save = self._bridge.on_save

            def saved(args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                step = state.global_step
                path = Path(args.output_dir) / f"checkpoint-{step}" / STATE
                path.write_text(json.dumps({**identity, "step": step}), encoding="utf-8")
                save(args, state, control, **kwargs)

            self._bridge.on_save = saved
        return PreparedJob(effective, self._total_steps)

    def _build_advanced(
        self,
        ctx: JobContext,
        settings: Train,
        seed: int,
        tokenizer: Any,
        rows: list[dict[str, Any]],
    ) -> Any:
        from datasets import Dataset
        from transformers import (
            AutoModelForCausalLM,
            LlavaForConditionalGeneration,
            Trainer,
            TrainingArguments,
            default_data_collator,
            set_seed,
        )
        from trl import DistillationConfig, DistillationTrainer, SFTConfig, SFTTrainer

        set_seed(seed)
        path = ctx.staged_paths["model"]
        device = detect_device()
        opts: dict[str, Any] = {
            "output_dir": str(ctx.work_dir / "trainer"),
            "max_steps": self._total_steps,
            "save_steps": settings.save_steps,
            "learning_rate": settings.learning_rate,
            "seed": seed,
            "data_seed": seed,
            "per_device_train_batch_size": 1,
            "logging_steps": 1,
            "logging_nan_inf_filter": False,
            "report_to": [],
            "disable_tqdm": True,
            "use_cpu": device.kind == "cpu" or os.getenv("ACCELERATE_USE_CPU") == "true",
            "bf16": False,
            "fp16": False,
            "gradient_checkpointing": False,
            "dataloader_pin_memory": device.kind == "cuda",
            "optim": "adamw_torch",
        }
        trainer: Any = SFTTrainer
        args: Any
        kwargs: dict[str, Any] = {"processing_class": tokenizer, "callbacks": [self._bridge]}
        local: dict[str, Any] = {
            "trust_remote_code": False,
            "local_files_only": True,
            "use_safetensors": True,
            "dtype": "float32",
        }

        def pretrained(cls: Any, source: Path) -> Any:
            loaded, info = cls.from_pretrained(source, output_loading_info=True, **local)
            if any(
                info.get(key)
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise ConfigError(
                    "MRL-VAL-003", "Choose complete weights matching the model configuration."
                )
            return loaded

        if ctx.config.algorithm == MM:
            trainer = Trainer
            model = pretrained(LlavaForConditionalGeneration, path)
            args = TrainingArguments(**opts)
            kwargs.update(train_dataset=rows, data_collator=default_data_collator)
        else:
            if ctx.config.algorithm == "pretrain_clm":
                if self._inspection is None:
                    raise ConfigError("MRL-VAL-002", "Stage the model configuration.")
                model = fresh_model(path)
            else:
                model = pretrained(AutoModelForCausalLM, path)
            kwargs["train_dataset"] = Dataset.from_list(rows)
            if isinstance(settings, Logit):

                class RenderedPrompts(DistillationTrainer):
                    # Chat templates already supplied any special tokens during validation.
                    def _tokenize_prompts(
                        self, prompts: list[str]
                    ) -> tuple[list[list[int]], None, dict[str, Any]]:
                        return [_prompt_ids(self.processing_class, p) for p in prompts], None, {}

                trainer = RenderedPrompts
                args = DistillationConfig(
                    **opts,
                    beta=settings.beta,
                    temperature=settings.temperature,
                    max_completion_length=settings.max_completion_length,
                )
                kwargs["teacher_model"] = pretrained(
                    AutoModelForCausalLM, ctx.staged_paths["teacher"]
                )
            else:
                args = SFTConfig(
                    **opts,
                    max_length=settings.max_length,
                    dataset_kwargs={"skip_prepare_dataset": True},
                )
        return trainer(model=model, args=args, **kwargs)
