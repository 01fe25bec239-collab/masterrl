"""The `mlx` engine: supervised fine-tuning on Apple Silicon with MLX (LoRA, QLoRA, full).

Staged inputs (JobContext.staged_paths): `model` (Hugging Face folder, safetensors), `train`
and optionally `eval` (any format the P15 readers read; a run's dataset version arrives as the
folder `dataset_0`), `resume_from` (a committed checkpoint), `checkpoint` (export jobs).
Checkpoints are `mlx-sft-v1` folders (see checkpoint.py): a PEFT adapter or Hugging Face
weights plus the MLX training state.

probe/validate/estimate/prepare need no GPU work. MLX arrays are made only in run() and
export(), each on the one thread the harness calls it from.
"""

# pyright: reportMissingImports=false
# (the root type check runs without this adapter's environment)

import importlib.metadata
import platform
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import replace
from functools import cache
from itertools import islice
from pathlib import Path
from typing import Any

from mrl_adapter_mlx import checkpoint as ck
from mrl_adapter_mlx import manifest
from mrl_adapter_mlx.config import ENGINE_MODELS, Settings, parse
from mrl_adapter_mlx.data import (
    MESSAGES,
    BatchPlan,
    conversational,
    dataset_roles,
    dataset_schema,
    rows,
    tokenize,
    unsupported,
)
from mrl_adapter_mlx.failures import (
    ARCHITECTURE_UNSUPPORTED,
    CANNOT_RESUME,
    DATASET_INVALID,
    DOES_NOT_FIT,
    ENV_BROKEN,
    FULL_TOO_BIG,
    MLX_UNAVAILABLE,
    NO_CHAT_TEMPLATE,
    ConfigError,
    DatasetError,
    MlxUnavailableError,
    classify,
)
from mrl_adapter_mlx.memory import (
    fit,
    gpu_working_set_gib,
    linear_target_names,
    memory_gib,
    on_apple_silicon,
    precision,
)
from mrl_runtime.adapter import (
    BaseEngine,
    EngineEvent,
    EnvInfo,
    ExportContext,
    ExportResult,
    FailureInfo,
    HardwareProfile,
    Issue,
    JobContext,
    PreparedJob,
    ProbeReport,
    ResolvedConfig,
    ResourceEstimate,
    ValidationReport,
    ValidationRequest,
)
from mrl_runtime.data.adapter import input_name as dataset_input
from mrl_runtime.data.readers import Limits, read_records
from mrl_runtime.data.validate import CheckOptions, validate_dataset
from mrl_runtime.errors import FIELD_INVALID, FIELD_MISSING, METHOD_UNSUPPORTED
from mrl_runtime.model import ModelInspection, inspect_model
from mrl_runtime.model import MrlError as ModelError

EXPORT_JOBS = ("EXPORT", "CONVERT")
UPSTREAM = ("mlx", "mlx-lm", "mlx-metal", "transformers")
L1_SAMPLE_RECORDS = 1000  # validate() checks this many records; prepare() checks every one
DRY_RUN_RECORDS = 64  # a dry run tokenizes this many
SAMPLE_PROMPTS = 2
FULL_MAX_PARAMS = 3_000_000_000  # same limit as the manifest's mlx-full-small-models rule
MIN_MACOS = (14, 0)  # the oldest macOS the pinned MLX wheels support
MODEL_TYPES = frozenset({"llama", "qwen2"})  # verified HF weight layouts


@cache
def _manifest_switch(algorithm: str) -> Mapping[str, Any]:
    for algo in manifest().raw["spec"]["algorithms"]:
        if algo["id"] == algorithm:
            return dict(algo.get("switch", {}))
    return {}


def _macos() -> tuple[int, int]:
    parts = [int(p) if p.isdigit() else 0 for p in platform.mac_ver()[0].split(".")]
    major, minor, *_ = [*parts, 0, 0]
    return major, minor


def mlx_problem() -> str | None:
    """Why MLX can't train here, in plain words (None: it can)."""
    if not on_apple_silicon():
        here = f"{platform.system()} on {platform.machine()}"
        return f"MLX runs only on Apple Silicon Macs; this machine is {here}."
    if _macos() < MIN_MACOS:
        return f"MLX needs macOS {MIN_MACOS[0]} or later; this Mac has {platform.mac_ver()[0]}."
    try:
        import mlx.core as mx  # noqa: PLC0415 (MLX installs only on macOS)
    except ImportError as exc:
        return f"MLX is not installed in this environment ({exc})."
    if not mx.metal.is_available():
        return "MLX can't reach this Mac's GPU (Metal is not available)."
    return None


def _model_issues(inspection: ModelInspection) -> list[Issue]:  # noqa: PLR0911
    path = "/inputs/model"
    if inspection.refusal:
        return [Issue(inspection.refusal, "The app did not load this model's files.", path=path)]
    if inspection.requires_remote_code:
        return [
            Issue(
                inspection.remote_code_code or "MRL-MODEL-002",
                "This model needs custom code; this engine never runs model code.",
                path=path,
            )
        ]
    if inspection.inference_only_code:
        return [
            Issue(
                inspection.inference_only_code,
                "This model can answer prompts, but it can't be trained.",
                path=path,
            )
        ]
    if inspection.kind != "full_weights":
        return [
            Issue(
                FIELD_INVALID,
                "Training needs a full base model; this folder holds only an adapter.",
                path=path,
                hint="Merge the adapter into its base model first, or pick the base model.",
            )
        ]
    if inspection.vision is not None or inspection.moe is not None:
        return [
            Issue(
                METHOD_UNSUPPORTED,
                "The MLX engine trains plain text models; this one is a vision or "
                "mixture-of-experts model.",
                path=path,
            )
        ]
    if inspection.model_type not in MODEL_TYPES:
        return [
            Issue(
                ARCHITECTURE_UNSUPPORTED,
                f"MLX hasn't verified this model layout ({inspection.model_type}).",
                path=path,
                hint="Pick a text model from the Llama or Qwen2 family.",
            )
        ]
    return []


def _dataset_issues(  # noqa: PLR0911 (one return per finding)
    role: str, path: Path, inspection: ModelInspection | None
) -> list[Issue]:
    where = f"/inputs/{role}"
    try:
        schema = dataset_schema(path)
    except ModelError as exc:
        return [Issue(exc.code, exc.message, path=where)]
    if schema is None:
        return [
            Issue(
                DATASET_INVALID,
                f"The {role} dataset holds neither conversations nor prompt/completion pairs.",
                path=where,
            )
        ]
    try:
        report = validate_dataset(
            path, schema, CheckOptions(limits=Limits(max_records=L1_SAMPLE_RECORDS))
        )
    except ModelError as exc:
        return [Issue(exc.code, exc.message, path=where, hint=exc.detail)]
    if not report.passed:
        first = report.examples[0] if report.examples else None
        detail = f" First problem: record {first.record}, {first.message}" if first else ""
        return [
            Issue(
                report.error_code or DATASET_INVALID,
                f"The {role} dataset did not pass its checks ({report.invalid} of "
                f"{report.records} records).{detail}",
                path=where,
            )
        ]
    needs_template = schema == MESSAGES
    for record in read_records(path, limits=Limits(max_records=L1_SAMPLE_RECORDS)):
        if not isinstance(record.value, dict):
            continue
        if error := unsupported(record.value, f"Record {record.number} of {path.name}"):
            return [Issue(error.code, error.message, path=where, hint=error.hint)]
        needs_template = needs_template or conversational(record.value)
    if needs_template and inspection is not None and inspection.chat_template_sha256 is None:
        return [
            Issue(
                NO_CHAT_TEMPLATE,
                "This model has no chat template, so it can't read conversations.",
                path=where,
                hint="Pick a chat model, or use prompt/completion text.",
            )
        ]
    return []


def _hf_names(inspection: ModelInspection) -> frozenset[str]:
    return frozenset(t.name for t in inspection.tensors)


def _fixed(settings: Settings, train_dtype: str, plan: BatchPlan | None) -> dict[str, Any]:
    """The settings a resumed run must share with its checkpoint (JSON shapes, compared as
    read back from trainer_state.json)."""
    lora = settings.common.update.lora
    fixed: dict[str, Any] = {
        "strategy": settings.strategy,
        "precision": train_dtype,
        "optimizer": settings.engine.optim,
        "lora": None
        if not settings.adapter
        else {
            "r": lora.r,
            "alpha": lora.alpha,
            "dropout": lora.dropout,
            "target_modules": lora.target_modules
            if isinstance(lora.target_modules, str)
            else list(lora.target_modules),
        },
        "quantization": None
        if settings.strategy != "qlora"
        else {
            "bits": settings.engine.quantization_bits,
            "group_size": settings.engine.quantization_group_size,
        },
    }
    if plan is not None:
        fixed["plan"] = {
            "examples": plan.examples,
            "batch_size": plan.batch_size,
            "accumulation": plan.accumulation,
            "seed": plan.seed,
        }
        if plan.epoch_bounded:
            fixed["plan"]["epoch_bounded"] = True
    return fixed


def _sample_prompts(path: Path, schema: str, tokenizer: Any) -> list[str]:
    prompts: list[str] = []
    for row in islice(rows(path, schema, SAMPLE_PROMPTS), SAMPLE_PROMPTS):
        if schema == MESSAGES:
            turns = row["messages"]
            last = max((i for i, m in enumerate(turns) if m["role"] == "assistant"), default=0)
            text = tokenizer.apply_chat_template(
                turns[:last], tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = row["prompt"]
            text = (
                tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                if isinstance(prompt, list)
                else prompt
            )
        prompts.append(str(text))
    return prompts


class MlxEngine(BaseEngine):
    """TrainingEngine for `sft` on MLX (see the module docstring for inputs and outputs)."""

    def __init__(self) -> None:
        super().__init__()
        self._job: Any = None
        self._inspection: ModelInspection | None = None
        self._total_steps = 0
        self._export_model: Path | None = None

    # ---- side-effect free ----

    def probe(self, env: EnvInfo) -> ProbeReport:
        versions: dict[str, str] = {"mrl-runtime": env.mrl_runtime_version}
        if (problem := mlx_problem()) is not None:
            code = ENV_BROKEN if problem.startswith("MLX is not installed") else MLX_UNAVAILABLE
            return ProbeReport(False, versions, issues=(Issue(code, problem),))
        for name in UPSTREAM:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError as exc:
                message = f"The MLX environment is missing {name} ({exc})."
                return ProbeReport(False, versions, issues=(Issue(ENV_BROKEN, message),))
        import mlx.core as mx  # noqa: PLC0415 (MLX installs only on macOS)

        info = mx.device_info()
        # Device facts ride along with the versions: the probe record keeps them per machine.
        versions["macos"] = platform.mac_ver()[0]
        versions["chip"] = str(info.get("device_name", "Apple Silicon"))
        versions["unified-memory-gib"] = f"{float(info.get('memory_size', 0)) / 2**30:.0f}"
        features = {
            "apple_silicon": True,
            "metal": True,
            "bf16": True,
            "lora": True,
            "qlora": True,
            "full": True,
        }
        return ProbeReport(True, versions, features)

    def validate(self, req: ValidationRequest) -> ValidationReport:
        if "train" not in req.staged_paths and dataset_input(0) in req.staged_paths:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    staged = dataset_roles(req.staged_paths, Path(tmp), L1_SAMPLE_RECORDS)
                except ModelError as exc:
                    where = f"/inputs/{dataset_input(0)}"
                    return ValidationReport((Issue(exc.code, exc.message, path=where),))
                return self.validate(replace(req, staged_paths=staged))
        cfg = req.config
        if cfg.algorithm not in ENGINE_MODELS:
            message = f"The MLX engine has no {cfg.algorithm!r}."
            return ValidationReport((Issue(METHOD_UNSUPPORTED, message, path="/algorithm"),))
        if str(cfg.raw.get("job_kind", "TRAIN")).upper() in EXPORT_JOBS:
            return ValidationReport(tuple(self._export_issues(cfg, req.staged_paths)))
        settings, issues = self._settings(cfg)
        staged = req.staged_paths
        for role in ("model", "train"):
            if role not in staged:
                issues.append(
                    Issue(FIELD_MISSING, f"The job staged no {role}.", path=f"/inputs/{role}")
                )
        inspection, found = self._inspect(staged.get("model"))
        issues += found
        for role in ("train", "eval"):
            if role in staged:
                issues += _dataset_issues(role, staged[role], inspection)
        if settings is not None:
            issues += self._settings_issues(settings, staged, inspection, req.hardware)
        return ValidationReport(tuple(issues))

    def estimate(self, cfg: ResolvedConfig, hw: HardwareProfile) -> ResourceEstimate:
        settings, _ = self._settings(cfg)
        if settings is None or self._inspection is None:
            return ResourceEstimate(
                total_steps=self._total_steps, assumptions=("model not inspected",)
            )
        result = self._fit(settings, self._inspection, hw)
        low, _, high = result.peak
        return ResourceEstimate((low, high), self._total_steps, assumptions=result.notes())

    # ---- in the job sandbox ----

    def prepare(self, ctx: JobContext) -> PreparedJob:
        cfg = ctx.config
        if str(cfg.raw.get("job_kind", "TRAIN")).upper() in EXPORT_JOBS:
            self._export_model = ctx.staged_paths.get("model")
            return PreparedJob(effective_config={"export": dict(cfg.raw.get("export", {}))})
        settings, issues = self._settings(cfg)
        if settings is None:
            raise ConfigError(issues[0].code, issues[0].message, issues[0].hint)
        try:
            staged = dataset_roles(ctx.staged_paths, ctx.scratch_dir)
        except ModelError as exc:
            raise DatasetError(exc.code, exc.message) from exc
        model_dir = staged["model"]
        self._inspection = inspection = inspect_model(model_dir)
        train_dtype = precision(settings, inspection.dtype)
        from transformers import AutoTokenizer  # noqa: PLC0415 (installs with MLX, macOS only)

        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
        e = settings.engine
        limit = DRY_RUN_RECORDS if ctx.dry_run else None
        schema = dataset_schema(staged["train"])
        if schema is None:
            raise DatasetError(DATASET_INVALID, "The train dataset has no usable records.")
        mask_prompt = e.assistant_only_loss if schema == MESSAGES else e.completion_only_loss
        train, dropped = tokenize(
            staged["train"],
            schema,
            tokenizer,
            mask_prompt=mask_prompt,
            max_length=e.max_length,
            limit=limit,
        )
        evaluation: list[Any] = []
        if "eval" in staged:
            eval_schema = dataset_schema(staged["eval"]) or schema
            eval_mask = e.assistant_only_loss if eval_schema == MESSAGES else e.completion_only_loss
            evaluation, _ = tokenize(
                staged["eval"],
                eval_schema,
                tokenizer,
                mask_prompt=eval_mask,
                max_length=e.max_length,
                limit=limit,
            )
        plan = BatchPlan(
            len(train),
            e.per_device_train_batch_size,
            e.gradient_accumulation_steps,
            settings.common.seed,
        )
        if ctx.resume_from is not None:
            try:
                state = ck.read_state(ctx.resume_from)
            except ValueError as exc:
                raise ConfigError(CANNOT_RESUME, str(exc)) from exc
            saved_plan = state.get("plan")
            if isinstance(saved_plan, dict) and "epoch_bounded" not in saved_plan:
                plan = replace(plan, epoch_bounded=False)
        self._total_steps = plan.total_steps(e.num_train_epochs, settings.max_steps)
        fixed = _fixed(settings, train_dtype, plan)
        if ctx.resume_from is not None:
            problems = ck.resume_issues(ctx.resume_from, fixed)
            if problems:
                raise ConfigError(problems[0].code, problems[0].message, problems[0].hint)
        from mrl_adapter_mlx.trainer import Job  # noqa: PLC0415 (imports MLX)

        self._job = Job(
            settings=settings,
            model_dir=model_dir,
            precision=train_dtype,
            hf_names=_hf_names(inspection),
            plan=plan,
            total_steps=self._total_steps,
            train=train,
            evaluation=evaluation,
            prompts=_sample_prompts(staged["train"], schema, tokenizer) if e.samples_every else [],
            work_dir=ctx.work_dir,
            resume_from=ctx.resume_from,
            fixed=fixed,
        )
        effective = {
            **settings.effective(),
            "schema": schema,
            "precision": train_dtype,
            "examples": len(train),
            "examples_dropped": dropped,
            "eval_examples": len(evaluation),
            "total_steps": self._total_steps,
        }
        return PreparedJob(effective_config=effective, total_steps=self._total_steps)

    def run(self, ctx: JobContext) -> Iterator[EngineEvent]:
        if self._job is None:
            raise ConfigError(FIELD_INVALID, "run() was called before prepare().")
        if (problem := mlx_problem()) is not None:
            raise MlxUnavailableError(MLX_UNAVAILABLE, problem)
        from mrl_adapter_mlx.trainer import Flags, Trainer  # noqa: PLC0415 (imports MLX)

        flags = Flags(self.pause_requested, self.cancel_requested, self.checkpoint_requested)
        trainer = Trainer(self._job, flags)
        yield from trainer.events()

    def export(self, ctx: ExportContext) -> ExportResult:
        if (problem := mlx_problem()) is not None:
            raise MlxUnavailableError(MLX_UNAVAILABLE, problem)
        from mrl_adapter_mlx.export import run_export  # noqa: PLC0415 (imports MLX)

        return run_export(ctx, self._export_model)

    def cleanup(self, ctx: JobContext) -> None:
        self._job = None

    def classify_failure(
        self, exc: BaseException | None, exit_code: int | None, log_tail: str
    ) -> FailureInfo | None:
        return classify(exc, exit_code, log_tail)

    # ---- helpers ----

    def _settings(self, cfg: ResolvedConfig) -> tuple[Settings | None, list[Issue]]:
        return parse(
            cfg.algorithm, cfg.common, cfg.engine, cfg.switch, _manifest_switch(cfg.algorithm)
        )

    @staticmethod
    def _inspect(model_dir: Path | None) -> tuple[ModelInspection | None, list[Issue]]:
        if model_dir is None:
            return None, []
        try:
            inspection = inspect_model(model_dir)
        except ModelError as exc:
            return None, [Issue(exc.code, exc.message, path="/inputs/model", hint=exc.detail)]
        return inspection, _model_issues(inspection)

    @staticmethod
    def _fit(settings: Settings, inspection: ModelInspection, hw: HardwareProfile) -> Any:
        train_dtype = precision(settings, inspection.dtype)
        target = hw.target
        if target is not None:
            return fit(inspection, settings, target.memory_gib or None, train_dtype)
        return fit(inspection, settings, memory_gib(), train_dtype, gpu_working_set_gib())

    def _settings_issues(
        self,
        settings: Settings,
        staged: Mapping[str, Path],
        inspection: ModelInspection | None,
        hw: HardwareProfile,
    ) -> list[Issue]:
        issues: list[Issue] = []
        if hw.target is None and (problem := mlx_problem()) is not None:
            issues.append(Issue(MLX_UNAVAILABLE, problem, path="/resources"))
        if settings.common.precision == "fp16":
            issues.append(
                Issue(
                    FIELD_INVALID,
                    "MLX doesn't train in fp16.",
                    path="/common/precision",
                    hint="Set precision to auto, bf16 or fp32.",
                )
            )
        if "resume_from" in staged:
            train_dtype = precision(settings, inspection.dtype if inspection else None)
            issues += ck.resume_issues(staged["resume_from"], _fixed(settings, train_dtype, None))
        if inspection is None:
            return issues
        if settings.adapter:
            targets = settings.common.update.lora.target_modules
            available = linear_target_names(inspection)
            missing = [] if targets == "all-linear" else sorted(set(targets) - available)
            if missing or not available:
                message = (
                    f"No matching LoRA layers: {', '.join(missing)}."
                    if missing
                    else "This model has no linear layers that can use LoRA."
                )
                issues.append(
                    Issue(
                        FIELD_INVALID,
                        message,
                        path="/common/update/lora/target_modules",
                        hint="Use a supported model and select all-linear or valid layer names.",
                    )
                )
        params = inspection.param_count or 0
        if settings.strategy == "full" and params > FULL_MAX_PARAMS:
            issues.append(
                Issue(
                    FULL_TOO_BIG,
                    "Full fine-tuning with MLX is offered for models up to 3 billion "
                    f"parameters; this one has {params / 1e9:.1f} billion.",
                    path="/common/update/strategy",
                    hint="Pick LoRA or QLoRA for this model, or a smaller model.",
                )
            )
        context = inspection.context_length
        if context and settings.engine.max_length > context:
            issues.append(
                Issue(
                    FIELD_INVALID,
                    f"max_length {settings.engine.max_length} is longer than this model's "
                    f"context ({context} tokens).",
                    severity="warning",
                    path="/engine/max_length",
                    hint=f"Set max_length to {context} or less.",
                )
            )
        result = self._fit(settings, inspection, hw)
        verdict = result.estimate.verdict
        if verdict in ("does_not_fit", "tight"):
            _, expected, _ = result.peak
            device = result.estimate.devices[0] if result.estimate.devices else None
            usable = device.usable_gib if device is not None else None
            room = f"; the Mac can give training about {usable:.0f} GiB" if usable else ""
            issues.append(
                Issue(
                    DOES_NOT_FIT,
                    f"This run needs about {expected:.0f} GiB of memory{room}.",
                    severity="error" if verdict == "does_not_fit" else "warning",
                    path="/resources",
                    hint="Use QLoRA, a smaller batch or max_length, gradient checkpointing, "
                    "or a smaller model.",
                )
            )
        return issues

    def _export_issues(self, cfg: ResolvedConfig, staged: Mapping[str, Path]) -> list[Issue]:
        checkpoint = staged.get("checkpoint")
        if checkpoint is None:
            message = "The export job staged no checkpoint."
            return [Issue(FIELD_MISSING, message, path="/inputs/checkpoint")]
        _, issues = self._inspect(staged.get("model"))
        adapter = (checkpoint / ck.ADAPTER_CONFIG).is_file()
        if adapter and not (checkpoint / ck.ADAPTER_WEIGHTS).is_file():
            issues.append(
                Issue(
                    "MRL-MODEL-001",
                    "The checkpoint's adapter isn't a safetensors file, so the app won't load it.",
                    path="/inputs/checkpoint",
                )
            )
        fmt = str(dict(cfg.raw.get("export") or {}).get("format", ""))
        if adapter and fmt != "hf-peft-adapter" and "model" not in staged:
            issues.append(
                Issue(
                    FIELD_MISSING,
                    "Merging an adapter needs its base model, and the job staged none.",
                    path="/inputs/model",
                    hint="Start the export from the app, so it stages the base model too.",
                )
            )
        return issues


__all__ = ["MlxEngine", "mlx_problem"]
