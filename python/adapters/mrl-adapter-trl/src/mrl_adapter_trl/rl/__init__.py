"""TRL online methods with a verified rollout boundary and checkpointed policy state."""

# pyright: reportMissingImports=false

import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, cast

from mrl_adapter_trl import manifest
from mrl_adapter_trl.common import (
    CHECKPOINT_MANIFEST,
    Flags,
    detect_device,
    drain,
    make_bridge,
    missing_resume_files,
)
from mrl_adapter_trl.config import CommonBlock
from mrl_adapter_trl.failures import ConfigError, DatasetError, classify
from mrl_adapter_trl.rl.config import METHODS, Settings, parse, rollout, rollout_mode
from mrl_adapter_trl.rl.peer import (
    SharedModel,
    StaleRolloutError,
    VllmPeer,
    fingerprint,
    score_model,
    server_url,
    start_server_trainer,
)
from mrl_adapter_trl.rl.rewards import (
    REWARD_POLICY_ERROR,
    Rewards,
    TrainingRewardClient,
    reward_inputs,
)
from mrl_adapter_trl.sft import (
    TrlSftEngine,
    _device_for,
    _metric_sources,
    _weight_dtype,
    dataset_roles,
)
from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common_pb
from mrl_runtime.adapter import (
    CheckpointReady,
    EngineEvent,
    EngineManifest,
    FailureInfo,
    HardwareProfile,
    Issue,
    JobContext,
    Metrics,
    PreparedJob,
    ResolvedConfig,
    ResourceEstimate,
    TargetDevice,
    ValidationReport,
    ValidationRequest,
)
from mrl_runtime.data.readers import Limits, read_records
from mrl_runtime.data.validate import RecordValidator
from mrl_runtime.estimate import DeviceSpec, Headroom, Topology, TrainConfig
from mrl_runtime.estimate import estimate as estimate_memory
from mrl_runtime.estimate.memory import DEFAULT_TARGETS, Estimate, RolloutConfig
from mrl_runtime.model import ModelInspection, MrlError, inspect_model
from mrl_runtime.rewards_client import (
    SANDBOX_VIOLATION,
    RewardClient,
    RewardClientError,
    RewardHashMismatchError,
    RewardInfraError,
)
from mrl_runtime.rl import (
    SYNC_ERROR,
    PolicySync,
    RewardInputs,
    RolloutPeer,
    SyncError,
    SyncTimeoutError,
)

STATE_FILE = "rl_state.json"
SCHEMA = "rl.prompt.v1"
RESUME_CHANGED = "MRL-CAP-380"


def installed_manifest() -> EngineManifest:
    """Use the dispatcher when the worker selects the installed TRL adapter."""
    original = manifest()
    return replace(original, entrypoint="mrl_adapter_trl.rl:TrlEngine")


def _rows(path: Path, limit: int | None = None, *, needs: RewardInputs) -> Iterator[dict[str, Any]]:
    validator = RecordValidator(SCHEMA)
    for record in read_records(path, limits=Limits(max_records=limit)):
        defects = validator.defects(record.value)
        if record.defect or defects:
            detail = record.defect or defects[0].message
            raise DatasetError("MRL-DATA-001", f"Record {record.number} cannot be used: {detail}.")
        row = record.value
        prompt = row["prompt"]
        if isinstance(prompt, list) and any(not isinstance(m.get("content"), str) for m in prompt):
            raise DatasetError("MRL-DATA-001", "TRL online training only accepts text messages.")
        reference = row.get("reference")
        if "reference" in needs.required and not reference:
            raise DatasetError(
                REWARD_POLICY_ERROR,
                f"The reward needs a reference answer for record {record.number}.",
            )
        verifier = row.get("verifier")
        tests = verifier.get("tests") if isinstance(verifier, dict) else None
        if not isinstance(tests, str) or not tests.strip():
            tests = None
            if "verifier.tests" in needs.required:
                raise DatasetError(
                    REWARD_POLICY_ERROR,
                    f"The reward needs verifier.tests for record {record.number}.",
                )
        elif needs.max_tests_chars is not None and len(tests) > needs.max_tests_chars:
            raise DatasetError(
                REWARD_POLICY_ERROR,
                f"Record {record.number} exceeds the verifier.tests limit of "
                f"{needs.max_tests_chars} characters.",
            )
        if needs.languages:
            language = reference.lower() if isinstance(reference, str) else None
            if language not in needs.languages:
                if "lang" in needs.required:
                    raise DatasetError(
                        REWARD_POLICY_ERROR,
                        f"The reward needs a supported language code for record {record.number}.",
                    )
                language = None
            if reference is not None:
                reference = {"answer": reference}
                if language is not None:
                    reference["lang"] = language
        yield {"prompt": prompt, "reference": reference, "verifier_tests": tests}


def _resume_state(path: Path, cfg: ResolvedConfig, common: CommonBlock) -> dict[str, Any]:
    checkpoint_error = "MRL-CAP-251"
    try:
        if missing_resume_files(path, common.update.strategy != "full"):
            raise ValueError
        state = json.loads((path / STATE_FILE).read_text(encoding="utf-8"))
        manifest_doc = json.loads((path / CHECKPOINT_MANIFEST).read_text(encoding="utf-8"))
        hf_state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        if (
            state["format"] != 1
            or manifest_doc["format"] != "hf-trainer-v1"
            or type(state["policy_version"]) is not int
            or state["policy_version"] < 0
            or type(state["step"]) is not int
            or state["step"] < 1
            or state["step"] != hf_state["global_step"]
            or state["step"] != manifest_doc["step"]
            or state["policy_version"] != manifest_doc["policy_version"]
            or not isinstance(state["reward"], dict)
            or type(state["batch"]) is not int
            or not 0 <= state["batch"] <= 1_000_000
        ):
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ConfigError(
            checkpoint_error, "The committed checkpoint is missing usable RL state."
        ) from error
    if state.get("method") != cfg.algorithm or state.get("switch") != METHODS[cfg.algorithm]:
        raise ConfigError(RESUME_CHANGED, "This checkpoint uses a different RL method or loss.")
    if state.get("seed", common.seed) != common.seed:
        raise ConfigError("MRL-VAL-003", "This checkpoint uses a different training seed.")
    return state


def _estimate(
    model: ModelInspection,
    settings: CommonBlock,
    engine: Settings,
    hw: HardwareProfile,
    colocate: bool,
) -> tuple[Estimate, str]:
    device = _device_for(hw)
    precision = settings.precision
    if precision == "auto":
        precision = ("bf16" if device.bf16 else "fp16") if device.kind == "cuda" else "fp32"
    strategy = settings.update.strategy
    dtype = _weight_dtype(precision, strategy)
    prompt_tokens = max(1, (model.context_length or 2048) - engine.max_completion_length)
    targets = settings.update.lora.target_modules
    config = TrainConfig(
        method=strategy,
        seq_len=prompt_tokens + engine.max_completion_length,
        loss_tokens=engine.max_completion_length,
        micro_batch=engine.per_device_train_batch_size,
        weight_dtype=dtype,
        activation_dtype=dtype,
        grad_checkpointing=engine.gradient_checkpointing,
        lora_rank=settings.update.lora.r,
        lora_targets=DEFAULT_TARGETS if isinstance(targets, str) else targets,
        reference=("separate" if strategy == "full" else "adapter_disabled")
        if engine.beta
        else "none",
        rollout=RolloutConfig(
            engine.per_device_train_batch_size,
            prompt_tokens,
            engine.max_completion_length,
            weight_dtype=dtype,
            kv_dtype=dtype,
        )
        if colocate
        else None,
    )
    kinds: dict[str, Literal["gpu", "unified", "cpu"]] = {
        "cuda": "gpu",
        "mps": "unified",
        "cpu": "cpu",
    }
    kind = kinds[device.kind]
    return estimate_memory(
        model, config, Topology(DeviceSpec(kind, device.memory_gib, device.kind, Headroom()))
    ), precision


def _check_model_pins(config: ResolvedConfig, staged: Mapping[str, Path]) -> None:
    if "model_adapter" in staged:
        raise ConfigError("MRL-VAL-003", "TRL online training needs a full-weight base model.")
    inputs = config.raw.get("inputs")
    if "reference_model" in staged or (
        isinstance(inputs, Mapping) and "reference_model_version_id" in inputs
    ):
        raise ConfigError(
            "MRL-VAL-003", "TRL online training uses the base model as its reference."
        )


class TrlEngine(TrlSftEngine):
    """Dispatch the installed TRL engine to SFT, CPT or one of the online methods."""

    def __init__(self) -> None:
        super().__init__()
        self._rl_client: RewardClient | None = None
        self._rl_state: dict[str, Any] | None = None

    def validate(self, req: ValidationRequest) -> ValidationReport:
        if req.config.algorithm not in METHODS:
            return super().validate(req)
        try:
            common, engine = parse(req.config)
            _check_model_pins(req.config, req.staged_paths)
            device = req.hardware.target or detect_device()
            rollout_mode(req.config, device.kind)
            needs = reward_inputs(req.config.raw.get("reward"))
            if common.update.strategy == "qlora" and device.kind != "cuda":
                raise ConfigError("MRL-CAP-250", "QLoRA needs an NVIDIA GPU.")
            if "model" not in req.staged_paths:
                raise ConfigError("MRL-VAL-002", "Stage the base model before training.")
            self._inspection = inspect_model(req.staged_paths["model"])
            if engine.max_completion_length >= (self._inspection.context_length or 2**31):
                raise ConfigError(
                    "MRL-VAL-003", "Leave room for the prompt in the model's context."
                )
            with tempfile.TemporaryDirectory() as tmp:
                paths = dataset_roles(req.staged_paths, Path(tmp), limit=1000)
                if "train" not in paths:
                    raise ConfigError("MRL-VAL-002", "Stage a prompt dataset before training.")
                for row in _rows(paths["train"], 1000, needs=needs):
                    if (
                        isinstance(row["prompt"], list)
                        and self._inspection.chat_template_sha256 is None
                    ):
                        raise ConfigError("MRL-CAP-016", "This model has no chat template.")
            if "resume_from" in req.staged_paths:
                _resume_state(req.staged_paths["resume_from"], req.config, common)
        except (ConfigError, DatasetError, MrlError) as error:
            return ValidationReport((Issue(error.code, error.message),))
        return ValidationReport()

    def estimate(self, cfg: ResolvedConfig, hw: HardwareProfile) -> ResourceEstimate:
        if cfg.algorithm not in METHODS:
            return super().estimate(cfg, hw)
        common, engine = parse(cfg)
        if self._inspection is None:
            return ResourceEstimate(total_steps=engine.max_steps)
        result, _ = _estimate(
            self._inspection, common, engine, hw, rollout(cfg).get("mode") == "colocate"
        )
        peak = result.devices[0].peak
        share = result.recommended_gpu_memory_utilization
        notes = (
            (*result.assumptions, f"Recommended rollout memory share: {share:.3f}")
            if share
            else result.assumptions
        )
        return ResourceEstimate((peak.low, peak.high), engine.max_steps, assumptions=notes)

    def prepare(self, ctx: JobContext) -> PreparedJob:  # noqa: PLR0912, PLR0915 (trainer setup)
        cfg = ctx.config
        if cfg.algorithm not in METHODS:
            return super().prepare(ctx)

        from datasets import Dataset  # noqa: PLC0415 (load the ML runtime only when preparing training)
        from peft import LoraConfig  # noqa: PLC0415 (load the ML runtime only when preparing training)
        from transformers import AutoTokenizer, BitsAndBytesConfig, PrinterCallback  # noqa: PLC0415 (load the ML runtime only when preparing training)
        from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer  # noqa: PLC0415 (load the ML runtime only when preparing training)

        common, engine = parse(cfg)
        _check_model_pins(cfg, ctx.staged_paths)
        device = detect_device()
        target = TargetDevice.from_spec(cfg.raw.get("target_device")) if ctx.dry_run else None
        estimated_device = target or device
        mode = rollout_mode(cfg, estimated_device.kind)
        use_vllm = mode != "hf"
        if use_vllm and not ctx.dry_run and find_spec("vllm") is None:
            raise ConfigError("MRL-CAP-381", "The selected trainer runtime does not include vLLM.")
        self._resume = ctx.resume_from
        self._rl_state = state = (
            _resume_state(ctx.resume_from, cfg, common) if ctx.resume_from else None
        )
        self._start_step = 0 if state is None else state["step"]
        self._total_steps = (
            min(engine.max_steps, ctx.smoke_steps) if ctx.smoke_steps else engine.max_steps
        )
        model = ctx.staged_paths["model"]
        self._inspection = inspect_model(model)
        estimate, precision = _estimate(
            self._inspection, common, engine, HardwareProfile(target=target), mode == "colocate"
        )
        share = estimate.recommended_gpu_memory_utilization
        if mode == "colocate" and (share is None or estimate.verdict == "does_not_fit"):
            raise ConfigError("MRL-CAP-381", "The rollout memory share does not fit this GPU.")
        epsilon_high = engine.epsilon_high
        if cfg.algorithm == "dapo" and epsilon_high is None:
            epsilon_high = 0.28
        effective = {
            "algorithm": cfg.algorithm,
            "common": common.model_dump(),
            "engine": {**engine.model_dump(), "epsilon_high": epsilon_high},
            "rollout": {"mode": mode, "gpu_memory_utilization": share},
        }
        paths = dataset_roles(ctx.staged_paths, ctx.scratch_dir)
        needs = reward_inputs(cfg.raw.get("reward"))
        data = list(
            _rows(
                paths["train"],
                64 if ctx.dry_run else None,
                needs=needs,
            )
        )
        if len(data) < engine.per_device_train_batch_size // engine.num_generations:
            raise DatasetError(
                "MRL-DATA-001", "There are not enough prompts for one training batch."
            )
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        context = self._inspection.context_length
        if context is None:
            raise ConfigError("MRL-VAL-003", "The model does not specify a context length.")
        for number, row in enumerate(data, 1):
            row["mrl_messages"] = row["prompt"] if isinstance(row["prompt"], list) else None
            if isinstance(row["prompt"], list):
                if tokenizer.chat_template is None:
                    raise ConfigError("MRL-CAP-016", "This model has no chat template.")
                row["prompt"] = tokenizer.apply_chat_template(
                    row["prompt"], tokenize=False, add_generation_prompt=True
                )
            # Both pinned trainers tokenize rendered strings with the tokenizer's special tokens.
            size = len(tokenizer(text=row["prompt"], truncation=False)["input_ids"])
            if size + engine.max_completion_length > context:
                raise DatasetError(
                    "MRL-DATA-001",
                    f"Record {number} needs {size} prompt tokens and "
                    f"{engine.max_completion_length} completion tokens. "
                    f"The model's context holds {context}.",
                )
        if ctx.dry_run and cfg.raw.get("managed_reward_probe") is True:
            return PreparedJob(effective, self._total_steps)
        if ctx.dry_run and (use_vllm or (target is not None and target.kind != device.kind)):
            client = _reward_client(ctx)
            client.close()
            return PreparedJob(effective, self._total_steps)

        url = (
            server_url(ctx.allocation.role_endpoints.get("rollout", ""))
            if mode == "server"
            else None
        )
        dtype = _weight_dtype(precision, common.update.strategy)
        strategy = common.update.strategy
        model_args: dict[str, Any] = {"dtype": dtype, "trust_remote_code": False}
        lora = common.update.lora
        peft_config = None
        if strategy != "full":
            peft_config = LoraConfig(
                r=lora.r,
                lora_alpha=lora.alpha,
                lora_dropout=lora.dropout,
                target_modules=list(lora.target_modules)
                if isinstance(lora.target_modules, tuple)
                else lora.target_modules,
                task_type="CAUSAL_LM",
            )
        if strategy == "qlora":
            if device.kind != "cuda":
                raise ConfigError("MRL-CAP-250", "QLoRA needs an NVIDIA GPU.")
            model_args["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype="bfloat16" if precision == "bf16" else "float16",
            )
            model_args["device_map"] = {"": 0}
        flags = Flags(self.pause_requested, self.cancel_requested, self.checkpoint_requested)
        self._bridge = bridge = make_bridge(
            flags,
            sources=_metric_sources(cfg.algorithm),
            kind="full_resume" if strategy == "full" else "adapter_only",
            method=strategy,
            sampler=None,
            samples_every=0,
        )
        client = self._rl_client = _reward_client(ctx)
        if state:
            client.load_state_dict(state["reward"])
        parent = None if state is None else state["policy_version"]
        next_version = cfg.raw.get("policy_version_base", 0)
        last_version = cfg.raw.get("policy_version_limit", 2**63 - 1)
        if (
            type(next_version) is not int
            or type(last_version) is not int
            or not 0 <= next_version <= last_version < 2**63
            or (
                parent is not None
                and (next_version <= parent or cfg.raw.get("parent_policy_version") != parent)
            )
        ):
            raise ConfigError(
                "MRL-CAP-251", "The launch did not reserve a policy after the committed checkpoint."
            )
        sync = PolicySync(ctx.run_id, next_version, parent, bridge.emit, last_version=last_version)
        sync.emit_metrics = bridge.emit
        rewards = Rewards(
            client, sync, engine.num_generations, engine.max_completion_length, bridge.emit
        )
        rewards.allow_samples = cfg.raw.get("allow_reward_samples") is True
        rewards.components = needs.components
        if state:
            rewards.batch = state["batch"]
        is_rloo = cfg.algorithm == "rloo"
        config_type = RLOOConfig if is_rloo else GRPOConfig
        trainer_type = RLOOTrainer if is_rloo else GRPOTrainer
        switches = {} if is_rloo else METHODS[cfg.algorithm]
        args = config_type(
            output_dir=str(ctx.work_dir / "trainer"),
            max_steps=self._total_steps,
            learning_rate=engine.learning_rate,
            per_device_train_batch_size=engine.per_device_train_batch_size,
            gradient_accumulation_steps=1,
            steps_per_generation=1,
            num_generations=engine.num_generations,
            max_completion_length=engine.max_completion_length,
            temperature=engine.temperature,
            beta=engine.beta,
            epsilon=engine.epsilon,
            gradient_checkpointing=engine.gradient_checkpointing,
            seed=common.seed,
            data_seed=common.seed,
            disable_dropout=True,
            model_init_kwargs=model_args,
            use_cpu=device.kind == "cpu",
            bf16=precision == "bf16",
            fp16=precision == "fp16",
            use_vllm=use_vllm,
            vllm_mode="server" if url else "colocate",
            vllm_server_base_url=url,
            vllm_gpu_memory_utilization=share or 0.3,
            logging_steps=1,
            save_steps=engine.save_steps,
            report_to=[],
            disable_tqdm=True,
            logging_nan_inf_filter=False,
            epsilon_high=epsilon_high,
            **switches,
        )

        def construct_trainer() -> Any:
            return trainer_type(
                model=str(model),
                args=args,
                processing_class=tokenizer,
                train_dataset=Dataset.from_list(data),
                reward_funcs=rewards.score,
                peft_config=peft_config,
            )

        self._trainer = trainer = (
            start_server_trainer(construct_trainer) if url else construct_trainer()
        )
        rewards.eos_token_ids = set(trainer.eos_token_ids)
        # A local callback covers a whole update only in this pinned layout.
        if (
            trainer.accelerator.num_processes == 1
            and args.gradient_accumulation_steps == 1
            and args.steps_per_generation == 1
            and args.num_iterations == 1
        ):
            rewards.optimizer_batch_size = args.generation_batch_size
        trainer.remove_callback(PrinterCallback)
        peer = self._peer(trainer, use_vllm, url)
        probe = tokenizer("A short test of the policy.", add_special_tokens=False)["input_ids"][:8]
        if len(probe) < 2:
            raise ConfigError("MRL-VAL-003", "The tokenizer could not build a rollout probe.")
        verify = _install_rollout(trainer, bridge, peer, probe, rewards, sync)
        _install_checkpoint(trainer, bridge, rewards, sync, cfg.algorithm, verify)
        trainer.add_callback(bridge)
        return PreparedJob(effective, self._total_steps)

    def _peer(self, trainer: Any, use_vllm: bool, url: str | None) -> RolloutPeer:
        return VllmPeer(trainer, url) if use_vllm else SharedModel(trainer)

    def run(self, ctx: JobContext) -> Iterator[EngineEvent]:
        if ctx.config.algorithm not in METHODS:
            yield from super().run(ctx)
        elif self._start_step < self._total_steps:
            source = str(self._resume) if self._resume else None
            yield from cast(
                "Iterator[EngineEvent]",
                drain(self._bridge, lambda: self._trainer.train(resume_from_checkpoint=source)),
            )

    def cleanup(self, ctx: JobContext) -> None:
        if self._rl_client is not None:
            self._rl_client.close()
        super().cleanup(ctx)

    def classify_failure(
        self, exc: BaseException | None, exit_code: int | None, log_tail: str
    ) -> FailureInfo | None:
        if isinstance(exc, SyncError):
            return FailureInfo(
                common_pb.FAILURE_CLASS_ENGINE_ERROR, SYNC_ERROR, str(exc), retryable=True
            )
        if isinstance(exc, RewardInfraError):
            return FailureInfo(
                common_pb.FAILURE_CLASS_REWARD_INFRA, exc.code, exc.message, retryable=True
            )
        if isinstance(exc, RewardClientError) and exc.code == SANDBOX_VIOLATION:
            return FailureInfo(common_pb.FAILURE_CLASS_SANDBOX_VIOLATION, exc.code, exc.message)
        if isinstance(exc, RewardHashMismatchError):
            return FailureInfo(common_pb.FAILURE_CLASS_USER_CONFIG, exc.code, exc.message)
        return classify(exc, exit_code, log_tail)


def _reward_client(ctx: JobContext) -> RewardClient:
    reward = ctx.config.raw.get("reward")
    if not isinstance(reward, Mapping) or not ctx.reward_socket:
        raise ConfigError("MRL-CAP-004", "Online training needs a pinned reward service.")
    version, digest = reward.get("version_id"), reward.get("exec_sha256")
    if not isinstance(version, str) or not isinstance(digest, str) or len(digest) != 64:
        raise ConfigError("MRL-CAP-004", "The pinned reward is missing its version or bundle hash.")
    client = TrainingRewardClient(
        ctx.reward_socket,
        nonce=os.environ["MRL_WORKER_NONCE"],
        reward_version_id=version,
        attempt_id=ctx.attempt_id,
        expected_sha256=digest,
    )
    try:
        client.describe()
    except BaseException:
        client.close()
        raise
    return client


def _resume_learning_rate(args: Any, state: Any, control: Any, **kwargs: Any) -> None:
    """HF restores the parent's optimizer and linear schedule before on_train_begin."""
    if not state.global_step:
        return
    scheduler = kwargs["lr_scheduler"]
    groups = kwargs["optimizer"].param_groups
    # All groups in the pinned trainers share one configured base rate. Keep
    # the checkpoint's progress and moments, including the very next update.
    for index, (group, base) in enumerate(zip(groups, scheduler.base_lrs, strict=True)):
        if base != args.learning_rate:
            group["lr"] *= args.learning_rate / base
            group["initial_lr"] = scheduler.base_lrs[index] = args.learning_rate
            scheduler._last_lr[index] = group["lr"]


def _install_rollout(  # noqa: PLR0913, PLR0917 (pinned trainer callbacks)
    trainer: Any,
    bridge: Any,
    peer: RolloutPeer,
    probe: list[int],
    rewards: Rewards,
    sync: PolicySync,
) -> Callable[[int], None]:
    """Admit only verified rollouts and return the same verifier for checkpointing."""
    generate = trainer._generate
    verified_step: int | None = None
    admitted: tuple[int, str] | None = None

    def verify(step: int) -> None:
        nonlocal verified_step
        if verified_step != step:
            model = trainer.model
            sync.synchronize(peer, step, fingerprint(model), probe, score_model(model, probe))
            verified_step = step
        if trainer.use_vllm:
            trainer._last_loaded_step = step

    def checked_generate(prompts: list[Any]) -> Any:
        nonlocal verified_step, admitted
        step = trainer.state.global_step
        admitted = None
        # vLLM samples from a per-batch seed. Reserve 64 distinct sample seeds per batch.
        seed = (trainer.args.seed << 31) | (rewards.batch << 6)
        for attempt in range(2):
            verify(step)
            sampled = lagged = False
            try:
                if sync.count_stale([peer.label()]):
                    raise StaleRolloutError(
                        "The rollout reported a stale policy before generation."
                    )
                sampled = True
                result = (
                    peer.generate(lambda: generate(prompts), seed)
                    if isinstance(peer, VllmPeer)
                    else generate(prompts)
                )
                observed = peer.label()
                if sync.count_stale([observed]):
                    # A valid but older HF label proves positive synchronous lag.
                    # Drop the samples and fail this step even on the first occurrence.
                    lagged = not trainer.use_vllm and not sync.count_stale(
                        [observed], sync.active or 0
                    )
                    raise StaleRolloutError(
                        f"Step {step} expected policy {sync.label} and observed {observed!r}."
                    )
                admitted = (step, observed)
                return result
            except SyncTimeoutError:
                raise
            except SyncError as error:
                if sampled and isinstance(error, StaleRolloutError):
                    bridge.emit(Metrics(step, {"stale_dropped": float(len(prompts))}))
                verified_step = None
                if lagged or attempt == 1:
                    raise
        raise SyncError("The rollout could not generate a verified batch.")

    def before_update(args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        nonlocal admitted
        expected = sync.label
        observed = peer.label()
        if admitted != (state.global_step, expected) or observed != expected:
            raise StaleRolloutError(
                f"Step {state.global_step} expected policy {expected}, "
                f"admitted {admitted!r} and observed {observed!r} before optimization."
            )
        admitted = None

    trainer._generate = checked_generate
    if not trainer.use_vllm:
        bridge.on_pre_optimizer_step = before_update
        bridge.on_train_begin = _resume_learning_rate
    return verify


def _install_checkpoint(  # noqa: PLR0913, PLR0917 (pinned trainer callbacks)
    trainer: Any,
    bridge: Any,
    rewards: Rewards,
    sync: PolicySync,
    method: str,
    verify: Callable[[int], None],
) -> None:
    bridge_save = bridge.on_save

    def saved(args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        step = int(state.global_step)
        verify(step)
        folder = Path(args.output_dir) / f"checkpoint-{step}"
        document = {
            "format": 1,
            "step": step,
            "method": method,
            "switch": METHODS[method],
            "policy_version": sync.active,
            "batch": rewards.batch,
            "seed": trainer.args.seed,
            "reward": rewards.client.state_dict(),
        }
        (folder / STATE_FILE).write_text(json.dumps(document, allow_nan=False), encoding="utf-8")
        bridge_save(args, state, control, **kwargs)

    def emit(event: Any, wait: bool = False) -> None:
        bridge_emit(
            replace(event, policy_version=sync.active)
            if isinstance(event, CheckpointReady)
            else event,
            wait,
        )

    bridge_emit = bridge.emit
    bridge.on_save = saved
    bridge.emit = emit
