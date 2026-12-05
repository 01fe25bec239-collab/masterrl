"""The MLX training loop: build the model, train step by step, write and restore checkpoints.

Everything that touches MLX runs on one thread (the harness's `run()` thread): MLX streams
belong to the thread that made them. Training is our own loop over `mlx_lm` parts (model
loading, LoRA layers, quantization) instead of `mlx_lm.tuner.train`, because that one saves no
optimizer state and restarts its schedule on resume, and it stops only at its own times. Here
every optimizer step is a safe point for pause, cancel and on-demand checkpoints.
"""

# pyright: reportMissingImports=false
# (the root type check runs without this adapter's environment)

import json
import math
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.generate import generate
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load, make_shards, maybe_set_recommended_wired_limit, quantize_model

from mrl_adapter_mlx import checkpoint as ck
from mrl_adapter_mlx.config import Settings
from mrl_adapter_mlx.data import BatchPlan, Example, pad
from mrl_adapter_mlx.failures import CANNOT_RESUME, ConfigError, ModelIncompatibleError
from mrl_runtime.adapter import (
    AdapterInfo,
    CheckpointReady,
    EngineEvent,
    Metrics,
    Progress,
    RolloutSample,
    Samples,
)

DTYPES = {"bf16": mx.bfloat16, "fp32": mx.float32}
SAMPLE_NEW_TOKENS = 48


@dataclass
class Flags:
    """The engine's control flags (BaseEngine sets them from the harness thread)."""

    pause: threading.Event
    cancel: threading.Event
    checkpoint: threading.Event


@dataclass(frozen=True)
class Job:
    """What prepare() worked out; run() needs nothing else."""

    settings: Settings
    model_dir: Path
    precision: str
    hf_names: frozenset[str]
    plan: BatchPlan
    total_steps: int
    train: Sequence[Example]
    evaluation: Sequence[Example]
    prompts: Sequence[str]
    work_dir: Path
    resume_from: Path | None
    fixed: dict[str, Any]


@dataclass
class _Window:
    """Totals since the last metrics report."""

    ce: float = 0.0
    targets: float = 0.0
    tokens: int = 0
    seconds: float = 0.0

    def reset(self) -> None:
        self.ce = self.targets = 0.0
        self.tokens = 0
        self.seconds = 0.0


def _layer_keys(model: nn.Module, targets: str | Sequence[str]) -> set[str]:
    """Module paths inside a transformer block that get a LoRA: every Linear (and quantized
    Linear) for `all-linear`, else those whose last name is listed. Embeddings and mixture-of-
    experts layers are left out: PEFT, which reads our checkpoints, has no plain LoRA for them."""
    keys: set[str] = set()
    names = None if isinstance(targets, str) else set(targets)
    for layer in model.layers:
        for path, module in layer.named_modules():
            if isinstance(module, nn.Linear | nn.QuantizedLinear) and (
                names is None or path.rsplit(".", 1)[-1] in names
            ):
                keys.add(path)
    return keys


def build(job: Job) -> tuple[nn.Module, Any, dict[str, Any], list[str]]:
    """The model ready to train, its tokenizer, config, and the LoRA module leaf names."""
    s = job.settings
    mx.random.seed(s.common.seed)
    model, tokenizer, config = load(str(job.model_dir), return_config=True)
    model.set_dtype(DTYPES[job.precision])
    if s.strategy == "qlora":
        model, config = quantize_model(
            model, config, s.engine.quantization_group_size, s.engine.quantization_bits
        )
    model.freeze()
    modules: list[str] = []
    if s.adapter:
        lora = s.common.update.lora
        keys = _layer_keys(model, lora.target_modules)
        if not keys:
            raise ConfigError(
                "MRL-VAL-003",
                f"This model has no layer named {', '.join(lora.target_modules)}.",
                "Use all-linear, or names like q_proj and v_proj.",
            )
        cfg = {"rank": lora.r, "scale": lora.alpha / lora.r, "dropout": lora.dropout, "keys": keys}
        linear_to_lora_layers(model, len(model.layers), cfg)
        modules = sorted({k.rsplit(".", 1)[-1] for k in keys})
    else:
        model.unfreeze()
    _check_names(model, job)
    if s.engine.gradient_checkpointing:
        grad_checkpoint(model.layers[0])
    return model, tokenizer, config, modules


def _check_names(model: nn.Module, job: Job) -> None:
    """Checkpoints use Hugging Face names; refuse a model whose MLX names differ from them."""
    if job.settings.adapter:
        names = {
            k.rsplit(".", 1)[0] + ".weight" for k, _ in tree_flatten(model.trainable_parameters())
        }
    else:
        names = {k for k, _ in tree_flatten(model.parameters())}
    unknown = sorted(n for n in names if n not in job.hf_names)
    if unknown:
        raise ModelIncompatibleError(
            "MRL-CAP-400",
            "MLX names this model's layers differently from Hugging Face "
            f"({unknown[0]}), so its checkpoints could not be read by the rest of the app.",
            "Pick a model MLX supports with standard layer names, like Llama or Qwen2.",
        )


def _schedule(settings: Settings, total: int) -> Callable[[mx.array], mx.array] | float:
    e = settings.engine
    lr = e.learning_rate
    warmup = round(e.warmup_ratio * total) if e.lr_scheduler_type != "constant" else 0
    rest = max(total - warmup, 1)
    main: Callable[[mx.array], mx.array] | float
    if e.lr_scheduler_type == "cosine":
        main = optim.cosine_decay(lr, rest)
    elif e.lr_scheduler_type == "linear":
        main = optim.linear_schedule(lr, 0.0, rest)
    else:
        main = lr
    if not warmup:
        return main
    head = optim.linear_schedule(0.0, lr, warmup)
    tail = main if callable(main) else (lambda _step: mx.array(lr))
    return optim.join_schedules([head, tail], [warmup])


def make_optimizer(settings: Settings, total: int) -> optim.Optimizer:
    e = settings.engine
    lr = _schedule(settings, total)
    if e.optim == "adamw":
        return optim.AdamW(learning_rate=lr, weight_decay=e.weight_decay)
    if e.optim == "adam":
        return optim.Adam(learning_rate=lr)
    if e.optim == "sgd":
        return optim.SGD(learning_rate=lr, weight_decay=e.weight_decay)
    return optim.Adafactor(learning_rate=lr, relative_step=False, scale_parameter=False)


def _loss(model: nn.Module, tokens: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    """Summed cross-entropy over the masked targets, and how many targets there were."""
    logits = model(tokens[:, :-1])
    targets = mask[:, 1:]
    ce = nn.losses.cross_entropy(logits, tokens[:, 1:]) * targets
    return ce.astype(mx.float32).sum(), targets.sum()


class Trainer:
    """One training attempt: `events()` yields what the harness reports."""

    def __init__(self, job: Job, flags: Flags) -> None:
        self.job = job
        self.flags = flags
        self.model, self.tokenizer, self.config, self.modules = build(job)
        self.optimizer = make_optimizer(job.settings, job.total_steps)
        self.optimizer.init(self.model.trainable_parameters())
        self.step = 0
        self.num_tokens = 0
        self.pad_id = int(self.tokenizer.pad_token_id or self.tokenizer.eos_token_id or 0)
        self._grad = nn.value_and_grad(self.model, _loss)
        if job.resume_from is not None:
            self._restore(job.resume_from)

    # ---- the loop ----

    def events(self) -> Iterator[EngineEvent]:
        job, s = self.job, self.job.settings
        maybe_set_recommended_wired_limit()
        window = _Window()
        while self.step < job.total_steps:
            if self.flags.cancel.is_set():
                return
            t0 = time.perf_counter()
            loss_sum, targets, tokens, lr, norm = self._update(self.step + 1)
            self.step += 1
            self.num_tokens += tokens
            window.ce += loss_sum
            window.targets += targets
            window.tokens += tokens
            window.seconds += time.perf_counter() - t0
            if not math.isfinite(loss_sum):
                raise FloatingPointError("The training loss is not finite.")
            yield Progress(self.step, job.total_steps, epoch=job.plan.epoch(self.step))
            last = self.step >= job.total_steps
            if self.step % s.engine.logging_steps == 0 or last or self.flags.pause.is_set():
                yield self._metrics(window, lr, norm)
                window.reset()
            sample = s.engine.samples_every and self.step % s.engine.samples_every == 0
            if sample and (batch := self._samples()) is not None:
                yield batch
            if job.evaluation and (self.step % s.engine.save_steps == 0 or last):
                yield Metrics(self.step, {"eval_loss": self._eval_loss()}, split="eval")
            if self.flags.cancel.is_set():
                return
            pause = self.flags.pause.is_set()
            if (
                last
                or pause
                or self.flags.checkpoint.is_set()
                or self.step % s.engine.save_steps == 0
            ):
                self.flags.checkpoint.clear()
                yield self._save(is_final=last)
            if pause and not last:
                return

    def _update(self, step: int) -> tuple[float, float, int, float, float]:
        job = self.job
        # Dropout noise depends only on (seed, step), so a resumed step repeats it exactly.
        mx.random.seed((job.settings.common.seed << 24) + step)
        acc: Any = None
        ce_total = mx.array(0.0)
        n_total = mx.array(0.0)
        tokens = 0
        for idx in job.plan.micro_batches(step):
            batch = [job.train[i] for i in idx]
            tokens += sum(len(e.tokens) for e in batch)
            x, m = pad(batch, self.pad_id)
            (ce, n), grad = self._grad(self.model, mx.array(x), mx.array(m))
            acc = grad if acc is None else tree_map(mx.add, acc, grad)
            ce_total = ce_total + ce
            n_total = n_total + n
            mx.eval(acc, ce_total, n_total)
        grads = tree_map(lambda g: g / n_total, acc)
        grads, norm = optim.clip_grad_norm(grads, job.settings.engine.max_grad_norm)
        self.optimizer.update(self.model, grads)
        mx.eval(self.model.trainable_parameters(), self.optimizer.state, norm)
        # MLX sets the scheduled rate during update(): this is the one the step just used.
        lr = self.optimizer.learning_rate.item()
        return ce_total.item(), n_total.item(), tokens, lr, norm.item()

    def _metrics(self, w: _Window, lr: float, norm: float) -> Metrics:
        loss = w.ce / w.targets if w.targets else float("nan")
        values = {
            "loss": loss,
            "learning_rate": lr,
            "grad_norm": norm,
            "num_tokens": float(self.num_tokens),
            "tokens_per_second": w.tokens / w.seconds if w.seconds > 0 else 0.0,
            "peak_memory_gib": mx.get_peak_memory() / 2**30,
        }
        return Metrics(self.step, values)

    def _eval_loss(self) -> float:
        job = self.job
        size = job.settings.engine.per_device_train_batch_size
        ce = mx.array(0.0)
        n = mx.array(0.0)
        self.model.eval()
        try:
            for start in range(0, len(job.evaluation), size):
                x, m = pad(job.evaluation[start : start + size], self.pad_id)
                c, k = _loss(self.model, mx.array(x), mx.array(m))
                ce, n = ce + c, n + k
                mx.eval(ce, n)
        finally:
            self.model.train()
        value = (ce / n).item() if n.item() else float("nan")
        if not math.isfinite(value):
            raise FloatingPointError("The evaluation loss is not finite.")
        return value

    def _samples(self) -> Samples | None:
        items: list[RolloutSample] = []
        self.model.eval()
        try:
            for i, prompt in enumerate(self.job.prompts):
                text = generate(
                    self.model, self.tokenizer, prompt, max_tokens=SAMPLE_NEW_TOKENS, verbose=False
                )
                tokens = len(self.tokenizer.encode(text, add_special_tokens=False))
                items.append(
                    RolloutSample(f"step{self.step}-{i}", prompt, text, completion_tokens=tokens)
                )
        finally:
            self.model.train()
        return Samples(self.step, tuple(items)) if items else None

    # ---- checkpoints ----

    def _save(self, *, is_final: bool) -> CheckpointReady:
        job, s = self.job, self.job.settings
        out = job.work_dir / "checkpoints" / f"step-{self.step:07d}"
        out.mkdir(parents=True, exist_ok=False)
        if s.adapter:
            self._save_adapter(out)
        else:
            self._save_full(out)
        ck.copy_files(job.model_dir, out, ck.TOKENIZER_FILES)
        mx.save_safetensors(str(out / ck.OPTIMIZER), dict(tree_flatten(self.optimizer.state)))
        state = {
            "format": ck.FORMAT,
            "step": self.step,
            "total_steps": job.total_steps,
            "epoch": job.plan.epoch(self.step),
            "num_tokens": self.num_tokens,
            **job.fixed,
        }
        (out / ck.TRAINER_STATE).write_text(json.dumps(state, indent=2), encoding="utf-8")
        adapter = None
        if s.adapter:
            lora = s.common.update.lora
            method = "qlora" if s.strategy == "qlora" else "lora"
            adapter = AdapterInfo(method, lora.r, lora.alpha, tuple(self.modules))
        kind = "adapter_only" if s.adapter else "full_resume"
        return CheckpointReady(self.step, out, kind, is_final=is_final, adapter=adapter)

    def _save_adapter(self, out: Path) -> None:
        lora = self.job.settings.common.update.lora
        params = dict(tree_flatten(self.model.trainable_parameters()))
        weights = {ck.peft_key(k): v.T for k, v in params.items()}
        mx.save_safetensors(str(out / ck.ADAPTER_WEIGHTS), weights, metadata={"format": "pt"})
        config = ck.peft_config(
            r=lora.r,
            alpha=lora.alpha,
            dropout=lora.dropout,
            modules=self.modules,
            base=self.job.model_dir.name,
        )
        (out / ck.ADAPTER_CONFIG).write_text(json.dumps(config, indent=2), encoding="utf-8")

    def _save_full(self, out: Path) -> None:
        save_hf_weights(dict(tree_flatten(self.model.parameters())), out)
        ck.copy_files(self.job.model_dir, out, ck.CONFIG_FILES)

    def _restore(self, path: Path) -> None:
        state = ck.read_state(path)
        if self.job.settings.adapter:
            loaded = mx.load(str(path / ck.ADAPTER_WEIGHTS))
            weights = {ck.mlx_key(k): v.T for k, v in loaded.items()}
            expected = {k for k, _ in tree_flatten(self.model.trainable_parameters())}
            if set(weights) != expected:
                raise ConfigError(
                    CANNOT_RESUME, "The checkpoint's adapter doesn't match this run's LoRA layers."
                )
            self.model.load_weights(list(weights.items()), strict=False)
        else:
            self.model.load_weights(list(load_hf_weights(path).items()), strict=True)
        optimizer_state = mx.load(str(path / ck.OPTIMIZER))
        expected_state = dict(tree_flatten(self.optimizer.state))
        if optimizer_state.keys() != expected_state.keys() or any(
            value.shape != expected_state[key].shape for key, value in optimizer_state.items()
        ):
            raise ConfigError(
                CANNOT_RESUME, "The checkpoint's optimizer state doesn't fit this run."
            )
        self.optimizer.state = tree_unflatten(list(optimizer_state.items()))
        mx.eval(self.model.parameters(), self.optimizer.state)
        self.step = int(state["step"])
        self.num_tokens = int(state.get("num_tokens", 0))


def save_hf_weights(weights: dict[str, mx.array], out: Path) -> list[str]:
    """Weights as Hugging Face safetensors (sharded past 5 GB, with an index); file names."""
    shards = make_shards(weights)
    if len(shards) == 1:
        mx.save_safetensors(str(out / "model.safetensors"), shards[0], metadata={"format": "pt"})
        return ["model.safetensors"]
    names: list[str] = []
    weight_map: dict[str, str] = {}
    for i, shard in enumerate(shards, start=1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(out / name), shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(shard, name))
        names.append(name)
    index = {
        "metadata": {"total_size": sum(v.nbytes for v in weights.values())},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), "utf-8")
    return [*names, "model.safetensors.index.json"]


def load_hf_weights(folder: Path) -> dict[str, mx.array]:
    """The safetensors weights of a full checkpoint (one file or shards)."""
    weights: dict[str, mx.array] = {}
    for f in sorted(folder.glob("model*.safetensors")):
        weights.update(mx.load(str(f)))
    return weights
