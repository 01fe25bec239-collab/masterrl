"""This Mac and the unified-memory estimate for a run.

The estimate is P15's (Doc 07 §6) on a `unified` device with Doc 24's headroom: macOS and the
app keep 25% of total memory, so a run may plan on the other 75%. MLX also caps what the GPU
may hold at once (its recommended working set, about 75% on Apple Silicon); the estimate
uses it when it is lower. No MLX import is needed except for that cap, so validation and
the estimate work before the trainer thread starts.
"""

# pyright: reportMissingImports=false
# (the root type check runs without this adapter's environment)

import os
import platform
import sys
from dataclasses import dataclass, replace
from typing import Literal

from mrl_adapter_mlx.config import Settings
from mrl_runtime.estimate import DeviceSpec, Estimate, Headroom, Topology, TrainConfig, estimate
from mrl_runtime.estimate.memory import Component, Optimizer, Phase, verdict
from mrl_runtime.estimate.units import Range, total
from mrl_runtime.model import ModelInspection

UNIFIED_RESERVED_PCT = 25.0  # Doc 24 §3: keep 25% of a Mac's memory for macOS and the app
GIB = 2**30
OPTIMIZERS: dict[str, Optimizer] = {
    "adamw": "adamw",
    "adam": "adamw",
    "sgd": "sgd",
    "adafactor": "adafactor",
}


def on_apple_silicon() -> bool:
    """macOS on an Apple chip (the only place MLX runs)."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def memory_gib() -> float | None:
    """This machine's physical memory (unified memory on a Mac), GiB."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
    except (AttributeError, OSError, ValueError):
        return None


def gpu_working_set_gib() -> float | None:
    """MLX's recommended GPU working set on this Mac, GiB (None off Apple Silicon)."""
    if not on_apple_silicon():
        return None
    import mlx.core as mx  # noqa: PLC0415 (MLX installs only on macOS)

    info = mx.device_info()
    size = info.get("max_recommended_working_set_size")
    return float(size) / GIB if isinstance(size, int | float) and size > 0 else None


def precision(settings: Settings, stored_dtype: str | None) -> Literal["bf16", "fp32"]:
    """The dtype the model trains in. auto: fp32 for full fine-tuning (fp32 master weights),
    bf16 for LoRA/QLoRA on a 16-bit model (the frozen copy), else fp32."""
    chosen = settings.common.precision
    if chosen in ("bf16", "fp32"):
        return chosen
    if settings.adapter and stored_dtype in ("bfloat16", "float16"):
        return "bf16"
    return "fp32"


@dataclass(frozen=True)
class Fit:
    """A run's memory estimate on one Mac."""

    estimate: Estimate
    memory_gib: float | None
    working_set_gib: float | None

    @property
    def peak(self) -> tuple[float, float, float]:
        device = self.estimate.devices[0] if self.estimate.devices else None
        if device is None:
            return (0.0, 0.0, 0.0)
        p = device.peak
        return (p.low, p.expected, p.high)

    def notes(self) -> tuple[str, ...]:
        e = self.estimate
        out = [f"verdict {e.verdict}, confidence {e.confidence}", *e.assumptions]
        if self.working_set_gib is not None:
            out.append(f"MLX lets the GPU use about {self.working_set_gib:.1f} GiB on this Mac")
        return tuple(out)


def linear_target_names(inspection: ModelInspection) -> set[str]:
    """The linear weight names inside transformer blocks on verified model layouts."""
    return {
        tensor.name.rsplit(".", 2)[-2]
        for tensor in inspection.tensors
        if tensor.name.startswith("model.layers.")
        and tensor.name.endswith(".weight")
        and len(tensor.shape) == 2
    }


def fit(
    inspection: ModelInspection,
    settings: Settings,
    memory: float | None,
    train_dtype: str,
    working_set: float | None = None,
) -> Fit:
    """P15's estimate for this run on a Mac with `memory` GiB (None: unknown). `working_set`:
    MLX's GPU cap on that Mac, when it is this one."""
    e = settings.engine
    lora = settings.common.update.lora
    available = linear_target_names(inspection)
    targets = sorted(
        available
        if lora.target_modules == "all-linear"
        else available.intersection(lora.target_modules)
    )
    dtype = "bfloat16" if train_dtype == "bf16" else "float32"
    config = TrainConfig(
        method=settings.strategy,
        seq_len=e.max_length,
        micro_batch=e.per_device_train_batch_size,
        weight_dtype=dtype,
        optimizer=OPTIMIZERS[e.optim],
        grad_checkpointing=e.gradient_checkpointing,
        activation_dtype=dtype,
        lora_rank=lora.r,
        lora_targets=tuple(targets),
        dataloader_workers=0,
    )
    spec = DeviceSpec(
        "unified",
        memory,
        "apple-silicon",
        Headroom(unified_memory_reserved_pct=UNIFIED_RESERVED_PCT),
    )
    result = estimate(inspection, config, Topology(spec))
    device = result.devices[0]
    if not device.phases:
        return Fit(result, memory, working_set)

    phases = device.phases
    if settings.strategy == "qlora":
        width = 2 if dtype == "bfloat16" else 4
        group = e.quantization_group_size
        packed_width = e.quantization_bits / 8 + 2 * width / group
        # On the verified layouts, the 2D weight tensors are Linear or Embedding.
        base_bytes = sum(
            t.numel * (packed_width if len(t.shape) == 2 and not t.shape[-1] % group else width)
            for t in inspection.tensors
        )
        # mlx_lm.load eagerly materializes the stored weights. build() then casts
        # them to the training dtype before quantizing the model.
        full_bytes = max(inspection.weight_bytes, (inspection.param_count or 0) * width)
        full = Component("base weights", Range.exact_bytes(full_bytes), "before MLX quantization")
        packed = Component(
            "base weights", Range.exact_bytes(base_bytes), f"MLX {e.quantization_bits}-bit affine"
        )
        adjusted = []
        for phase in phases:
            base = full if phase.name == "load" else packed
            parts = tuple(base if c.name == base.name else c for c in phase.components)
            adjusted.append(Phase(phase.name, parts, total(c.gib for c in parts)))
        phases = tuple(adjusted)

    peak = Range(
        max(p.total.low for p in phases),
        max(p.total.expected for p in phases),
        max(p.total.high for p in phases),
    )
    capacity = memory
    usable = device.usable_gib
    if working_set is not None:
        capacity = min(memory, working_set) if memory is not None else working_set
        usable = min(usable, working_set) if usable is not None else working_set
    decision = verdict(peak, capacity, usable)
    device = replace(
        device, usable_gib=usable, phases=phases, peak=peak.rounded(), verdict=decision
    )
    return Fit(replace(result, devices=(device,), verdict=decision), memory, working_set)
