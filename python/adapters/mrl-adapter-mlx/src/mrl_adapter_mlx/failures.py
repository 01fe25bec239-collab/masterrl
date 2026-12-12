"""Error codes and failure classification for the MLX engine (the harness's fallback table runs
after this).

Our own errors carry a guidance code and a plain message. MLX and Metal errors we know get a
class and a next step; anything else is left to the harness (it returns ENGINE_ERROR).
"""

import re

from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common
from mrl_runtime.adapter import FailureInfo

# Codes this engine owns (guidance/fragments/errors/p40.yaml).
MLX_UNAVAILABLE = "MRL-ENV-400"
ARCHITECTURE_UNSUPPORTED = "MRL-CAP-400"
FULL_TOO_BIG = "MRL-CAP-401"
DOES_NOT_FIT = "MRL-CAP-402"
# Shared codes reused with the same meaning.
CANNOT_RESUME = "MRL-CAP-251"
OTHER_FORMAT = "MRL-CAP-020"
NO_CHAT_TEMPLATE = "MRL-CAP-016"
DATASET_INVALID = "MRL-DATA-001"
ENV_BROKEN = "MRL-ENV-202"

_METAL_OOM = re.compile(
    r"\[metal::malloc\]|Insufficient Memory|OutOfMemory|out of memory|"
    r"greater than the maximum allowed buffer size",
    re.IGNORECASE,
)
_UNSUPPORTED_MODEL = re.compile(r"Model type \S+ not supported", re.IGNORECASE)


class AdapterError(Exception):
    """A failure the adapter found itself: a guidance code, a class and a plain message."""

    failure_class: "common.FailureClass" = common.FAILURE_CLASS_ENGINE_ERROR

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(f"{code}: {message}" + (f" {hint}" if hint else ""))
        self.code = code
        self.message = message
        self.hint = hint


class ConfigError(AdapterError):
    """A setting, model or checkpoint this run can't use (USER_CONFIG, not retried)."""

    failure_class = common.FAILURE_CLASS_USER_CONFIG


class DatasetError(AdapterError):
    """A dataset record this run can't use (DATA, not retried)."""

    failure_class = common.FAILURE_CLASS_DATA

    def __init__(self, code: str, message: str, hint: str = "", *, role: str = "train") -> None:
        super().__init__(code, message, hint)
        self.role = role


class MlxUnavailableError(AdapterError):
    """MLX can't run on this machine (DEPENDENCY_ENV, not retried)."""

    failure_class = common.FAILURE_CLASS_DEPENDENCY_ENV


class ModelIncompatibleError(AdapterError):
    """MLX can't load or train this model (MODEL_INCOMPATIBLE, not retried)."""

    failure_class = common.FAILURE_CLASS_MODEL_INCOMPATIBLE


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in out and len(out) < 10:
        out.append(current)
        current = current.__cause__ or current.__context__
    return out


def classify(exc: BaseException | None, exit_code: int | None, log_tail: str) -> FailureInfo | None:
    """TrainingEngine.classify_failure for the MLX engine."""
    if exc is None:
        return None
    for e in _chain(exc):
        if isinstance(e, AdapterError):
            message = f"{e.message} {e.hint}".strip()
            return FailureInfo(e.failure_class, e.code, message)
        text = str(e)
        if isinstance(e, MemoryError) or (isinstance(e, RuntimeError) and _METAL_OOM.search(text)):
            return FailureInfo(
                common.FAILURE_CLASS_OOM,
                "OOM_GPU",
                "The Mac ran out of memory for training. Lower the batch size or max length, "
                "turn on gradient checkpointing, or use QLoRA.",
            )
        if isinstance(e, ValueError) and _UNSUPPORTED_MODEL.search(text):
            return FailureInfo(
                common.FAILURE_CLASS_MODEL_INCOMPATIBLE,
                ARCHITECTURE_UNSUPPORTED,
                "MLX can't train this kind of model. Pick a text-only Llama or Qwen2 model.",
            )
        if isinstance(e, FloatingPointError):
            return FailureInfo(
                common.FAILURE_CLASS_NUMERIC_DIVERGENCE,
                "NAN_LOSS",
                "Training numbers went out of range. Lower the learning rate, or use fp32.",
            )
    return None
