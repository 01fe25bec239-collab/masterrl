"""classify_failure: our errors keep their code; known MLX errors get a class and a hint."""

import pytest

from mrl_adapter_mlx.failures import (
    ConfigError,
    DatasetError,
    MlxUnavailableError,
    ModelIncompatibleError,
    classify,
)
from mrl_runtime._generated.mrl.common.v1 import common_pb2 as common


def _wrapped(inner: BaseException) -> RuntimeError:
    try:
        raise RuntimeError("training step failed") from inner
    except RuntimeError as outer:
        return outer


@pytest.mark.parametrize(
    ("exc", "cls", "sub_code"),
    [
        (ConfigError("MRL-CAP-251", "x"), common.FAILURE_CLASS_USER_CONFIG, "MRL-CAP-251"),
        (DatasetError("MRL-DATA-001", "x"), common.FAILURE_CLASS_DATA, "MRL-DATA-001"),
        (
            MlxUnavailableError("MRL-ENV-400", "x"),
            common.FAILURE_CLASS_DEPENDENCY_ENV,
            "MRL-ENV-400",
        ),
        (
            ModelIncompatibleError("MRL-CAP-400", "x"),
            common.FAILURE_CLASS_MODEL_INCOMPATIBLE,
            "MRL-CAP-400",
        ),
        (
            RuntimeError("[metal::malloc] Attempting to allocate 9 bytes which is greater than"),
            common.FAILURE_CLASS_OOM,
            "OOM_GPU",
        ),
        (_wrapped(MemoryError()), common.FAILURE_CLASS_OOM, "OOM_GPU"),
        (
            ValueError("Model type gpt_bigcode not supported."),
            common.FAILURE_CLASS_MODEL_INCOMPATIBLE,
            "MRL-CAP-400",
        ),
        (
            FloatingPointError("The training loss is not finite."),
            common.FAILURE_CLASS_NUMERIC_DIVERGENCE,
            "NAN_LOSS",
        ),
    ],
)
def test_known_failures(exc: BaseException, cls: int, sub_code: str) -> None:
    info = classify(exc, None, "")
    assert info is not None
    assert (info.failure_class, info.sub_code) == (cls, sub_code)
    assert info.message
    assert not info.retryable


def test_our_messages_carry_the_hint() -> None:
    info = classify(ConfigError("MRL-CAP-401", "Too big.", "Use LoRA."), None, "")
    assert info is not None
    assert info.message == "Too big. Use LoRA."


def test_unknown_failures_are_left_to_the_harness() -> None:
    assert classify(RuntimeError("something else"), None, "") is None
    assert classify(None, 1, "") is None
