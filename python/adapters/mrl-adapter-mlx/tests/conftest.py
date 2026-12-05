"""Session fixtures and the `needs_mlx` mark.

Tests that train or export need MLX, which runs only on Apple Silicon Macs: elsewhere they
skip and say why. The tiny model comes from tools/fixtures/make_fixtures.py; without it the
tests that need it skip, unless MRL_TEST_MLX_FIXTURES_REQUIRED=1 (ci-mac sets it), which
turns a missing fixture into a failure.
"""

import os
from pathlib import Path

import pytest

from mrl_adapter_mlx.conformance import fixtures
from mrl_adapter_mlx.engine import mlx_problem

REQUIRED = os.environ.get("MRL_TEST_MLX_FIXTURES_REQUIRED") == "1"
_PROBLEM = mlx_problem()

needs_mlx = pytest.mark.skipif(
    _PROBLEM is not None, reason=f"needs MLX on an Apple Silicon Mac: {_PROBLEM}"
)


def _fixture(role: str) -> Path:
    try:
        return fixtures()[role]
    except FileNotFoundError as exc:
        if REQUIRED:
            raise
        pytest.skip(str(exc))


@pytest.fixture(scope="session")
def model_dir() -> Path:
    return _fixture("model")


@pytest.fixture(scope="session")
def train_file() -> Path:
    return _fixture("train")
