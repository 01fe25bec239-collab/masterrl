"""Session fixtures and the `needs_mlx` mark.

Tests that train or export need MLX, which runs only on Apple Silicon Macs: elsewhere they
skip and say why. The tiny model comes from tools/fixtures/make_fixtures.py; without it the
tests that need it skip, unless MRL_TEST_MLX_FIXTURES_REQUIRED=1 (ci-mac sets it), which
turns a missing fixture into a failure.
"""

import json
import os
from pathlib import Path

import pytest

from mrl_adapter_mlx.conformance import fixtures
from mrl_adapter_mlx.data import MESSAGES, PROMPT_COMPLETION
from mrl_adapter_mlx.engine import mlx_problem
from mrl_runtime.data.adapter import ShardWriter, write_manifest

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


@pytest.fixture
def staged_datasets(tmp_path: Path, model_dir: Path, train_file: Path) -> dict[str, Path]:
    """The scheduler's folders, including a different schema for the last evaluation."""
    staged = {"model": model_dir}
    messages = json.loads(train_file.read_text(encoding="utf-8").splitlines()[0])
    pair = {"prompt": "What is two plus two?", "completion": "four"}
    for name, schema, records in (
        ("dataset_0", MESSAGES, [("train", messages), ("validation", messages)]),
        ("dataset_1", MESSAGES, [("train", messages), ("train", messages)]),
        ("dataset_2", PROMPT_COMPLETION, [("train", pair), ("train", pair), ("validation", pair)]),
    ):
        root = tmp_path / name
        writer = ShardWriter(root)
        for split, record in records:
            writer.add(record, split)
        write_manifest(root, schema, writer.close())
        staged[name] = root
    return staged
