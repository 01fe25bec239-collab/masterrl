"""Find the model from the tests even when CI installs a wheel outside the checkout."""

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def model_dir() -> Path:
    path = Path(__file__).resolve().parents[5] / "tests/fixtures/models/.cache/tiny-llama"
    if not (path / "model.safetensors").is_file():
        if os.environ.get("MRL_TEST_TRL_FIXTURES_REQUIRED") == "1":
            pytest.fail("Generate tiny-llama before running preference conformance.")
        pytest.skip("The tiny-llama fixture was not generated.")
    return path
