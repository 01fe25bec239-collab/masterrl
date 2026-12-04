"""TC1-TC7 (Doc 05 §3) on the Mac's GPU, as `mrl-conformance mlx --gpu` runs them."""

# pyright: reportMissingImports=false

import asyncio
from pathlib import Path

import pytest
from conftest import needs_mlx

from mrl_adapter_mlx.conformance import conformance_profile
from mrl_runtime.testkit.conformance import run_suite


@needs_mlx
@pytest.mark.slow
def test_conformance_suite_passes_on_the_mac(model_dir: Path) -> None:
    assert model_dir.is_dir()  # the fixture the profile stages
    results = asyncio.run(run_suite(conformance_profile(), gpu=True))
    failed = [f"{r.case}: {r.detail}" for r in results if r.status != "pass"]
    assert not failed
    assert [r.case for r in results] == ["TC1", "TC2", "TC3", "TC4", "TC5", "TC6", "TC7"]
