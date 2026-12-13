"""Laptop L1 with staged local teacher, student and rl.prompt.v1 data."""

# pyright: reportMissingImports=false
import argparse
import time
from pathlib import Path

import torch

from mrl_runtime.adapter import (
    HardwareProfile,
    ResolvedConfig,
    ValidationRequest,
    load_engine,
    resolve_engine,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("model", "teacher", "train"):
        parser.add_argument(role, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Select a laptop with CUDA.")
    engine = load_engine(resolve_engine("trl"))
    cfg = ResolvedConfig(
        "distill_logit",
        {"teacher_model_version_id": "local-l1", "update": {"strategy": "full"}},
        {"max_length": 128},
        {},
        {},
    )
    hardware = HardwareProfile(gpu_indices=(0,))
    start = time.monotonic()
    report = engine.validate(ValidationRequest(cfg, vars(args), hardware))
    if not report.ok:
        raise SystemExit(str(report.issues))
    print(
        torch.cuda.get_device_name(0),
        f"L1 passed in {time.monotonic() - start:.2f}s",
        engine.estimate(cfg, hardware),
    )


if __name__ == "__main__":
    main()
