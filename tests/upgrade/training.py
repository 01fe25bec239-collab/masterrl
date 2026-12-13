"""Carry a live CPU worker across a real previous-to-current core restart."""

import os
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e" / "m1"))
import stack  # pyright: ignore[reportMissingImports]
from chaos.chaos import Chaos
from e2e1 import Run  # pyright: ignore[reportMissingImports]
from stack import Stack  # pyright: ignore[reportMissingImports]


def upgrade(previous: Path) -> None:
    current = stack.BIN
    with tempfile.TemporaryDirectory(prefix="mrl-upgrade-") as temp:
        root = Path(temp)
        old = root / "bin"
        old.mkdir()
        (old / "mrl-server").symlink_to(previous.resolve(strict=True))
        for name in ("mrl", "mrl-agent"):
            (old / name).symlink_to(current / name)
        services = Stack(work=root, db_name=f"mrl_upgrade_{uuid.uuid4().hex}", own_storage=True)
        try:
            stack.BIN = old
            services.up({"trl"})
            exercise = Run(services)
            chaos = Chaos(services, exercise, *exercise.seed())
            run = chaos.submit("upgrade")
            saved = max(chaos.committed(run), key=lambda c: c["step"])
            assert services.run_state(run)["state"] == "RUNNING"
            services.stop_core(kill=True)
            stack.BIN = current
            services.start_core()
            chaos.recover(run, allow_resume=False)
            checkpoints = [c for c in exercise.checkpoints(run) if c["state"] == "COMMITTED"]
            assert any(c["id"] == saved["id"] and c["step"] == saved["step"] for c in checkpoints)
            assert any(c["is_final"] and c["step"] > saved["step"] for c in checkpoints)
            assert any(step > saved["step"] for step, _ in exercise.losses(run))
            print("CPU upgrade retained the checkpoint and advanced from step", saved["step"])
        finally:
            stack.BIN = current
            services.down()


if __name__ == "__main__":
    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            del os.environ[key]
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    upgrade(Path(sys.argv[1]))
