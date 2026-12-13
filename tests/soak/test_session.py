"""The GPU launcher isolates suite scratch space and deletes only the session it created."""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/gpu-session"))


def test_ssh_host_and_session_cleanup(tmp_path):
    isolated = importlib.import_module("isolated")
    commands = []

    def ssh(command):
        commands.append(command)
        return "laptop-a\n"

    with (
        pytest.raises(RuntimeError, match="hostname"),
        isolated.remote(ssh, "laptop-b", "mrl_tierg_abcd1234"),
    ):
        pytest.fail("wrong host")
    assert commands == ["hostname"]
    with (
        pytest.raises(RuntimeError, match="session"),
        isolated.remote(ssh, "laptop-a", "../shared"),
    ):
        pytest.fail("invalid session")
    with (
        pytest.raises(RuntimeError, match="workload"),
        isolated.remote(ssh, "laptop-a", "mrl_tierg_abcd1234"),
    ):
        raise RuntimeError("workload")
    assert commands[-1] == 'rm -rf -- "$HOME/mrl-tier-g/mrl_tierg_abcd1234"'
    other = tmp_path / "other"
    other.mkdir()
    with isolated.work(tmp_path) as scratch:
        (scratch / "model").write_text("session")
    assert not scratch.exists()
    assert other.is_dir()
