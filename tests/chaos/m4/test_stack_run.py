"""Keep enough evidence to diagnose a timeout without publishing the attempt directory."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_timeout_report(tmp_path, capsys):
    pytest.importorskip("safetensors.numpy")
    scenario = runpy.run_path(str(Path(__file__).with_name("stack_run.py")))
    peer = tmp_path / "peer"
    secret = "private launch credential"
    token = "ab" * 32
    for rank, root in enumerate((tmp_path, peer)):
        job = root / "agent-state/jobs/att_01/staging"
        logs = job / "scratch/tmp123/session_123/logs"
        logs.mkdir(parents=True)
        (logs / "raylet.out").write_text(f"ray {rank} {token}", encoding="utf-8")
        (job / "failure").mkdir()
        (job / "failure/traceback.txt").write_text(f"exception {rank}", encoding="utf-8")
        (root / "agent.log").write_text(
            f"old data{'x' * 5000}\nagent {rank} {secret}", encoding="utf-8"
        )
        (job.parent / "attempt.json").write_text("private spec", encoding="utf-8")

    def sql(query):
        if "compute_nodes" in query:
            raise OSError
        return "job RUNNING" if "FROM runs" in query else "attempt event"

    stack = SimpleNamespace(work=tmp_path, secret=secret, sql=sql)
    scenario["diagnostics"](stack, SimpleNamespace(work=peer))
    report = (tmp_path / "diagnostics.txt").read_text(encoding="utf-8")
    assert capsys.readouterr().out == report + "\n"
    for expected in (
        "job RUNNING",
        "attempt event",
        "agent 0",
        "agent 1",
        "ray 0",
        "ray 1",
        "exception 0",
        "exception 1",
    ):
        assert expected in report
    for excluded in ("old data", "private spec", token, secret):
        assert excluded not in report
