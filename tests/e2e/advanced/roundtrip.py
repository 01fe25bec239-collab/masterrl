# ruff: noqa: PLC0415
"""Run installed built-in jobs, inspect the artifact and chat on a private socket."""

import asyncio
import json
import os
import runpy
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.builtin.gguf import TOOLS
from mrl_runtime.checkpoint.files import sha256_file
from mrl_runtime.model import inspect_model
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import run_subprocess

ROOT = Path(__file__).resolve().parents[3]


def agent_session(model: Path, digest: str) -> None:
    """Use the real private socket protocol and close it between requests."""
    with tempfile.TemporaryDirectory(dir="/tmp") as temp:
        home = Path(temp)
        (home / "model").mkdir()
        os.link(model, home / "model/model.gguf")
        address = str(home / "agent.sock")
        writable = home / "g"
        writable.mkdir(mode=0o700)
        sandbox = []
        if sys.platform == "linux":
            sandbox = [
                "bwrap",
                "--die-with-parent",
                "--unshare-all",
                "--ro-bind",
                "/",
                "/",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--bind",
                str(writable),
                str(writable),
                "--chdir",
                str(home),
                "--",
            ]

        with socket.socket(socket.AF_UNIX) as server:
            server.bind(address)
            server.listen(1)
            server.settimeout(30)
            with subprocess.Popen(
                [
                    *sandbox,
                    sys.executable,
                    "-I",
                    "-u",
                    "-c",
                    (ROOT / "crates/mrl-agent/src/serving/inference.py").read_text(),
                    "llama_cpp",
                    "0",
                    address,
                ],
                cwd=home,
                env={"MRL_SERVICE_NONCE": "test", "HOME": str(writable)},
            ) as worker:
                try:
                    channel, _ = server.accept()
                    channel.settimeout(80)
                    with channel, channel.makefile("r", encoding="utf-8") as frames:
                        assert json.loads(frames.readline()) == {
                            "nonce": "test",
                            "ready": True,
                            "template": digest,
                        }
                        assert (writable / "l.sock").is_socket()
                        channel.sendall(b'{"max_tokens":0}\n')
                        assert "error" in json.loads(frames.readline())
                        channel.sendall(
                            b'{"prompt":"hello","max_tokens":4,"temperature":0,"top_p":1}\n'
                        )
                        frame = json.loads(frames.readline())
                        while "text" in frame:
                            frame = json.loads(frames.readline())
                        assert 1 <= frame["completion_tokens"] <= 4
                    assert worker.wait(timeout=15) == 0
                finally:
                    if worker.poll() is None:
                        worker.kill()
                        worker.wait()


async def main() -> None:
    service = runpy.run_path(str(ROOT / "images/llama-cpp/service.py"))
    sys.path.insert(0, str(TOOLS / "lib"))
    build = runpy.run_path(str(Path(__file__).with_name("fixture.py")))["build"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        model = work / "hf"
        build(ROOT / "tests/fixtures/models/.cache/tiny-llama", model)
        config = model / "tokenizer_config.json"
        data = json.loads(config.read_text(encoding="utf-8"))
        (model / "chat_template.json").write_text(
            json.dumps({"chat_template": data.pop("chat_template")}), encoding="utf-8"
        )
        config.write_text(json.dumps(data), encoding="utf-8")
        for fmt in ("f16", "q8_0", "q4_0"):
            folder = work / fmt
            folder.mkdir()
            task, kind = ("gguf", "CONVERT") if fmt == "f16" else ("quantize", "QUANTIZE")
            script = AgentScript(
                {"job_kind": kind, "task": task, "inputs": {"format": fmt}},
                folder,
                {"model": str(model)},
            )
            start = time.monotonic()
            result = await run_subprocess("builtin", script)
            assert result.exit_report is not None
            assert result.exit_report.kind == pb.EXIT_KIND_COMPLETED, (
                result.prepared,
                result.exit_report,
            )
            output = folder / "outputs"
            weights = output / "model.gguf"
            doc = json.loads((output / "inference.json").read_text(encoding="utf-8"))
            manifest = json.loads((output / "artifact-manifest.json").read_text(encoding="utf-8"))
            assert doc["sha256"] == sha256_file(weights)
            assert doc["kind"] == inspect_model(weights).kind == "inference_only"
            assert doc["quantization"] == fmt
            assert doc["chat_template_sha256"] == inspect_model(model).chat_template_sha256
            assert doc["source_files"]["model.safetensors"] == sha256_file(
                model / "model.safetensors"
            )
            assert manifest["source"]["task"] == task
            assert len(manifest["files"]) == 2
            print(
                fmt,
                weights.stat().st_size,
                "bytes",
                round(time.monotonic() - start, 3),
                "s",
                flush=True,
            )
            if fmt != "q8_0":
                continue
            start = time.monotonic()
            with (
                tempfile.TemporaryDirectory(dir="/tmp") as private,
                service["running"](weights, Path(private)) as (socket_path, digest),
            ):
                ready = time.monotonic()
                assert digest
                assert digest == doc["chat_template_sha256"]
                text, prompt, count = service["generate"](
                    socket_path,
                    {
                        "messages": [{"role": "user", "content": "Hello"}],
                        "prompt": None,
                        "temperature": 0,
                        "top_p": 1,
                        "max_tokens": 16,
                    },
                )
                print(
                    "ready",
                    round(ready - start, 3),
                    "s chat",
                    round(time.monotonic() - ready, 3),
                    "s",
                    prompt,
                    count,
                    repr(text),
                    flush=True,
                )
                assert text
                assert 1 <= count <= 16
                assert prompt > 0
            assert not socket_path.exists()
            agent_session(weights, digest)

        await reject_incomplete(model, work)


async def reject_incomplete(model: Path, work: Path) -> None:
    from safetensors.torch import load_file, save_file

    file = model / "model.safetensors"
    state = load_file(file)
    del state[next(key for key in state if key.endswith("q_proj.weight"))]
    file.unlink()
    save_file(state, file)
    for task, kind, fmt in [("gguf", "CONVERT", "f16"), ("quantize", "QUANTIZE", "q8_0")]:
        folder = work / task
        folder.mkdir()
        result = await run_subprocess(
            "builtin",
            AgentScript(
                {"job_kind": kind, "task": task, "inputs": {"format": fmt}},
                folder,
                {"model": str(model)},
            ),
        )
        assert result.exit_report
        assert result.exit_report.kind != pb.EXIT_KIND_COMPLETED
        assert not (folder / "outputs/model.gguf").exists()


if __name__ == "__main__":
    asyncio.run(main())
