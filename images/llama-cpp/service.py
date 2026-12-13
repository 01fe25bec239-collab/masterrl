"""Private, CPU-only llama.cpp service for the agent's existing generation frames."""

import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

from mrl_runtime.model import inspect_model

BINARY = Path(sys.prefix) / "share" / "mrl-llama-b9000" / "llama-server"


class Local(http.client.HTTPConnection):
    """The private server has no TCP listener."""

    def __init__(self, path: Path):
        super().__init__("localhost", timeout=60)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def _request(path: Path, route: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    with contextlib.closing(Local(path)) as conn:
        conn.request(
            "GET" if body is None else "POST",
            route,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError("The model could not accept this request.")
        raw = reply.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("Model response too large.")
        return json.loads(raw)


@contextlib.contextmanager
def running(
    model: Path, work: Path, channel: socket.socket | None = None
) -> Iterator[tuple[Path, str | None]]:
    """Wait for health and reap the server on startup failure, disconnect or stop."""
    if model.is_symlink() or not model.is_file() or model.suffix != ".gguf":
        raise ValueError("Choose a single GGUF file.")
    info = inspect_model(model)
    if info.format != "gguf" or info.kind != "inference_only" or not info.tensors:
        raise ValueError("Choose a GGUF model with weights.")
    path = work / "l.sock"
    args = [
        sys.executable,
        "-I",
        str(BINARY.with_name("supervise.py")),
        str(BINARY),
        "-m",
        str(model.resolve()),
        "--host",
        str(path),
        "--offline",
        "--no-webui",
        "--no-context-shift",
        "--parallel",
        "1",
        "--threads",
        "1",
        "--ctx-size",
        str(min(info.context_length or 2048, 8192)),
        "--n-gpu-layers",
        "0",
        "--device",
        "none",
    ]
    with subprocess.Popen(
        args,
        cwd=work,
        env={"HOME": work, "LD_LIBRARY_PATH": str(BINARY.parent)},
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            until = time.monotonic() + 60
            while True:
                if process.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError("llama.cpp did not become ready.")
                try:
                    if _request(path, "/health").get("status") == "ok":
                        break
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                time.sleep(0.05)
            if channel is not None:
                # Wake a blocked request reader even when the agent sends no more messages.
                def monitor(control: socket.socket) -> None:
                    process.wait()
                    with contextlib.suppress(OSError):
                        control.shutdown(socket.SHUT_RDWR)

                threading.Thread(target=monitor, args=(channel,), daemon=True).start()
            yield path, info.chat_template_sha256
        finally:
            if process.stdin:
                process.stdin.close()
            process.wait()


def generate(path: Path, request: dict[str, Any]) -> tuple[str, int, int]:
    """Forward only text and bounded sampling options to the local server."""
    limit = request["max_tokens"]
    temp = request["temperature"]
    top = request["top_p"]
    if (
        type(limit) is not int
        or not 1 <= limit <= 1024
        or not (temp == 0 or 0.0001 <= temp <= 2)
        or not 0.0001 <= top <= 1
    ):
        raise ValueError("Check sampling settings.")
    body = {"max_tokens": limit, "temperature": temp, "top_p": top, "stream": False}
    chat = request["prompt"] is None
    if chat:
        messages = request["messages"]
        if not messages or any(
            m["role"] not in ("system", "user", "assistant") or not isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError("Send text messages only.")
        body["messages"] = [{"role": m["role"], "content": m["content"]} for m in messages]
    else:
        if not isinstance(request["prompt"], str) or not request["prompt"]:
            raise ValueError("Send a text prompt.")
        body["prompt"] = request["prompt"]
    if len(json.dumps(body).encode()) > 262144:
        raise ValueError("Prompt too long.")
    reply = _request(path, "/v1/chat/completions" if chat else "/v1/completions", body)
    choice = reply["choices"][0]
    text = choice["message"]["content"] if chat else choice["text"]
    usage = reply["usage"]
    if (
        not isinstance(text, str)
        or "\0" in text
        or len(text.encode()) > 262144
        or usage["completion_tokens"] > limit
    ):
        raise ValueError("Invalid model output.")
    return text, usage["prompt_tokens"], usage["completion_tokens"]


def respond(
    model: Path, requests: TextIO, output: TextIO, work: Path, channel: socket.socket
) -> None:
    """Serve a single authenticated P45 session until the control socket closes."""

    def send(**data: Any) -> None:
        print(json.dumps(data, ensure_ascii=False), file=output, flush=True)

    with running(model, work, channel) as (path, digest):
        send(ready=True, template=digest, nonce=os.environ.pop("MRL_SERVICE_NONCE", ""))
        for line in requests:
            try:
                text, prompt, count = generate(path, json.loads(line))
            except (ValueError, KeyError, TypeError, IndexError):
                send(error="Generation failed. Check the prompt and sampling settings.")
                continue
            for pos in range(0, len(text), 8192):
                send(text=text[pos : pos + 8192])
            send(prompt_tokens=prompt, completion_tokens=count)


def serve() -> None:
    """Connect to the local agent using its standard engine, parent and socket arguments."""
    if len(sys.argv) != 4 or sys.argv[1] != "llama_cpp" or not os.getenv("MRL_SERVICE_NONCE"):
        raise ValueError("Start this service through the agent.")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.connect(sys.argv[3])
        with (
            channel.makefile("r", encoding="utf-8") as requests,
            channel.makefile("w", encoding="utf-8") as output,
        ):
            respond(Path.cwd() / "model" / "model.gguf", requests, output, Path.home(), channel)


if __name__ == "__main__":
    serve()
