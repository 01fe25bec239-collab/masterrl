"""A rejected generation must never end a shared service."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[3] / "crates/mrl-agent/src/serving/inference.py"


def test_request_errors_are_terminal_only_for_their_request():
    spec = importlib.util.spec_from_file_location("inference", SOURCE)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = SimpleNamespace(encode=lambda text: [text], chat_template=None)

    def generate(ids, _request, emit):
        if ids[0] == "bad":
            raise RuntimeError("model failed")
        if ids[0] == "overflow":
            for _ in range(5):
                emit("x" * 60000)
        else:
            emit(ids[0])
        return 1

    output = io.StringIO()
    requests = [
        {"prompt": prompt, "temperature": t, "top_p": 1, "max_tokens": 1}
        for prompt, t in [
            ("bad", 0),
            ("tiny", 1e-50),
            ("\0", 0),
            ("x" * 65537, 0),
            ("overflow", 0),
            ("ok", 0),
        ]
    ]
    module.respond(tokenizer, generate, 2048, map(json.dumps, requests), output)
    ready, *frames = [json.loads(line) for line in output.getvalue().splitlines()]
    assert ready["ready"]
    assert len(frames) == 11
    assert all("error" in frame for frame in frames[:4])
    assert "error" in frames[8]
    assert frames[9]["text"] == "ok"
    assert frames[10]["completion_tokens"] == 1
