"""Exercise the vLLM verification calls against a CPU-only rollout role."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

pytest.importorskip("mrl_adapter_trl")

from mrl_adapter_trl.rl.peer import VllmPeer, server_url
from mrl_runtime.rl import PolicySync


def test_server_readback_and_probe_survive_a_stale_weight_load():
    state = {"label": "", "weight": -9.0, "transfers": 0}
    calls = []

    class RolloutHandler(BaseHTTPRequestHandler):
        def response(self, doc):
            payload = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            assert self.path == "/weight_info"
            calls.append(self.path)
            self.response({"weight_version": state["label"]})

        def do_POST(self):
            calls.append(self.path)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/update_weight_version":
                state["label"] = body["weight_version"]
                self.response({})
            elif self.path == "/v1/completions":
                assert body["prompt"] == [10, 11]
                self.response(
                    {"choices": [{"logprobs": {"token_logprobs": [None, state["weight"], -2]}}]}
                )
            else:
                self.send_error(404)

    def transfer():
        state["transfers"] += 1
        # The receiver accepts the first label but keeps its old weights.
        if state["transfers"] == 2:
            state["weight"] = -1.0

    with ThreadingHTTPServer(("127.0.0.1", 0), RolloutHandler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            trainer = SimpleNamespace(vllm_generation=SimpleNamespace(sync_weights=transfer))
            peer = VllmPeer(trainer, server_url(f"127.0.0.1:{server.server_port}"))
            events = []
            sync = PolicySync("test", 1, 0, events.append)
            assert sync.synchronize(peer, 1, "fp", [10, 11], [-1.0]) == 2
            assert peer.label() == "test:2"
            assert calls == ["/update_weight_version", "/weight_info", "/v1/completions"] * 2 + [
                "/weight_info"
            ]
        finally:
            server.shutdown()
            thread.join()
