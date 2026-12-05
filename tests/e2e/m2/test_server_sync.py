"""Exercise the vLLM verification calls against a CPU-only rollout role."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

pytest.importorskip("mrl_adapter_trl")

from mrl_adapter_trl.rl import peer as rollout
from mrl_adapter_trl.rl.peer import StaleRolloutError, VllmPeer, server_url
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.rl import PolicySync, SyncTimeoutError


@pytest.mark.parametrize("fault", ["stale_weights", "http_disconnect", "native_error"])
def test_server_retries_transfer_and_verification_failures(fault):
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
                assert body.keys() == {"new_version"}
                if fault == "http_disconnect" and state["transfers"] == 1:
                    self.close_connection = True
                    return
                state["label"] = body["new_version"]
                self.response({"new_version": state["label"]})
            elif self.path == "/v1/completions":
                assert body["prompt"] == [10, 11]
                self.response(
                    {
                        "id": f"cmpl-{body['request_id']}",
                        "choices": [{"logprobs": {"token_logprobs": [None, state["weight"], -2]}}],
                    }
                )
            else:
                self.send_error(404)

    def transfer():
        state["transfers"] += 1
        if state["transfers"] == 1:
            if fault == "native_error":
                raise Exception("Request failed: 503")
            if fault == "stale_weights":
                return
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
            assert [
                e.message.policy_version
                for e in events
                if e.message.state == pb.POLICY_VERSION_STATE_ABORTED
            ] == [1]
            assert calls[-5:] == [
                "/update_weight_version",
                "/weight_info",
                "/v1/completions",
                "/weight_info",
                "/weight_info",
            ]
        finally:
            server.shutdown()
            thread.join()


def test_native_transfer_timeout_fails_without_starting_an_overlapping_retry(monkeypatch):
    monkeypatch.setattr(rollout, "NATIVE_TIMEOUT_S", 0.05)
    release = threading.Event()
    transfers = []

    def stall():
        transfers.append(True)
        release.wait(3)

    trainer = SimpleNamespace(vllm_generation=SimpleNamespace(sync_weights=stall))
    sync = PolicySync("test", 1, 0, (events := []).append)
    try:
        with pytest.raises(SyncTimeoutError, match="transferring weights"):
            sync.synchronize(VllmPeer(trainer, "http://127.0.0.1"), 1, "fp", [10, 11], [-1])
    finally:
        release.set()
    assert transfers == [True]
    assert events[-1].message.state == pb.POLICY_VERSION_STATE_ABORTED
    assert sync.active is None


def test_server_correlation_rejects_replayed_generation_under_the_same_server_label():
    replies = []

    def post(_url, *, json):
        replies.append(json)
        return {"id": f"cmpl-{replies[0]['request_id']}"}

    client = SimpleNamespace(_post=post)
    generation = SimpleNamespace(vllm_client=client, generation_kwargs={})
    rollout_peer = VllmPeer(SimpleNamespace(vllm_generation=generation), "http://127.0.0.1")

    def generate():
        return client._post("/v1/completions", json=generation.generation_kwargs)

    rollout_peer.generate(generate, seed=64)
    with pytest.raises(StaleRolloutError, match="different completion request"):
        rollout_peer.generate(generate, seed=128)
    assert [request["seed"] for request in replies] == [64, 128]
    assert len({request["request_id"] for request in replies}) == 2
    assert generation.generation_kwargs == {}
    assert client._post is post


def test_colocated_samples_with_distinct_repeatable_seeds():
    def native(_prompts, *, sampling_params):
        return [params.seed for params in sampling_params]

    llm = SimpleNamespace(generate=native)
    trainer = SimpleNamespace(vllm_generation=SimpleNamespace(llm=llm))
    rollout_peer = VllmPeer(trainer, None)

    def generate():
        return llm.generate([[10, 11]] * 3, sampling_params=SimpleNamespace(seed=None))

    assert rollout_peer.generate(generate, seed=128) == [128, 129, 130]
    assert rollout_peer.generate(generate, seed=128) == [128, 129, 130]
    assert llm.generate is native


def test_server_trainer_times_out_when_the_peer_never_joins(monkeypatch):
    from trl.generation.vllm_client import VLLMClient  # pyright: ignore[reportMissingImports]  # noqa: PLC0415

    monkeypatch.setattr(rollout, "NATIVE_TIMEOUT_S", 0.05)
    started = threading.Event()
    release = threading.Event()

    def never_joins(_client, device=0):
        assert device == "cuda:0"
        started.set()
        release.wait(3)

    monkeypatch.setattr(VLLMClient, "init_communicator", never_joins)
    try:
        with pytest.raises(SyncTimeoutError, match="joining the rollout"):
            rollout.start_server_trainer(
                lambda: VLLMClient.init_communicator(None, device="cuda:0")
            )
        assert started.is_set()
        assert VLLMClient.init_communicator is never_joins
    finally:
        release.set()
