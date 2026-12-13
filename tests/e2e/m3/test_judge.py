"""A real P39 client and P14 worker with an in-memory provider transport."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from mrl_rewards.exec.server import serve
from mrl_rewards.scorers import service
from mrl_runtime.providers import ProviderClient, ProviderSpec
from mrl_runtime.rewards_client import RewardClient, Sample


@pytest.mark.skipif(os.name == "nt", reason="RewardClient uses Unix sockets")
def test_provider_judge(tmp_path):
    provider = "prv_" + "1" * 26
    spec = ProviderSpec.from_input(
        {
            "id": provider,
            "kind": "openai_compatible",
            "model": "tiny",
            "base_url": "https://mock.invalid/v1",
            "limits": {"cache": False},
        }
    )
    calls = []

    def respond(url, headers, body, **kwargs):
        calls.append(body["messages"])
        return {"choices": [{"message": {"content": "[1,0]"}}]}

    judge = ProviderClient(spec, transport=respond)
    doc = {
        "apiVersion": "mrl.dev/reward/v1",
        "kind": "RewardPolicy",
        "metadata": {"name": "review", "signal": "scalar.sequence"},
        "spec": {
            "components": [
                {
                    "id": "review",
                    "use": "judge/ai_judge@1",
                    "weight": 1,
                    "params": {
                        "provider_id": provider,
                        "criteria": [
                            {"description": "Accurate", "weight": 3},
                            {"description": "Concise", "weight": 1},
                        ],
                    },
                }
            ],
            "aggregation": {"method": "weighted_sum", "where": "platform"},
            "failure": {
                "on_timeout": {"action": "mask"},
                "on_error": {"action": "mask"},
                "max_failure_rate": 0.05,
            },
            "tests": "tests.yaml",
        },
    }
    (tmp_path / "policy.json").write_text(json.dumps(doc), encoding="utf-8")
    svc = service(tmp_path, "v", "nonce", models={}, judges={provider: judge})
    with tempfile.TemporaryDirectory() as folder:
        sock = str(Path(folder) / "judge.sock")
        server, _ = serve(svc, "unix:" + sock)
        client = RewardClient(sock, nonce="nonce", reward_version_id="v", attempt_id="m3")
        try:
            assert client.score([Sample("1+1?", "The answer is 2.")])[0].value == 0.75
            assert len(calls) == 1
            system, user = calls[0]
            assert "Accurate" in system["content"]
            assert json.loads(user["content"])["answer"] == "The answer is 2."
        finally:
            client.close()
            server.stop(0).wait()
            svc.close()
