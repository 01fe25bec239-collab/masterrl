"""A real P39 client and P14 worker with an in-memory provider transport."""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from mrl_rewards.exec.server import serve
from mrl_rewards.scorers import service
from mrl_runtime.builtin import reward_preview
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.providers import ProviderClient, ProviderSpec
from mrl_runtime.rewards_client import RewardClient, Sample


def exercise_preview(root, policy, version, sock, nonce):
    """Use the actual built-in worker for tests and stored-answer previews."""
    sample = {"prompt": "Say A", "completion": "A"}
    dataset = root / "preview.jsonl"
    dataset.write_text(json.dumps(sample) + "\n", encoding="utf-8")
    reward = {"version_id": version, "policy": policy, "managed_socket": str(sock)}
    inputs = {"reward": reward, "mode": "test", "cases": [{"sample": sample}]}
    ctx = TaskContext(
        inputs=inputs,
        staged_paths={"dataset": dataset},
        output_dir=root / "reports",
        cancelled=lambda: False,
    )
    with patch.dict(os.environ, MRL_WORKER_NONCE=nonce):
        list(reward_preview._run(ctx))
        cases = json.loads((ctx.output_dir / reward_preview.REPORT).read_bytes())["cases"]
        assert cases[0]["repeatable"]
        assert set(cases[0]["statuses"].values()) == {"OK"}
        inputs["mode"] = "preview"
        list(reward_preview._run(ctx))
        row = json.loads((ctx.output_dir / reward_preview.ROWS).read_bytes())
        assert row["total"] == cases[0]["total"]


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
            exercise_preview(tmp_path, doc, "v", sock, "nonce")
        finally:
            client.close()
            server.stop(0).wait()
            svc.close()
