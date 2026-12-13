"""Run the managed presets through the complete CPU worker protocol."""

import asyncio
import json
import os
from unittest.mock import Mock, patch

import pytest

if not os.environ.get("MRL_M3_FEEDBACK"):
    pytest.importorskip("mrl_adapter_trl")

from mrl_adapter_trl.common import Device
from mrl_adapter_trl.preference.data import columns
from mrl_adapter_trl.preference.training import reward_function
from mrl_rewards.scorers.seqcls import SequenceClassifier
from mrl_runtime.adapter import load_engine, resolve_engine
from mrl_runtime.builtin import reward_preview
from mrl_runtime.harness.worker import Harness, HarnessOptions
from mrl_runtime.testkit.agent import AgentScript, FakeAgent
from mrl_runtime.testkit.runner import job_spec


def check_presets(root, client, sock, doc, base):
    data = root / "train.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"Say A {i}", "reference": "A"}) + "\n" for i in range(8))
    )
    manifest = resolve_engine("trl")
    reward = {
        "version_id": client.version,
        "exec_sha256": client.describe().content_sha256,
        "policy": doc,
    }
    for name in ("grpo", "rloo"):
        entry = next(a for a in manifest.raw["spec"]["algorithms"] if a["id"] == name)
        preset = next(
            p["patch"] for p in entry["config"]["presets"] if p["id"] == name + "-learned-rm"
        )
        spec = job_spec(
            name,
            {**preset["engine"], "max_steps": 1, "max_completion_length": 3},
            common={**preset["common"], "seed": 5},
            reward=reward,
            policy_version_base=0,
            allow_reward_samples=name == "grpo",
        )
        path = root / name
        path.mkdir()
        script = AgentScript(spec, path, {"model": str(base), "train": str(data)})
        asyncio.run(attempt(script, sock, manifest))
    for kind in ["builtin/learned_rm@1", "judge/ai_judge@1"]:
        component = doc["spec"]["components"][0]
        component["use"] = kind
        if kind == "judge/ai_judge@1":
            component["params"] = {
                "provider_id": "prv_" + "1" * 26,
                "criteria": [{"description": "Clear", "weight": 1}],
            }
        spec["managed_reward_probe"] = True
        script = AgentScript(spec, path, {"model": str(base), "train": str(data)}, dry_run=True)
        asyncio.run(attempt(script, None, manifest))


async def attempt(script, sock, manifest):
    class Agent(FakeAgent):
        def _prepare_msg(self):
            msg = super()._prepare_msg()
            msg.prepare.reward_socket = str(sock) if sock else ""
            return msg

    agent = Agent(script)
    await agent.start()
    try:
        opts = HarnessOptions(
            attempt_id="att_" + script.job_spec["algorithm"],
            nonce="test-nonce",
            exit_ack_timeout_s=5,
        )
        with (
            patch.dict(os.environ, {"MRL_WORKER_NONCE": "test-nonce"}),
            patch("mrl_adapter_trl.rl.detect_device", return_value=Device("cpu", "CPU", False)),
        ):
            harness = Harness(load_engine(manifest), manifest, agent.target, opts)
            assert await asyncio.wait_for(harness.run(), 90) == 0, agent.exit_report
            if not script.dry_run:
                assert agent.exit_report is not None
                assert agent.exit_report.final_step == 1
                assert bool(agent.of("samples")) == script.job_spec["allow_reward_samples"]
    finally:
        await agent.close()


@pytest.mark.parametrize("mode", ["stored", "generate"])
def test_preview_preserves_messages(tmp_path, mode):
    chat = [{"role": "system", "content": "Rule"}, {"role": "user", "content": "Question"}]
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"prompt": chat, "completion": "A"}))
    with patch.object(reward_preview, "Generator") as generator:
        generator.return_value.return_value = [("A", 1, "stop")]
        (sample,) = reward_preview._preview_samples(
            {"preview": {"completions": mode}}, {"dataset": data, "model": tmp_path}
        )
    assert_rm_template(sample, chat)


def test_online_dpo_preserves_messages():
    chat = [{"role": "user", "content": "Question"}]
    actor = Mock(chat_template="actor")
    actor.apply_chat_template.return_value = "actor text"
    row = columns({"prompt": chat}, "online_dpo", actor)
    client = Mock()
    client.score.return_value = []
    rank = reward_function(client, {2})
    rank(
        ["actor text"] * 2,
        ["A", "B"],
        [[2], [2]],
        Mock(global_step=1),
        reference=[None, None],
        verifier_tests=[None, None],
        mrl_messages=[row.get("mrl_messages")] * 2,
    )
    for sample in client.score.call_args.args[0]:
        assert_rm_template(sample, chat)


def assert_rm_template(sample, chat):
    assert sample.episode == {"mrl_messages": chat}
    scorer = object.__new__(SequenceClassifier)
    scorer.tokenizer = Mock(bos_token=None, eos_token="</s>")
    scorer.tokenizer.apply_chat_template.side_effect = ["RM: ", "RM: " + sample.completion]
    assert scorer._text(sample) == "RM: " + sample.completion + "</s>"
    assert scorer.tokenizer.apply_chat_template.call_args_list[0].args[0] == chat
