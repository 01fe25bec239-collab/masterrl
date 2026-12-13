"""M3 on the tiny offline fixture. Run with the locked TRL interpreter."""

# pyright: reportMissingImports=false

import asyncio
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

if not os.environ.get("MRL_M3_FEEDBACK"):
    pytest.importorskip("mrl_adapter_trl")
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer, RewardConfig, RewardTrainer

from mrl_adapter_trl.common import Device
from mrl_adapter_trl.preference.config import Settings
from mrl_adapter_trl.preference.data import _check_tokens, columns, tokenizer_for
from mrl_adapter_trl.rl.rewards import Rewards
from mrl_rewards.scorers.seqcls import SequenceClassifier, digest
from mrl_rewards.types import JSONValue, RewardSample
from mrl_runtime.adapter import load_engine, resolve_engine
from mrl_runtime.adapter.events import Samples
from mrl_runtime.metrics import SampleEmitter
from mrl_runtime.redact import Redactor
from mrl_runtime.rewards_client import RewardClient, Sample
from mrl_runtime.rl import PolicySync
from mrl_runtime.testkit.agent import AgentScript
from mrl_runtime.testkit.runner import job_spec, run_in_process

from .test_judge import exercise_preview
from .test_managed_training import check_presets

BASE = Path(__file__).resolve().parents[2] / "fixtures/models/.cache/tiny-llama"
VERSION = "rwdv_" + "0" * 26
MODEL = "mv_" + "1" * 26


def worker(script):
    manifest = resolve_engine("trl")
    with (
        patch("mrl_adapter_trl.preference.detect_device", return_value=Device("cpu", "CPU", False)),
        patch("mrl_adapter_trl.sft.detect_device", return_value=Device("cpu", "CPU", False)),
    ):
        result = asyncio.run(run_in_process(load_engine(manifest), manifest, script))
    assert result.exit_code == 0, (result.prepared, result.exit_report)
    return result


def fit(root, train, method):
    job = root / method
    job.mkdir()
    spec = job_spec(
        method,
        {
            "max_steps": 8,
            "max_length": 64,
            "learning_rate": 0.0005,
            "per_device_train_batch_size": 4,
        },
        common={"seed": 11, "update": {"strategy": "full"}},
    )
    result = worker(AgentScript(spec, job, {"model": str(BASE), "train": str(train)}))
    _, step, checkpoint = result.committed()[-1]
    assert step == 8
    assert result.series("pref/rewards/margins")
    out = root / (method + "-export")
    out.mkdir()
    export = job_spec(method, {}, job_kind="EXPORT", export={"format": "merged-safetensors"})
    worker(AgentScript(export, out, {"checkpoint": str(checkpoint), "model": str(BASE)}))
    return out / "outputs"


def policy(sha):
    return {
        "apiVersion": "mrl.dev/reward/v1",
        "kind": "RewardPolicy",
        "metadata": {"name": "quality", "signal": "scalar.sequence"},
        "spec": {
            "components": [
                {
                    "id": "quality",
                    "use": "builtin/learned_rm@1",
                    "weight": 1,
                    "params": {"model_version_id": MODEL, "manifest_sha256": sha},
                }
            ],
            "aggregation": {"method": "weighted_sum", "where": "platform"},
            "failure": {
                "on_timeout": {"action": "fail_batch"},
                "on_error": {"action": "fail_batch"},
                "max_failure_rate": 0.05,
            },
            "tests": "tests.yaml",
        },
    }


@contextmanager
def scorer(folder, model, *, crash=False):
    sha = digest(model / "artifact-manifest.json")
    (folder / "policy.json").write_text(json.dumps(policy(sha)), encoding="utf-8")
    sock = folder / "m3.sock"
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mrl_rewards.scorers",
            "--bundle",
            str(folder),
            "--model",
            str(model),
            "--manifest-sha256",
            sha,
            "--model-version",
            MODEL,
            "--reward-version-id",
            VERSION,
            "--supervised",
            "--listen",
            "unix:" + str(sock),
        ],
        stdin=subprocess.PIPE,
    ) as process:
        try:
            assert process.stdin is not None
            process.stdin.write(b'{"nonce":"test-nonce"}\n')
            process.stdin.flush()
            end = time.monotonic() + 90
            while not sock.exists():
                assert process.poll() is None
                assert time.monotonic() < end
                time.sleep(0.05)
            client = RewardClient(
                str(sock), nonce="test-nonce", reward_version_id=VERSION, attempt_id="m3"
            )
            try:
                assert client.describe().components[0].component_ref == "builtin/learned_rm@1"
                if crash:
                    exercise_preview(folder, policy(sha), VERSION, sock, "test-nonce")
                yield client
            finally:
                client.close()
        finally:
            if crash:
                process.kill()
            else:
                assert process.stdin is not None
                process.stdin.close()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
            finally:
                sock.unlink(missing_ok=True)


def reward_values(client, prompts, answers):
    items = [Sample(p, a) for p, a in zip(prompts, answers, strict=True)]
    values = [s.value for s in client.score(items)]
    assert all(isinstance(x, float) for x in values)
    return torch.tensor(values)


def probabilities(model, tokenizer, prompts, ids):
    with torch.inference_mode():
        inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
        logits = model.eval()(**inputs).logits[:, -1, ids]
        return logits.float().softmax(-1)[:, 0].cpu()


def prompt(i):
    return f"Request {i:04}: Reply with the first letter of the alphabet. Answer:"


def write_evaluation(base, held, final):
    if destination := os.environ.get("MRL_M3_RESULT"):
        result = Path(destination)
        base.save_pretrained(result)
        predictions = [
            {
                "task": "letters",
                "sample_id": str(i),
                "position": i,
                "input": text,
                "reference": "A",
                "prediction": "A" if p > 0.5 else "B",
                "scores": {"exact_match": float(p > 0.5)},
            }
            for i, (text, p) in enumerate(zip(held, final.tolist(), strict=True))
        ]
        (result / "samples.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in predictions), encoding="utf-8"
        )


def check_preprocessing(root, rm):
    """Compare the same pair through the offline RewardTrainer and online scorer."""
    pin = digest(rm / "artifact-manifest.json")
    scorer = SequenceClassifier(rm, pin)
    tokenizer = tokenizer_for(rm)
    template = (
        "{{ bos_token }}{% for m in messages %}{{ m['role'] + ': ' + m['content'] }}"
        "{% if m['role']=='assistant' %}{{ eos_token + '\n' }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    tokenizer.chat_template = scorer.tokenizer.chat_template = template
    chat: JSONValue = [{"role": "user", "content": "Say A"}]
    row = columns({"prompt": chat, "chosen": "A", "rejected": "B"}, "reward_model", tokenizer)
    _check_tokens(row, tokenizer, "reward_model", Settings(max_length=128), 1)
    data = Dataset.from_list([row])
    cfg = RewardConfig(
        output_dir=str(root / "offline"),
        use_cpu=True,
        bf16=False,
        report_to="none",
        max_length=128,
        per_device_eval_batch_size=1,
    )
    trainer = RewardTrainer(
        model=scorer.model,
        args=cfg,
        processing_class=tokenizer,
        train_dataset=data,
        eval_dataset=data,
    )
    batch = next(iter(trainer.get_eval_dataloader()))
    with torch.inference_mode():
        expected = trainer.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits[:, 0]
    answers = [
        RewardSample(
            answer, "g", "rollout template:", answer, 1, "stop", episode={"mrl_messages": chat}
        )
        for answer in ["A", "B"]
    ]
    torch.testing.assert_close(torch.tensor(scorer(answers)), expected)
    with pytest.raises(ValueError, match="context"):
        scorer([RewardSample("x", "g", "A " * 3000, "B", 1, "stop")])


def feedback_data(tmp_path):
    train = tmp_path / "preferences.jsonl"
    rows = [{"prompt": prompt(i), "chosen": "A", "rejected": "B"} for i in range(32)]
    if export := os.environ.get("MRL_M3_FEEDBACK"):
        data = [json.loads(line) for line in Path(export).read_text(encoding="utf-8").splitlines()]
        actual = [{k: row[k] for k in ("prompt", "chosen", "rejected")} for row in data]
        assert sorted(actual, key=lambda row: row["prompt"]) == rows
        rows = actual
    train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return train, rows


@pytest.mark.skipif(os.name == "nt", reason="RewardClient uses Unix sockets")
def test_m3(tmp_path):
    if not (BASE / "model.safetensors").is_file():
        pytest.fail("Build tiny-llama with tools/fixtures/make_fixtures.py first.")
    torch.set_num_threads(1)
    set_seed(11)
    train, rows = feedback_data(tmp_path)
    held = [prompt(i) for i in range(1000, 1016)]
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in ["A", "B"]]
    base = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True)
    before = probabilities(base, tok, held, ids)
    dpo = fit(tmp_path, train, "dpo")
    tuned = AutoModelForCausalLM.from_pretrained(dpo, local_files_only=True)
    after = probabilities(tuned, tok, held, ids)
    assert after.mean() > before.mean()
    del tuned
    gc.collect()
    rm = fit(tmp_path, train, "reward_model")
    check_preprocessing(tmp_path, rm)
    with tempfile.TemporaryDirectory() as tmp:
        with scorer(Path(tmp), rm, crash=True) as client:
            first = reward_values(client, held, ["A"] * len(held))
        with scorer(Path(tmp), rm) as client:
            a = reward_values(client, held, ["A"] * len(held))
            b = reward_values(client, held, ["B"] * len(held))
            torch.testing.assert_close(first, a)
            accuracy = (a > b).float().mean().item()
            assert accuracy > 0.5

            events = []
            sync = PolicySync("m3", 1, None, events.append)
            sync.active = 1
            rewards = Rewards(client, sync, 4, 1, events.append)
            rewards.allow_samples = True
            rewards.eos_token_ids = set(
                tok.encode("A", add_special_tokens=False)
                + tok.encode("B", add_special_tokens=False)
            )

            # Binary action space. The model samples its own answers at every update.
            cfg = GRPOConfig(
                output_dir=str(tmp_path / "grpo"),
                use_cpu=True,
                bf16=False,
                max_steps=6,
                per_device_train_batch_size=8,
                num_generations=4,
                max_completion_length=1,
                learning_rate=0.0001,
                beta=0.04,
                seed=17,
                save_strategy="no",
                report_to="none",
                disable_tqdm=True,
                generation_kwargs={"suppress_tokens": [i for i in range(len(tok)) if i not in ids]},
            )
            trainer = GRPOTrainer(
                model=base,
                args=cfg,
                processing_class=tok,
                reward_funcs=rewards.score,
                train_dataset=Dataset.from_dict(
                    {"prompt": [r["prompt"] for r in rows], "reference": ["A"] * len(rows)}
                ),
            )
            trainer.train()
            final = probabilities(base, tok, held, ids)
            score_before = (before * a + (1 - before) * b).mean().item()
            score_after = (final * a + (1 - final) * b).mean().item()
            # Independent exact-answer gate on unseen requests, without the scorer.
            exact_before = (before > 0.5).float().mean().item()
            exact_after = (final > 0.5).float().mean().item()
            print(
                json.dumps(
                    {
                        "dpo_before": before.mean().item(),
                        "dpo_after": after.mean().item(),
                        "accuracy": accuracy,
                        "rm_before": score_before,
                        "rm_after": score_after,
                        "exact_before": exact_before,
                        "exact_after": exact_after,
                    }
                )
            )
            assert score_after > score_before
            assert exact_after >= exact_before
            assert exact_after >= 0.75

            write_evaluation(base, held, final)
            write_rounds(events)
            check_presets(
                tmp_path / "offline",
                client,
                Path(tmp) / "m3.sock",
                policy(digest(rm / "artifact-manifest.json")),
                BASE,
            )


def write_rounds(events):
    batches = [
        e
        for e in events
        if isinstance(e, Samples)
        and any(
            len({s.completion for s in e.items if s.group_id == g.group_id}) > 1 for g in e.items
        )
    ]
    assert len(batches) >= 2
    assert batches[0].step < batches[1].step
    if destination := os.environ.get("MRL_M3_RESULT"):
        root = Path(destination)
        emitter = SampleEmitter(root, Redactor([]), 1_000_000)
        for i, batch in enumerate(batches[:2]):
            (root / f"round-{i}.pb").write_bytes(emitter.batch(batch).SerializeToString())
