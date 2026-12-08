"""CPU rollout worker and peer for the isolated real-stack M2 test."""

# pyright: reportMissingImports=false

import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

from mrl_adapter_trl.rl import TrlEngine
from mrl_adapter_trl.rl.peer import score_model
from mrl_runtime.adapter import PreparedJob


def publish(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def consume(path):
    value = torch.load(path, weights_only=True)
    path.unlink()
    return value


class ProcessRollout:
    def __init__(self, trainer, directory):
        self.model = trainer.model
        self.directory = directory
        self.model.generate = self.generate

    def call(self, method, payload=None):
        publish(self.directory / "request.pt", (method, payload))
        reply = self.directory / "reply.pt"
        deadline = time.monotonic() + 30
        while not reply.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"The CPU rollout did not answer {method}.")
            time.sleep(0.01)
        return consume(reply)

    def transfer(self, label):
        self.call("transfer", (label, self.model.state_dict()))

    def label(self):
        return self.call("label")

    def score(self, tokens):
        return self.call("score", list(tokens))

    def generate(self, *, generation_config, **inputs):
        return self.call("generate", (generation_config.to_dict(), inputs))


def serve(model, directory, *, cancel, stale_once):
    label = ""
    request = directory / "request.pt"
    print("M2 rollout started", flush=True)
    while not cancel.is_set():
        if not request.exists():
            cancel.wait(0.01)
            continue
        method, payload = consume(request)
        result = None
        if method == "transfer":
            label, weights = payload
            model.load_state_dict(weights)
        elif method == "label":
            result = "" if stale_once else label
            stale_once = False
        elif method == "score":
            result = score_model(model, payload)
        elif method == "generate":
            settings, inputs = payload
            with torch.inference_mode():
                result = model.generate(**inputs, generation_config=GenerationConfig(**settings))
        else:
            raise ValueError(f"Unknown CPU rollout operation: {method}")
        publish(directory / "reply.pt", result)


def install():
    """Use the real worker harness for both roles, substituting only the rollout backend."""
    original_prepare, original_run = TrlEngine.prepare, TrlEngine.run

    def prepare(self, ctx):
        self.m2_directory = Path(ctx.staging_dir) / "m2-peer"
        self.m2_directory.mkdir(exist_ok=True)
        if os.environ["MRL_ROLE_ID"] != "rollout":
            return original_prepare(self, ctx)
        self.m2_model = AutoModelForCausalLM.from_pretrained(
            ctx.staged_paths["model"], trust_remote_code=False
        ).eval()
        print("M2 rollout prepared", flush=True)
        return PreparedJob({}, 1)

    def run(self, ctx):
        if os.environ["MRL_ROLE_ID"] == "rollout":
            serve(
                self.m2_model,
                self.m2_directory,
                cancel=self.cancel_requested,
                stale_once=ctx.resume_from is not None,
            )
        else:
            yield from original_run(self, ctx)

    def peer(self, trainer, use_vllm, url):
        assert not use_vllm
        assert url is None
        return ProcessRollout(trainer, self.m2_directory)

    TrlEngine.prepare = prepare
    TrlEngine.run = run
    TrlEngine._peer = peer
