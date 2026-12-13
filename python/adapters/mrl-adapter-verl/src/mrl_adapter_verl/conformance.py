"""Shared CPU testkit entry point with a real local reward service and tiny Llama."""

import json
import os
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mrl_rewards.exec.testkit import start_local
from mrl_runtime.adapter import from_document
from mrl_runtime.data.adapter import ShardWriter, write_manifest
from mrl_runtime.errors import FIELD_INVALID
from mrl_runtime.testkit.conformance import ConformanceProfile

from . import manifest as production
from .cluster import session_dir
from .engine import VerlEngine

MODEL = Path(__file__).resolve().parents[5] / "tests/fixtures/models/.cache/tiny-llama"
VERSION = "rwdv_00000000000000000000000001"


def stage(root):
    writer = ShardWriter(root)
    writer.add({"prompt": "Repeat: marble needle"})
    write_manifest(root, "rl.prompt.v1", writer.close())
    return {"model": MODEL, "dataset_0": root}


def settings(cfg, digest, resume=None):
    raw = {**cfg.raw, "reward": {"version_id": VERSION, "exec_sha256": digest}}
    if resume:
        state = json.loads((resume / "trainer_state.json").read_text(encoding="utf-8"))
        parent = state["policy_version"]
        raw.update(parent_policy_version=parent, policy_version_base=parent + 1)
    return replace(cfg, raw=raw)


class ConformanceEngine(VerlEngine):
    def validate(self, req):
        with tempfile.TemporaryDirectory() as root:
            return super().validate(
                replace(req, staged_paths=stage(Path(root)), config=settings(req.config, "0" * 64))
            )

    def prepare(self, ctx):
        self.resources = ExitStack()
        root = Path(self.resources.enter_context(session_dir(ctx.scratch_dir)))
        bundle = root / "bundle"
        bundle.mkdir()
        doc = {
            "apiVersion": "mrl.dev/reward/v1",
            "kind": "RewardPolicy",
            "metadata": {"name": "letters", "signal": "scalar.sequence"},
            "spec": {
                "components": [
                    {
                        "id": "letters",
                        "use": "builtin/text.regex@1",
                        "params": {"pattern": "[ae]"},
                        "weight": 1.0,
                    }
                ],
                "aggregation": {"method": "weighted_sum", "where": "platform"},
                "failure": {
                    "on_timeout": {"action": "mask"},
                    "on_error": {"action": "mask"},
                    "max_failure_rate": 1.0,
                },
                "tests": "tests.yaml",
            },
        }
        (bundle / "policy.json").write_text(json.dumps(doc), encoding="utf-8")
        socket = str(root / "score.sock")
        nonce = os.environ.get("MRL_WORKER_NONCE", "testkit")
        server = start_local(
            bundle,
            address=f"unix:{socket}",
            nonce=nonce,
            reward_version_id=VERSION,
            allow_user_code=False,
        )
        self.resources.callback(server.close)
        self.fixture = replace(
            ctx,
            config=settings(ctx.config, server.bundle.content_sha256, ctx.resume_from),
            staged_paths=stage(root),
            reward_socket=socket,
        )
        with patch.dict(os.environ, MRL_WORKER_NONCE=nonce):
            return super().prepare(self.fixture)

    def run(self, ctx):
        return super().run(self.fixture)

    def cleanup(self, ctx):
        try:
            super().cleanup(ctx)
        finally:
            if hasattr(self, "resources"):
                self.resources.close()


def manifest():
    doc = json.loads(json.dumps(production().raw))
    doc["spec"]["adapter"]["entrypoint"] = "mrl_adapter_verl.conformance:ConformanceEngine"
    # TC6 checks concrete names. This fixture always pins the letters component.
    for method in doc["spec"]["algorithms"]:
        for metric in method["metrics"]:
            metric["name"] = metric["name"].replace("<id>", "letters")
    return from_document(doc)


def profile(method):
    base = {"learning_rate": 0.005, "max_completion_length": 2, "num_generations": 12}
    return ConformanceProfile(
        manifest=manifest(),
        engine_ref="verl-conformance",
        algorithm=method,
        good={**base, "max_steps": 16},
        slow={**base, "max_steps": 12, "checkpoint_every": 1},
        bad={"max_steps": 0},
        bad_code=FIELD_INVALID,
        objective=("rl/reward/mean", "up"),
    )
