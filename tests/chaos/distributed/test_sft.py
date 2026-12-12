"""Two real mrl-worker processes on loopback, with the worker-protocol test agent."""

# pyright: reportMissingImports=false

import asyncio
import hashlib
import json
import logging
import os
import shutil
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("mrl_adapter_trl")
from transformers import AutoModelForCausalLM

from mrl_adapter_trl.launch import DistributedSft, environment
from mrl_runtime._generated.mrl.worker.v1 import worker_control_pb2 as pb
from mrl_runtime.adapter import Allocation, JobContext, ResolvedConfig
from mrl_runtime.builtin.engine import discover_tasks
from mrl_runtime.builtin.tasks import TaskContext
from mrl_runtime.checkpoint.sharded import materialize, seal
from mrl_runtime.checkpoint.sharded.consolidate import CONSOLIDATE
from mrl_runtime.testkit.agent import AgentScript, FakeAgent

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


class Member(FakeAgent):
    def __init__(self, script, rank, port, epoch):
        super().__init__(script, use_uds=False)
        self.rank = rank
        self.port = port
        self.epoch = epoch

    def _prepare_msg(self):
        msg = super()._prepare_msg()
        msg.prepare.allocation.CopyFrom(
            pb.Allocation(
                world_size=2,
                node_rank=self.rank,
                role_endpoints={
                    "master_addr": "127.0.0.1",
                    "master_port": str(self.port),
                    "fencing_epoch": str(self.epoch),
                },
            )
        )
        return msg


async def train(root: Path, resume=None, *, kill=False, mismatch=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    spec = {
        "algorithm": "sft",
        "run_id": "run_00000000000000000000000001",
        "base_model_sha256": "a" * 64,
        "common": {"seed": 71, "parallelism": "ddp", "update": {"strategy": "full"}},
        "engine": {
            "max_steps": 20 if kill else 2,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_length": 64,
            "save_steps": 20 if kill else 1,
            "logging_steps": 1,
            "samples_every": 0,
        },
    }
    paths = {
        "model": str(FIXTURES / "models/.cache/tiny-llama"),
        "train": str(FIXTURES / "datasets/sft.messages.v1.jsonl"),
    }
    if resume:
        paths["resume_from"] = str(resume)
        spec["resume_from_checkpoint_id"] = resume.name
    agents = []
    workers = []
    try:
        for rank in range(2):
            staging = root / str(rank)
            staging.mkdir(parents=True)
            agent = Member(
                AgentScript(spec, staging, paths, auto_start=False),
                rank,
                port,
                1 + rank if mismatch == "epoch" else 1,
            )
            agents.append(agent)
            await agent.start()
            workers.append(
                await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "mrl_runtime.harness.main",
                    "--engine",
                    "trl-distributed",
                    "--attempt-id",
                    f"att_{1 + rank if mismatch == 'attempt' else 1:026}",
                    "--socket",
                    agent.target,
                    "--no-capture",
                    *([] if rank == 0 else ["--secondary"]),
                    cwd=staging,
                    env={
                        **os.environ,
                        "MRL_WORKER_NONCE": "distributed-test",
                        "OMP_NUM_THREADS": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                        "HF_HUB_OFFLINE": "1",
                    },
                )
            )
        for agent in agents:
            ready = await agent.wait_for(lambda m: m.HasField("prepared"), timeout=60)
            assert ready.prepared.ok, ready
        assert all(not agent.of("progress") for agent in agents)
        for agent in agents:
            await agent.send(pb.AgentMessage(start=pb.Start()))
        if kill:
            await agents[0].wait_for(lambda m: m.HasField("progress"), timeout=45)
            workers[1].kill()
        codes = await asyncio.gather(*(p.wait() for p in workers))
        if mismatch:
            assert all(codes)
            assert not any(a.commits or a.of("metrics") for a in agents)
            return {}
        if kill:
            assert all(codes)
            assert agents[0].exit_report.kind == pb.EXIT_KIND_FAILED
            assert not agents[0].commits
            return {}
        assert codes == [0, 0], [a.exit_report for a in agents]
        assert not agents[1].commits
        assert not agents[1].of("metrics")
        assert agents[0].exit_report.final_step == 2
        assert agents[0].exit_report.final_metrics["train/loss"] > 0
        return {
            step: folder
            for state, step, folder in agents[0].commits.values()
            if state == pb.COMMIT_STATE_COMMITTED
        }
    finally:
        for proc in workers:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
        for agent in agents:
            await agent.close()


def test_peer_lost_during_training_fails_the_attempt(tmp_path):
    asyncio.run(asyncio.wait_for(train(tmp_path / "failed", kill=True), 95))


def test_workers_resume_and_consolidate(tmp_path):
    tasks, problems = discover_tasks()
    assert not problems
    assert tasks["consolidate"] is CONSOLIDATE
    first = asyncio.run(asyncio.wait_for(train(tmp_path / "first"), 125))
    assert set(first) == {1, 2}
    # Older Trainer versions wrote their own config instead of copying the original.
    config = first[1] / "config.json"
    legacy = json.loads(config.read_text())
    for key in ("attention_bias", "mlp_bias", "hidden_act", "head_dim", "rope_parameters"):
        legacy.pop(key, None)
    legacy.update(
        use_cache=False,
        pretraining_tp=1,
        transformers_version="5.5.0",
        dtype="float32",
        torch_dtype="float32",
    )
    data = json.dumps(legacy).encode()
    config.write_bytes(data)
    manifest = first[1] / "shards.json"
    doc = json.loads(manifest.read_text())
    doc["files"]["config.json"] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest.write_text(json.dumps(doc))
    second = asyncio.run(asyncio.wait_for(train(tmp_path / "resume", first[1]), 125))
    assert set(second) == {2}
    for root in (first[1], first[2], second[2]):
        out = tmp_path / "legacy" if root == first[1] else root.parent / "outputs"
        ctx = TaskContext({}, {"checkpoint": root}, out, lambda: False)
        assert not CONSOLIDATE.validate(ctx.inputs, ctx.staged_paths)
        assert list(CONSOLIDATE.run(ctx))
        model = AutoModelForCausalLM.from_pretrained(out / "model", local_files_only=True)
        assert model.config.model_type == "llama"
    assert (first[2].parent / "outputs/model/model.safetensors").read_bytes() == (
        second[2].parent / "outputs/model/model.safetensors"
    ).read_bytes()
    with pytest.raises(ValueError, match="original"):
        materialize(first[1], tmp_path / "changed", resume=(3, "ddp"))
    rng = first[1] / "rng_state_1.pth"
    saved = rng.rename(first[1] / "saved")
    for broken in ("missing", "symlink"):
        if broken == "symlink":
            rng.symlink_to(saved)
        with pytest.raises(ValueError, match="unsafe"):
            materialize(first[1], tmp_path / broken, resume=(2, "ddp"))
        assert not (tmp_path / broken).exists()
    rng.unlink()
    saved.rename(rng)
    shard = first[1] / "model-00002-of-00002.safetensors"
    shard.write_bytes(bytes(shard.stat().st_size))
    with pytest.raises(ValueError, match="hash"):
        materialize(first[1], tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_link_options_reject_process_injection_and_invalid_ranks():
    route = {
        "master_addr": "127.0.0.1",
        "master_port": "29500",
        "interface": "lo,eth0",
        "fencing_epoch": "1",
    }
    with pytest.raises(ValueError, match="interface"):
        environment(Allocation((0,), 2, 0, route), "ddp")
    with pytest.raises(ValueError, match="rank"):
        environment(Allocation((), 2, 2, route), "ddp")
    with pytest.raises(ValueError, match="NVIDIA"):
        environment(Allocation((), 2, 0, route), "fsdp")
    route["interface"] = socket.if_nameindex()[0][1]
    env = environment(Allocation((0,), 2, 1, route), "fsdp")
    assert env["NCCL_SOCKET_IFNAME"] == "=" + route["interface"]
    assert env["ACCELERATE_USE_FSDP"] == "true"
    assert env["NCCL_IB_DISABLE"] == "1"


@pytest.mark.parametrize("field", ["epoch", "attempt"])
def test_mismatched_groups_cannot_train_together(tmp_path, field):
    asyncio.run(asyncio.wait_for(train(tmp_path, mismatch=field), 90))


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_mixed_precision_state_is_verified_before_seal_and_resume(tmp_path, strategy):
    root = tmp_path / "save"
    root.mkdir()
    shutil.copyfile(
        FIXTURES / "models/.cache/tiny-llama/model.safetensors", root / "model.safetensors"
    )
    (root / "config.json").write_text('{"model_type":"llama"}')
    (root / "trainer_state.json").write_text('{"global_step":5}')
    for name in ["rng_state_0.pth", "rng_state_1.pth", "scheduler.pt", "scaler.pt"]:
        (root / name).write_bytes(b"trainer state")
    if strategy == "fsdp":
        (root / "pytorch_model_fsdp.bin").write_bytes(b"fsdp")
        (root / "optimizer.bin").write_bytes(b"optimizer")
    else:
        (root / "optimizer.pt").write_bytes(b"optimizer")
    for expected in [False, True]:
        mismatch = tmp_path / str(expected)
        shutil.copytree(root, mismatch)
        if expected:
            (mismatch / "scaler.pt").unlink()
        with pytest.raises(ValueError, match="precision"):
            seal(mismatch, 2, 5, strategy, fp16=expected)
        assert not (mismatch / "shards.json").exists()
    wrong = tmp_path / "wrong"
    shutil.copytree(root, wrong)
    seal(root, 2, 5, strategy, fp16=True)
    out = tmp_path / "resume"
    materialize(root, out, resume=(2, strategy))
    assert (out / "scaler.pt").read_bytes() == b"trainer state"
    with pytest.raises(ValueError, match="step"):
        seal(wrong, 2, 6, strategy, fp16=True)
    assert not (wrong / "shards.json").exists()
    descriptor = root / "shards.json"
    original = descriptor.read_bytes()
    for name in ("model.safetensors.index.json", "optimizer.pt"):
        changed = json.loads(original)
        changed["files"][name]["extra"] = 1
        descriptor.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="descriptor"):
            materialize(root, tmp_path / "extra")
    descriptor.write_bytes(original)
    route = {
        "master_addr": "127.0.0.1",
        "master_port": "29500",
        "interface": socket.if_nameindex()[0][1],
        "fencing_epoch": "1",
    }
    ctx = JobContext(
        run_id="run",
        role_id="trainer",
        primary=True,
        staged_paths={},
        staging_dir=tmp_path,
        work_dir=tmp_path,
        dry_run=False,
        smoke_steps=0,
        reward_socket="",
        logger=logging.getLogger(__name__),
        config=ResolvedConfig(
            "sft",
            {"parallelism": strategy, "precision": "fp32", "update": {"strategy": "full"}},
            {"max_steps": 6},
            {},
            {},
        ),
        allocation=Allocation((0,), 2, 0, route),
        attempt_id="attempt",
        resume_from=root,
        scratch_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="precision"):
        DistributedSft().prepare(ctx)
    assert not (tmp_path / "trainer-resume").exists()
    (root / "scaler.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="hash"):
        materialize(root, tmp_path / "bad", resume=(2, strategy))
    doc = json.loads((root / "shards.json").read_text())
    del doc["files"]["scaler.pt"]
    (root / "shards.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="incomplete"):
        materialize(root, tmp_path / "missing", resume=(2, strategy))
