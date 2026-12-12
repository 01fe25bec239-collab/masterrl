"""Two independent agents on one host. Exercise the real SFT submission and control paths."""

import json
import os
import signal
import socket
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e2e" / "m1"))
from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]
from stack import BIN, Stack, db_id, fresh_work, log  # pyright: ignore[reportMissingImports]


def join(stack: Stack, peer: Stack) -> None:
    peer.work.mkdir()
    peer.pool = stack.pool
    token = stack.api("POST", f"/pools/{stack.pool}/enrollment-tokens", {})["token"]
    subprocess.run(
        [
            str(BIN / "mrl-agent"),
            "--config",
            str(peer.write_agent_config()),
            "enroll",
            "--force",
            "--server",
            f"127.0.0.1:{stack.grpc_port}",
            "--token",
            token,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    peer.start_agent()

    def online():
        nodes = stack.api("GET", f"/pools/{stack.pool}/nodes")["items"]
        return next(
            (n["id"] for n in nodes if n["id"] != stack.node_id and n["status"] == "ONLINE"), None
        )

    peer.node_id = stack.wait(online, 90, "second agent")


def link_port() -> int:
    # Link Doctor listens on three consecutive ports outside the outbound ephemeral range.
    for port in range(24500, 25000, 3):
        try:
            with socket.socket() as main, socket.socket() as first, socket.socket() as second:
                for i, sock in enumerate((main, first, second)):
                    sock.bind(("0.0.0.0", port + i))
                return port
        except OSError:
            continue
    raise RuntimeError("Link Doctor needs three free adjacent ports.")


def link(stack: Stack, peer: Stack) -> None:
    check = stack.api(
        "POST",
        "/machines/link-checks",
        {"node_a": stack.node_id, "node_b": peer.node_id, "address": "127.0.0.1"},
    )

    def done():
        result = stack.api("GET", f"/machines/link-checks/{check['id']}")
        return result if result["state"] != "RUNNING" else None

    measured = stack.wait(done, 180, "Link Doctor to measure loopback")
    assert measured["result"]["ready"], measured
    log("Link Doctor passed on loopback")


def verify(stack: Stack, peer: Stack, run: str, step: int) -> str:
    row = stack.wait_run(run, {"COMPLETED"}, 300)
    final = stack.api("GET", f"/checkpoints/{row['final_checkpoint_id']}")
    assert final["state"] == "COMMITTED", final
    assert (
        stack.sql(
            """SELECT hf_resume_files @> ARRAY['shards.json','rng_state_1.pth',
               'model-00001-of-00002.safetensors','model-00002-of-00002.safetensors']
             FROM checkpoints WHERE id=:'checkpoint'""",
            checkpoint=db_id(final["id"]),
        )
        == "t"
    )
    assert final["is_final"], final
    assert final["step"] == step, final
    (attempt,) = stack.api("GET", f"/runs/{run}/attempts")["items"]
    assert attempt["state"] == "EXITED_OK", attempt
    assert (
        stack.sql(
            """SELECT g.released_at IS NOT NULL
              AND (SELECT count(*) FROM agent_commands WHERE attempt_id=g.attempt_id
                  AND kind='StartAttempt' AND state='COMPLETED' AND result->>'accepted'='true')=2
              AND (SELECT count(*) FROM scheduler_attempt_reports WHERE attempt_id=g.attempt_id
                  AND prepared AND trainer_completed)=2
              AND (SELECT count(*) FROM resource_reservations WHERE attempt_id=g.attempt_id
                  AND state='RELEASED')=2
           FROM trainer_gangs g WHERE attempt_id=:'attempt'""",
            attempt=db_id(attempt["id"]),
        )
        == "t"
    )
    for rank, agent in enumerate((stack, peer)):
        folder = agent.work / "agent-state" / "jobs" / attempt["id"]
        record = json.loads((folder / "attempt.json").read_text())
        assert record["prepared"] == record["started"] == ["trainer"]
        assert record["spec"]["engine"] == "trl-distributed"
        assert record["spec"]["placement"]["node_rank"] == rank
        assert bool(record["checkpoints"]) == (rank == 0)
        if rank == 0:
            assert any("shards.json" in str(value) for value in record["checkpoints"].values())
    log(f"two ranks finished {run} at step {step}, checkpoint {final['id']}")
    return final["id"]


def verify_pause(stack: Stack, path: str, sub: dict) -> None:
    paused = stack.api("POST", path, sub, key=str(uuid.uuid4()))["id"]
    stack.wait_run(paused, {"RUNNING"}, 180)
    stack.wait(lambda: Run(stack).losses(paused), 120, "first training step")
    manual = stack.api("POST", f"/runs/{paused}:checkpoint", key=str(uuid.uuid4()))
    assert manual["outcome"] == "committed", manual
    stack.api("POST", f"/runs/{paused}:pause", key=str(uuid.uuid4()))
    row = stack.wait_run(paused, {"PAUSED"}, 180)
    assert row["latest_committed_checkpoint_id"] != manual["checkpoint_id"]
    saved = stack.api("GET", f"/checkpoints/{row['latest_committed_checkpoint_id']}")
    assert saved["state"] == "COMMITTED", saved
    assert 0 < saved["step"] < 1000, saved
    (attempt,) = stack.api("GET", f"/runs/{paused}/attempts")["items"]
    assert (
        stack.sql(
            """SELECT count(*) FROM agent_commands c JOIN attempt_placements p
             USING (attempt_id, node_id) WHERE c.attempt_id=:'attempt'
             AND c.kind IN ('CheckpointAttempt','PauseAttempt') AND p.node_rank<>0""",
            attempt=db_id(attempt["id"]),
        )
        == "0"
    )
    stack.wait(
        lambda: (
            stack.sql(
                "SELECT count(*) FROM resource_reservations "
                "WHERE attempt_id=:'attempt' AND state='RELEASED'",
                attempt=db_id(attempt["id"]),
            )
            == "2"
        ),
        90,
        "paused agents to release their holds",
    )
    log("rank zero saved and paused the gang")


def main() -> None:
    stack = Stack(
        own_storage=True, work=fresh_work("p44"), db_name=f"mrl_p44_{uuid.uuid4().hex[:8]}"
    )
    peer = Stack(
        work=stack.work / "peer",
        db_name=stack.db_name,
        api_port=stack.api_port,
        secret=stack.secret,
    )
    try:
        stack.extra_env["MRL_MACHINES__LINK_CHECK_PORT"] = str(link_port())
        stack.up({"trl"})
        project, model, dataset = Run(stack).seed()
        join(stack, peer)
        sub = submission(model, dataset)
        sub["name"] = "p44-ddp"
        sub["config"] = {
            "preset": "sft-full",
            "common": {"seed": 71, "parallelism": "ddp", "update": {"strategy": "full"}},
            "engine": {
                "max_steps": 2,
                "max_length": 128,
                "save_steps": 1,
                "logging_steps": 1,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "samples_every": 0,
            },
        }
        sub["resources"]["roles"][0].update(
            replicas=2, node_ids=[stack.node_id, peer.node_id], cpu_millis=1000, mem_bytes=3 << 30
        )
        sub["retry"] = {
            "budgets": {"NODE_LOST": 0, "INFRA_TRANSIENT": 0, "ENGINE_ERROR": 0, "HARNESS_ERROR": 0}
        }
        checked = stack.api("POST", f"/projects/{project}/runs:validate", sub)
        assert not checked["ok"], checked
        assert "Link Doctor" in str(checked["issues"]), checked["issues"]
        link(stack, peer)
        path = f"/projects/{project}/runs"
        run = stack.api("POST", path, sub, key=str(uuid.uuid4()))["id"]
        log(f"submitted {run}")
        final = verify(stack, peer, run, 2)
        conversion = stack.api("POST", f"/checkpoints/{final}:consolidate", key=str(uuid.uuid4()))
        stack.wait_job(conversion["id"], 180)
        child = stack.api(
            "POST",
            f"/runs/{run}:branch",
            {
                "checkpoint_id": final,
                "config_patch": {"engine": {"max_steps": 3}},
            },
            key=str(uuid.uuid4()),
        )
        assert child["parent_checkpoint_id"] == final
        verify(stack, peer, child["id"], 3)
        assert [n for n, _ in Run(stack).losses(child["id"])] == [3]

        sub["config"]["engine"].update(max_steps=1000, save_steps=500)
        verify_pause(stack, path, sub)
        sub["name"] = "p44-rank-failure"
        failed = stack.api("POST", path, sub, key=str(uuid.uuid4()))["id"]
        stack.wait_run(failed, {"RUNNING"}, 180)
        (attempt,) = stack.api("GET", f"/runs/{failed}/attempts")["items"]
        folder = peer.work / "agent-state" / "jobs" / attempt["id"]
        record = json.loads((folder / "attempt.json").read_text())
        assert record["spec"]["placement"]["node_rank"] == 1
        pid = record["workers"][0]["identity"]["pid"]
        command = subprocess.check_output(
            ["ps", "-ww", "-p", str(pid), "-o", "command="], text=True
        )
        assert attempt["id"] in command
        assert "--secondary" in command
        os.kill(pid, signal.SIGKILL)
        stack.wait_run(failed, {"FAILED"}, 180)
        (ended,) = stack.api("GET", f"/runs/{failed}/attempts")["items"]
        assert ended["id"] == attempt["id"], ended
        assert ended["state"] in {"LOST", "EXITED_ERROR"}, ended
        stack.wait(
            lambda: (
                stack.sql(
                    "SELECT count(*) FROM resource_reservations "
                    "WHERE attempt_id=:'attempt' AND state='RELEASED'",
                    attempt=db_id(ended["id"]),
                )
                == "2"
            ),
            90,
            "both agents to release the failed attempt",
        )
        log("rank 1 failed, whole attempt stopped")
    finally:
        peer.stop_agent()
        stack.down()


if __name__ == "__main__":
    main()
