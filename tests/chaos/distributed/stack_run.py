"""Two independent agents on one host. Exercise the real SFT submission and control paths."""

import json
import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e2e" / "m1"))
from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]
from stack import BIN, Stack, db_id, free_port, fresh_work, log  # pyright: ignore[reportMissingImports]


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


def link(stack: Stack, peer: Stack, project: str) -> None:
    # The physical Link Doctor runs between machines. Record the two local agents'
    # loopback route in the same format in this stack's disposable database.
    iface = "lo0" if sys.platform == "darwin" else "lo"
    stack.sql(
        """INSERT INTO link_checks(id,org_id,project_id,node_a,node_b,address,port,state,
                    job_a,side_a,side_b,result,created_by,finished_at)
            SELECT gen_random_uuid(),p.org_id,:'project',:'a',:'b','127.0.0.1',:'port','DONE',j.id,
                   :'listener'::jsonb,:'dialer'::jsonb,'{"ready":true,"method":"tcp"}','test',now()
            FROM compute_pools p CROSS JOIN jobs j
            WHERE p.id=:'pool' AND j.project_id=:'project' LIMIT 1""",
        project=db_id(project),
        pool=db_id(stack.pool),
        a=db_id(stack.node_id),
        b=db_id(peer.node_id),
        port=free_port(),
        listener=json.dumps(
            {
                "role": "listen",
                "connected": True,
                "peer": "127.0.0.1",
                "local_ip": "127.0.0.1",
                "interface": iface,
            }
        ),
        dialer=json.dumps({"role": "connect", "connected": True, "interface": iface}),
    )


def verify(stack: Stack, peer: Stack, run: str, step: int) -> str:
    row = stack.wait_run(run, {"COMPLETED"}, 300)
    final = stack.api("GET", f"/checkpoints/{row['final_checkpoint_id']}")
    assert final["state"] == "COMMITTED", final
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


def main() -> None:
    stack = Stack(work=fresh_work("p44"), db_name=f"mrl_p44_{uuid.uuid4().hex[:8]}")
    peer = Stack(
        work=stack.work / "peer",
        db_name=stack.db_name,
        api_port=stack.api_port,
        secret=stack.secret,
    )
    try:
        stack.up({"trl"})
        project, model, dataset = Run(stack).seed()
        join(stack, peer)
        link(stack, peer, project)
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
        assert checked["ok"], checked.get("issues")
        path = f"/projects/{project}/runs"
        run = stack.api("POST", path, sub, key=str(uuid.uuid4()))["id"]
        log(f"submitted {run}")
        final = verify(stack, peer, run, 2)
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
