"""Two independent agents on one host. Exercise the real SFT submission and control paths."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e2e" / "m1"))
from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]
from safetensors.numpy import load_file, save_file
from stack import BIN, Stack, db_id, fresh_work, log  # pyright: ignore[reportMissingImports]


class IndexedStack(Stack):
    """Seed the normal tiny model with one projection outside the model-* naming pattern."""

    def cli_env(self) -> dict[str, str]:
        env = super().cli_env()
        target = self.work / "export" / "indexed-llama"
        if not target.exists():
            shutil.copytree(env["MRL_SEED_MODEL_DIR"], target)
            model = load_file(target / "model.safetensors")
            size = sum(tensor.nbytes for tensor in model.values())
            projection = "model.layers.0.self_attn.q_proj.weight"
            other = {projection: model.pop(projection)}
            save_file(model, target / "model-a.safetensors", metadata={"format": "pt"})
            save_file(other, target / "part-b.safetensors", metadata={"format": "pt"})
            mapping = dict.fromkeys(model, "model-a.safetensors")
            mapping[projection] = "part-b.safetensors"
            (target / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": size}, "weight_map": mapping})
            )
            (target / "model.safetensors").unlink()
        env["MRL_SEED_MODEL_DIR"] = str(target)
        return env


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
            """SELECT g.released_at IS NOT NULL AND g.effective_precision='fp32'
              AND (SELECT count(*) FROM agent_commands WHERE attempt_id=g.attempt_id
                  AND kind='StartAttempt' AND state='COMPLETED' AND result->>'accepted'='true')=2
              AND (SELECT count(*) FROM scheduler_attempt_reports WHERE attempt_id=g.attempt_id
                  AND NOT prepared AND prepared_session IS NULL AND trainer_completed)=2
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


def check_consolidation(stack: Stack, run: str, final: str) -> None:
    path = f"/checkpoints/{final}:consolidate"
    # A legacy proof can be invalidated while a conversion is already queued.
    stack.sql(
        """CREATE TABLE saved_proof AS SELECT id,hf_resume_files FROM checkpoints WHERE id=:'id';
           CREATE FUNCTION invalidate_proof() RETURNS trigger LANGUAGE plpgsql AS $$
           BEGIN UPDATE checkpoints SET hf_resume_files='{}'
                 WHERE id IN (SELECT id FROM saved_proof);
           RETURN NEW; END $$;
           CREATE TRIGGER clear_proof AFTER INSERT ON builtin_jobs FOR EACH ROW
           WHEN (NEW.task='consolidate') EXECUTE FUNCTION invalidate_proof();""",
        id=db_id(final),
    )
    old = stack.api("POST", path, key=str(uuid.uuid4()))["id"]

    def finished():
        job = stack.api("GET", f"/jobs/{old}")
        return job["state"] if job["state"] in ("FAILED", "COMPLETED") else None

    outcome = stack.wait(finished, 180, "conversion with a revoked proof")
    rejected, _ = stack.call("POST", path, key=str(uuid.uuid4()))
    stack.sql(
        """DROP TRIGGER clear_proof ON builtin_jobs;
           UPDATE checkpoints c SET hf_resume_files=s.hf_resume_files FROM saved_proof s
           WHERE c.id=s.id;"""
    )
    assert (outcome, rejected) == ("FAILED", 409), (outcome, rejected)
    # An older attempt with unknown precision can supply weights, never training state.
    update = """UPDATE trainer_gangs SET effective_precision={}
                WHERE attempt_id=(SELECT attempt_id FROM checkpoints WHERE id=:'id');"""
    stack.sql(
        update.format("NULL") + "UPDATE checkpoints SET hf_resume_files=NULL WHERE id=:'id'",
        id=db_id(final),
    )
    stack.wait(
        lambda: (
            stack.sql(
                "SELECT 'shards.json'=ANY(hf_resume_files) FROM checkpoints WHERE id=:'id'",
                id=db_id(final),
            )
            == "t"
        ),
        45,
        "verified model with unknown training precision",
    )
    rejected, error = stack.call(
        "POST", f"/runs/{run}:branch", {"checkpoint_id": final}, key=str(uuid.uuid4())
    )
    assert rejected == 422, (rejected, error)
    assert "precision" in str(error).lower(), error
    conversion = stack.api("POST", path, key=str(uuid.uuid4()))
    stack.wait_job(conversion["id"], 180)
    stack.sql(update.format("'fp32'"), id=db_id(final))


def check_optimizer_cleanup(stack: Stack, peer: Stack, final: str) -> None:
    path = f"/checkpoints/{final}:consolidate"
    stack.stop_agent()
    peer.stop_agent()
    pending = stack.api("POST", path, key=str(uuid.uuid4()))["id"]
    # The first ordinary cleanup pass after restart strips this unreferenced final save.
    stack.stop_core()
    stack.start_core()
    stack.wait(
        lambda: (
            stack.sql("SELECT kind FROM checkpoints WHERE id=:'id'", id=db_id(final))
            == "weights_only"
        ),
        90,
        "default optimizer cleanup",
    )
    stack.start_agent()
    peer.start_agent()
    status, result = stack.call("POST", path, key=str(uuid.uuid4()))

    def finished():
        job = stack.api("GET", f"/jobs/{pending}")
        return job["state"] if job["state"] in ("FAILED", "COMPLETED") else None

    outcome = stack.wait(finished, 180, "conversion queued before cleanup")
    assert (status, outcome) == (202, "COMPLETED"), (status, outcome)
    assert result["id"] == pending
    # A stripped legacy checkpoint must prove its remaining files again after upgrade.
    stack.sql("UPDATE checkpoints SET hf_resume_files='{}' WHERE id=:'id'", id=db_id(final))
    assert stack.call("POST", path, key=str(uuid.uuid4()))[0] == 409
    stack.sql("UPDATE checkpoints SET hf_resume_files=NULL WHERE id=:'id'", id=db_id(final))
    stack.wait(
        lambda: (
            stack.sql(
                "SELECT 'shards.json'=ANY(hf_resume_files) FROM checkpoints WHERE id=:'id'",
                id=db_id(final),
            )
            == "t"
        ),
        45,
        "rechecked model proof without optimizer",
    )
    assert stack.api("POST", path, key=str(uuid.uuid4()))["id"] == pending
    log("consolidation survived optimizer cleanup and proof rechecking")


def reconnect_prepared(stack: Stack, path: str, sub: dict) -> str:
    # Keep the start transaction from committing until the TCP connection drops.
    stack.sql(
        "ALTER TABLE agent_commands ADD CONSTRAINT hold_start CHECK (kind<>'StartAttempt')"
        " NOT VALID;"
    )
    run = stack.api("POST", path, sub, key=str(uuid.uuid4()))["id"]
    query = """SELECT count(*) FROM scheduler_attempt_reports s JOIN compute_nodes n
               ON n.id=s.node_id JOIN trainer_gangs g ON g.attempt_id=s.attempt_id
               WHERE g.released_at IS NULL AND n.session_holder IS NOT NULL
                 AND s.prepared AND s.prepared_session=n.session_epoch"""
    stack.wait(lambda: stack.sql(query) == "2", 180, "both trainers prepared")
    stack.sql("CREATE TABLE first_sessions AS SELECT id, session_epoch FROM compute_nodes;")
    assert stack.grpc_link is not None
    stack.grpc_link.drop(2)
    query += " AND n.session_epoch > (SELECT session_epoch FROM first_sessions WHERE id=n.id)"
    stack.wait(lambda: stack.sql(query) == "2", 40, "fresh PREPARED after CONTROL reconnect")
    stack.sql("ALTER TABLE agent_commands DROP CONSTRAINT hold_start;")
    return run


def main() -> None:
    stack = IndexedStack(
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
        run = reconnect_prepared(stack, path, sub)
        final = verify(stack, peer, run, 2)
        check_consolidation(stack, run, final)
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
        resumed = verify(stack, peer, child["id"], 3)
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
        check_optimizer_cleanup(stack, peer, resumed)
    finally:
        peer.stop_agent()
        stack.down()


if __name__ == "__main__":
    main()
