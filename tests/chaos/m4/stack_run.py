"""Two real CPU agents, P44 placement and a pinned HF rollout over Ray."""

import json
import os
import re
import runpy
import shutil
import signal
import socket
import subprocess
import uuid
from contextlib import suppress
from pathlib import Path

TESTS = Path(__file__).resolve().parents[2]
sft = runpy.run_path(str(TESTS / "chaos/distributed/stack_run.py"))
rl = runpy.run_path(str(TESTS / "e2e/m2/stack_run.py"))
Stack, Run, db_id, log = (sft[k] for k in ("Stack", "Run", "db_id", "log"))


def request(nodes, model, dataset, reward, method):
    body = sft["submission"](model, dataset)
    body.update(
        name=f"p47-{method}",
        algorithm_id=method,
        reward_version_id=reward,
        config={
            "common": {
                "engine": "verl",
                "parallelism": "ddp",
                "seed": 47,
                "update": {"strategy": "full"},
            },
            "engine": {"max_steps": 1, "num_generations": 2, "max_completion_length": 4},
            "rollout": {"mode": "hf"},
        },
        retry={
            "budgets": {"NODE_LOST": 0, "INFRA_TRANSIENT": 0, "ENGINE_ERROR": 0, "HARNESS_ERROR": 0}
        },
    )
    body["resources"]["roles"][0].update(replicas=2, node_ids=nodes)
    return body


def records(stack, peer, attempt):
    for rank, agent in enumerate((stack, peer)):
        path = agent.work / "agent-state" / "jobs" / attempt / "attempt.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        spec = row["spec"]
        assert spec["engine"] == "verl"
        assert spec["placement"]["node_rank"] == rank
        assert spec["placement"]["world_size"] == 2
        assert "ray_token" not in json.dumps(spec).lower()
        yield row


def released(stack, peer, attempt):
    stack.wait(
        lambda: (
            stack.sql(
                """SELECT count(*) FROM resource_reservations
            WHERE attempt_id=:'attempt' AND state='RELEASED'""",
                attempt=db_id(attempt),
            )
            == "2"
        ),
        180,
        "both reservations released",
    )
    head, _ = records(stack, peer, attempt)
    endpoints = head["spec"]["placement"]["role_endpoints"]

    def stopped():
        with socket.socket() as sock:
            if sock.connect_ex((endpoints["master_addr"], int(endpoints["master_port"]))) == 0:
                return False
        processes = subprocess.check_output(["ps", "-axww", "-o", "command="], text=True)
        return not any(
            str(stack.work) in line
            and any(
                part in line
                for part in ("raylet", "gcs_server", "ray/dashboard", "ray/_private", attempt)
            )
            for line in processes.splitlines()
        )

    stack.wait(stopped, 60, "the attempt and its Ray processes to stop")


def first_exit(stack, peer, run, rank):
    """Delay one agent's CONTROL lane until the other exit is durable."""
    stack.wait_run(run, {"RUNNING"}, 240)
    (attempt,) = stack.api("GET", f"/runs/{run}/attempts")["items"]
    agent = (peer, stack)[rank].agent
    os.kill(agent.pid, signal.SIGSTOP)
    try:
        stack.wait(
            lambda: (
                stack.sql(
                    """SELECT p.node_rank FROM scheduler_attempt_reports s
                JOIN attempt_placements p USING(attempt_id,node_id)
                WHERE s.attempt_id=:'attempt' AND trainer_completed""",
                    attempt=db_id(attempt["id"]),
                )
                == str(rank)
            ),
            50,
            f"rank {rank} to finish first",
            every=0.2,
        )
    finally:
        os.kill(agent.pid, signal.SIGCONT)
    log(f"{run} rank {rank} finished first")


def kill_after_commit(stack, peer, run):
    """Freeze the writer after staging so the agent can finish the upload."""
    stack.wait_run(run, {"RUNNING"}, 240)
    (attempt,) = stack.api("GET", f"/runs/{run}/attempts")["items"]
    attempt_id = attempt["id"]

    def staged():
        head, _ = records(stack, peer, attempt_id)
        if any(c["is_final"] and c["commit_requested"] for c in head["checkpoints"].values()):
            return head
        return None

    head = stack.wait(staged, 120, "final checkpoint request", every=0.02)
    (worker,) = [w for w in head["workers"] if w["primary"]]
    pid = worker["identity"]["pid"]
    assert attempt_id in subprocess.check_output(
        ["ps", "-p", str(pid), "-o", "command="], text=True
    )
    os.kill(pid, signal.SIGSTOP)
    try:
        saved = stack.wait(
            lambda: stack.sql(
                """SELECT id FROM checkpoints WHERE attempt_id=:'attempt'
                AND is_final AND state='COMMITTED'""",
                attempt=db_id(attempt_id),
            ),
            45,
            "the writer's final commit",
            every=0.2,
        )
    except BaseException:
        os.kill(pid, signal.SIGCONT)
        raise
    os.kill(pid, signal.SIGKILL)
    log(f"{run} killed writer after commit {saved}")
    return saved


def verify(stack, peer, run, step, recovered=None):
    row = stack.wait_run(run, {"COMPLETED"}, 360)
    checkpoint = stack.api("GET", f"/checkpoints/{row['final_checkpoint_id']}")
    assert checkpoint["state"] == "COMMITTED"
    assert checkpoint["step"] == step
    assert checkpoint["is_final"]
    attempts = stack.api("GET", f"/runs/{run}/attempts")["items"]
    (attempt,) = [a for a in attempts if a["state"] == "EXITED_OK"]
    assert attempt["last_step"] == step
    if recovered:
        assert len(attempts) == 2
        assert str(db_id(checkpoint["id"])) != recovered
        assert (
            stack.sql(
                """SELECT a.resume_from_checkpoint_id=:'parent'
            AND a.id=c.attempt_id AND a.last_step=c.global_step
            FROM job_attempts a JOIN checkpoints c ON c.id=:'child'
            WHERE a.id=:'attempt'""",
                parent=recovered,
                child=db_id(checkpoint["id"]),
                attempt=db_id(attempt["id"]),
            )
            == "t"
        )
        assert [step for step, _ in Run(stack).losses(run)] == [1]
        previous = next(a for a in attempts if a["state"] != "EXITED_OK")
        released(stack, peer, previous["id"])
    else:
        assert len(attempts) == 1
    assert (
        stack.sql(
            """SELECT g.released_at IS NOT NULL AND g.ray_token IS NULL
        AND c.hf_resume_files @> ARRAY['shards.json','rng_state_1.pth','optimizer.pt']
        AND (SELECT count(*) FROM scheduler_attempt_reports WHERE attempt_id=g.attempt_id
             AND trainer_completed)=2
        AND (SELECT count(*) FROM agent_commands WHERE attempt_id=g.attempt_id
             AND kind='StartAttempt' AND state='COMPLETED')=2
        FROM trainer_gangs g JOIN checkpoints c USING(attempt_id) WHERE c.id=:'checkpoint'""",
            checkpoint=db_id(checkpoint["id"]),
        )
        == "t"
    )
    head, worker = records(stack, peer, attempt["id"])
    assert head["last_step"] == worker["last_step"] == step
    assert head["checkpoints"]
    assert not worker["checkpoints"]
    released(stack, peer, attempt["id"])
    log(f"{run} committed {checkpoint['id']} at step {step}")
    return checkpoint["id"]


def peer_loss(stack, peer, path, body):
    body["retry"]["budgets"]["HARNESS_ERROR"] = 0
    # An orphan trainer can keep fitting the tiny fixture until its lease expires.
    # Give peer loss time to win before a long PPO run triggers the loss detector.
    stack.sql(
        "UPDATE compute_pools SET attempt_lease_ttl=interval '20 seconds' WHERE id=:'pool'",
        pool=db_id(stack.pool),
    )
    body["config"]["engine"].update(
        max_steps=10000, checkpoint_every=10000, max_completion_length=128
    )
    failed = stack.api("POST", path, body, key=str(uuid.uuid4()))["id"]
    stack.wait_run(failed, {"RUNNING"}, 180)
    stack.wait(lambda: Run(stack).losses(failed), 120, "first sampled batch")
    peer.stop_agent(kill=True)
    stack.wait_run(failed, {"FAILED"}, 240)
    (attempt,) = stack.api("GET", f"/runs/{failed}/attempts")["items"]
    assert attempt["state"] in {"LOST", "EXITED_ERROR"}, attempt
    peer.start_agent()
    released(stack, peer, attempt["id"])
    log(f"{failed} failed after losing the peer agent and released both holds")


def diagnostics(stack, peer):
    """Capture the private stack before shutdown removes its database and Ray sessions."""
    lines = []
    for title, query in {
        "run/status job/state/reason attempt/state/step": """
            SELECT r.id,r.status_summary,j.id,j.state,j.state_reason->>'code',
                   a.id,a.state,a.last_step,a.failure_class
            FROM runs r JOIN jobs j ON j.run_id=r.id LEFT JOIN job_attempts a ON a.job_id=j.id
            ORDER BY j.created_at DESC, a.attempt_no DESC LIMIT 10""",
        "nodes": """
            SELECT id,status,status_reason,last_heartbeat_at,running_attempts FROM compute_nodes""",
        "reservations and barrier": """
            SELECT r.attempt_id,r.node_id,r.state,s.seq,s.prepared,
                   s.trainer_running,s.trainer_completed
            FROM resource_reservations r LEFT JOIN scheduler_attempt_reports s
            USING(attempt_id,node_id) ORDER BY r.created_at DESC LIMIT 12""",
        "commands": """
            SELECT updated_at,node_id,attempt_id,kind,state FROM agent_commands
            WHERE attempt_id IS NOT NULL ORDER BY updated_at DESC LIMIT 16""",
        "last events": """
            SELECT created_at,aggregate_id,type FROM outbox_events ORDER BY id DESC LIMIT 20""",
    }.items():
        lines.append(title)
        try:
            lines.append(stack.sql(query) or "(none)")
        except (OSError, subprocess.SubprocessError) as exc:
            lines.append(f"unavailable ({type(exc).__name__})")

    paths = [stack.work / "core.log"]
    for agent in (stack, peer):
        paths.append(agent.work / "agent.log")
        jobs = agent.work / "agent-state" / "jobs"
        for staging in sorted(jobs.glob("*/staging"), reverse=True)[:2]:
            paths.extend(staging.glob("logs/trainer.*.log"))
            paths.extend((staging.parent / "logs/trainer").glob("*.log"))
            paths.append(staging / "failure/traceback.txt")
            for folder in staging.glob("scratch/*/session_*/logs"):
                if folder.parent.name == "session_latest":
                    continue
                for pattern in ("raylet.*", "gcs_server.*", "worker-*.err", "python-core-driver*"):
                    paths.extend(sorted(folder.glob(pattern))[:2])
    for path in paths:
        try:
            with path.open("rb") as file:
                offset = max(0, os.fstat(file.fileno()).st_size - 4096)
                file.seek(offset)
                # Drop a partial first line before redacting any credentials.
                tail = (
                    file.read(4096).decode(errors="replace").splitlines()[int(offset > 0) :][-12:]
                )
        except OSError:
            continue
        lines.append(str(path.relative_to(stack.work)))
        lines.extend(tail or ["(empty)"])
    # Never publish launch specs, command payloads, environment files or credentials.
    report = "\n".join(lines).replace(stack.secret, "[redacted]")
    report = re.sub(r"(?i)[a-f0-9]{64,}", "[redacted]", report)
    print(report, flush=True)
    (stack.work / "diagnostics.txt").write_text(report, encoding="utf-8")


def main():
    stack = Stack(
        own_storage=True, work=sft["fresh_work"]("p47"), db_name=f"mrl_p47_{uuid.uuid4().hex[:10]}"
    )
    peer = Stack(
        work=stack.work / "peer",
        db_name=stack.db_name,
        api_port=stack.api_port,
        secret=stack.secret,
    )
    try:
        stack.extra_env["MRL_ENGINES__PROBE_INTERVAL_SECONDS"] = "2"
        stack.extra_env["MRL_MACHINES__LINK_CHECK_PORT"] = str(sft["link_port"]())
        stack.up({"verl"})
        project, model, _ = Run(stack).seed()
        # The production policy defaults to stable methods. Opt in only this fixture org.
        stack.sql(
            """INSERT INTO organizations (id, slug, name, kind, settings)
            SELECT org_id, 'p47', 'P47', 'team', '{"experimental_methods": true}'::jsonb
            FROM projects WHERE id=:'project'
            ON CONFLICT (id) DO UPDATE SET settings=organizations.settings || excluded.settings""",
            project=db_id(project),
        )
        dataset = rl["prompt_dataset"](stack, project)
        reward = rl["published_reward"](stack, project)
        sft["join"](stack, peer)
        path = f"/projects/{project}/runs"
        for method in ("grpo", "ppo"):
            body = request([stack.node_id, peer.node_id], model, dataset, reward, method)
            if method == "grpo":
                validation = stack.api("POST", path + ":validate", body)
                assert not validation["ok"], validation
                assert "Link Doctor" in str(validation["issues"]), validation
                sft["link"](stack, peer)
            if method == "grpo":
                body["config"]["common"].update(max_steps=1, learning_rate=0.002)
                del body["config"]["engine"]["max_steps"]
            else:
                body["retry"]["budgets"]["HARNESS_ERROR"] = 1
            run = stack.api("POST", path, body, key=str(uuid.uuid4()))["id"]
            log(f"{method} first run {run}")
            recovered = kill_after_commit(stack, peer, run) if method == "ppo" else None
            first = verify(stack, peer, run, 1, recovered)
            child = stack.api(
                "POST",
                f"/runs/{run}:branch",
                {"checkpoint_id": first, "config_patch": {"engine": {"max_steps": 2}}},
                key=str(uuid.uuid4()),
            )
            assert child["parent_checkpoint_id"] == first
            first_exit(stack, peer, child["id"], int(method == "ppo"))
            verify(stack, peer, child["id"], 2)
            assert [step for step, _ in Run(stack).losses(child["id"])] == [2]
        peer_loss(stack, peer, path, body)
    except Exception:
        with suppress(OSError):
            diagnostics(stack, peer)
        raise
    finally:
        peer.stop_agent()
        stack.down()
    shutil.rmtree(stack.work)


if __name__ == "__main__":
    main()
