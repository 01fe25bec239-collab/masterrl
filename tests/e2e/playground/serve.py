"""A private core, agent and real OpenAI SDK. Pass --mlx on an Apple silicon Mac."""

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tests/mac"), str(ROOT / "tests/e2e/m1")]
from e2e1 import Run, submission  # noqa: E402  # pyright: ignore[reportMissingImports]
from e2e_mac import MacRun, MacStack  # noqa: E402  # pyright: ignore[reportMissingImports]
from stack import PG, db_id  # noqa: E402  # pyright: ignore[reportMissingImports]

sdk = importlib.import_module("openai")


def check_overflow(s, client, session):
    # Put the next generation at the output limit before its first real delta.
    column = "ALTER TABLE playground_generations ALTER COLUMN content SET DEFAULT "
    s.sql(column + "repeat('x',262144)")
    try:
        for stream in (False, True):
            try:
                answer = client.completions.create(
                    model=session,
                    prompt="What is two plus two?",
                    max_tokens=12,
                    temperature=0,
                    stream=stream,
                )
                if stream:
                    list(answer)
            except sdk.APIError as err:
                if stream and "Generation stopped" not in str(err):
                    raise
                if not stream and getattr(err, "status_code", None) != 422:
                    raise
                continue
            raise AssertionError("Reported a truncated generation as successful")
    finally:
        s.sql(column + "''")


def exercise(s, api, session, key):
    config = s.api("POST", f"{api}/sessions/{session}/token")
    client = sdk.OpenAI(base_url=config["base_url"], api_key=config["key"], max_retries=0)
    prompt = "What is two plus two?"
    msgs = [{"role": "user", "content": prompt}]
    for token in ("wrong", key):
        try:
            client.with_options(api_key=token).completions.create(model=session, prompt=prompt)
        except sdk.AuthenticationError:
            continue
        raise AssertionError("An invalid key worked")
    for bad in ({"temperature": 1e-50}, {"top_p": 1e-50}):
        try:
            client.completions.create(model=session, prompt=prompt, **bad)
        except sdk.UnprocessableEntityError:
            continue
        raise AssertionError("Accepted an unusable sampling value")
    check_overflow(s, client, session)
    begin = time.monotonic()
    response = client.chat.completions.create(
        model=session, messages=msgs, max_tokens=16, temperature=0
    )
    text = response.choices[0].message.content
    print(f"chat in {time.monotonic() - begin:.2f}s {response.usage} {text!r}", flush=True)
    assert response.usage.completion_tokens > 0
    for chat in (False, True):
        fn = client.chat.completions.create if chat else client.completions.create
        params = {"messages": msgs} if chat else {"prompt": prompt}
        args = {"model": session, "temperature": 0, "max_tokens": 12, **params}
        whole = fn(**args).choices[0]
        chunks = [part.choices[0] for part in fn(**args, stream=True)]
        assert chunks[-1].finish_reason in ("stop", "length")
        if chat:
            assert "".join(c.delta.content or "" for c in chunks) == whole.message.content
        else:
            assert "".join(c.text for c in chunks) == whole.text
    assert response.warning
    return config["key"]


def feedback(s, prj, path, session):
    message = {"role": "user", "content": "Hello"}
    request = {"session_id": session, "messages": [message], "max_tokens": 16}
    reply = s.api("POST", f"{path}/chat", request, "first-chat")
    assert s.api("POST", f"{path}/chat", request, "first-chat") == reply
    s.api("POST", f"{path}/chat", {**request, "max_tokens": 12}, "first-chat", ok=(422,))
    assert reply["warning"]
    # Exercise the UI payload builders directly against P39, including solo identity.
    script = """
        import {pairwiseTask,comparison} from './apps/web/src/features/playground/feedback.ts';
        const [me,model,answer] = JSON.parse(process.argv[1]);
        const item = comparison(me, 'Hello', {model,text:answer}, {model,text:'Goodbye'});
        console.log(JSON.stringify([pairwiseTask(crypto.randomUUID()),{items:[item]}]));
    """
    model = next(row for row in s.api("GET", path)["sessions"] if row["id"] == session)
    args = json.dumps([s.api("GET", "/auth/me"), model, reply["text"]])
    task_body, body = json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", script, args], cwd=ROOT, text=True
        )
    )
    task = s.api("POST", f"/projects/{prj}/feedback/tasks", task_body)
    route = f"/feedback/tasks/{task['id']}/items"
    ids = s.api("POST", route, body, "mark-better")["ids"]
    assert len(ids) == 1
    assert s.api("POST", route, body, "mark-better")["ids"] == ids
    s.api("POST", f"/feedback/tasks/{task['id']}/next-item", ok=(204,))


def import_model(s, prj, source):
    folder = s.work / "models" / "playground"
    shutil.copytree(source, folder, symlinks=True)
    spec = {"name": "playground", "source": {"kind": "node_path", "path": str(folder)}}
    version = s.api("POST", f"/projects/{prj}/models:import", spec)["id"]
    s.wait_version(version, 900)
    MacRun(s).accept_license(version)
    print(f"Imported {source.name}", flush=True)
    return version


def kill_agent(s):
    """Keep the worker alive at signal time to test the parent-death fence."""

    def workers():
        rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,comm="], text=True)
        entries = [row.split(None, 2) for row in rows.splitlines() if row.strip()]
        found = {str(agent.pid)}
        while True:
            children = {pid for pid, ppid, _ in entries if ppid in found}
            if children <= found:
                return {
                    pid
                    for pid, _, cmd in entries
                    if pid in found
                    and "python" in cmd.lower()
                    and " -I -u -c "
                    in subprocess.run(
                        ["ps", "-ww", "-p", pid, "-o", "command="],
                        text=True,
                        capture_output=True,
                        check=False,
                    ).stdout
                }
            found.update(children)

    agent = s.agent
    pids = workers()
    assert len(pids) == 1, pids
    agent.kill()
    agent.wait(timeout=10)
    s.agent = None

    def gone():
        running = subprocess.check_output(["ps", "-axo", "pid="], text=True)
        return pids.isdisjoint(running.split())

    s.wait(gone, 15, "the orphaned Python process to exit")


def seed(s, mlx, source):
    s.up(set())
    prj, version, dataset = Run(s).seed()
    base = version
    if source:
        version = import_model(s, prj, source)
    template = None
    if not mlx and not source:
        fixture = s.work / "named"
        shutil.copytree(ROOT / "tests/fixtures/models/.cache/tiny-llama", fixture)
        cfg = fixture / "tokenizer_config.json"
        tokenizer = json.loads(cfg.read_text(encoding="utf-8"))
        template = tokenizer["chat_template"]
        tokenizer["chat_template"] = [
            {"name": "default", "template": template},
            {"name": "other", "template": "other"},
        ]
        cfg.write_text(json.dumps(tokenizer), encoding="utf-8")
        generation = fixture / "generation_config.json"
        generation.write_text(
            json.dumps({**json.loads(generation.read_text(encoding="utf-8")), "num_beams": 2}),
            encoding="utf-8",
        )
        version = import_model(s, prj, fixture)
    return prj, version, template, base, dataset


def continued_lora(s, prj, base, dataset):
    def train(model):
        body = submission(model, dataset)
        body["config"]["engine"].update(max_steps=2, save_steps=2)
        run = s.api("POST", f"/projects/{prj}/runs", body, str(uuid.uuid4()))
        return s.wait_run(run["id"], {"COMPLETED"})["final_checkpoint_id"]

    s.wait_for_engines({"trl"}, 600)
    checkpoint = train(base)
    promoted = s.api("POST", f"/checkpoints/{checkpoint}:promote")["id"]
    s.wait_version(promoted)
    MacRun(s).accept_license(promoted)
    return train(promoted)


def reconnect(s, path, session):
    # Break the link before dispatch. Keep the worker alive through the delivery timeout.
    body = {
        "session_id": session,
        "messages": [{"role": "user", "content": "Reconnect"}],
        "max_tokens": 4,
    }
    epoch = s.sql("SELECT session_epoch FROM compute_nodes LIMIT 1")
    s.grpc_link.drop(60)
    try:
        # Advance only the undelivered command's deadline. Leave the real gateway to
        # expire it, without waiting out the service lease during reconnect backoff.
        query = (
            "UPDATE agent_commands c SET deadline_at=now() "
            "FROM playground_generations g JOIN playground_requests r ON g.id=r.result_id "
            "WHERE c.id=g.command_id AND r.key='offline' AND c.state IN ('PENDING','SENT')"
        )
        with ThreadPoolExecutor(1) as pool:
            response = pool.submit(s.call, "POST", f"{path}/chat", body, "offline")
            s.wait(lambda: s.sql(query) == "UPDATE 1", 10, "the offline command", every=0.1)
            assert response.result()[0] == 503
        assert s.sql("SELECT count(*) FROM playground_requests WHERE key='offline'") == "0"
    finally:
        s.grpc_link.drop(0)
    online = "SELECT session_epoch FROM compute_nodes WHERE status='ONLINE' LIMIT 1"
    s.wait(lambda: int(s.sql(online) or 0) > int(epoch), 60, "agent reconnect")
    fresh = s.call("POST", f"{path}/chat", body, "online")
    retry = s.call("POST", f"{path}/chat", body, "offline")
    assert (fresh[0], retry[0]) == (200, 200), (fresh, retry)
    assert s.api("POST", f"{path}/chat", body, "offline") == retry[1]
    skew = "SELECT clock_skew_seconds FROM playground_sessions WHERE id=:'sid'"
    assert s.sql(skew, sid=session) == "50"


def restart_core(s, path, session):
    s.stop_core(kill=True)
    # A lower skew setting must not shorten an existing grant's fence.
    s.extra_env["MRL_GATEWAY__MAX_CLOCK_SKEW_SECONDS"] = "30"
    s.start_core()
    s.wait(
        lambda: s.sql("SELECT status FROM compute_nodes LIMIT 1") == "ONLINE", 60, "agent reconnect"
    )
    retry = {
        "session_id": session,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16,
    }
    original = s.sql("SELECT count(*) FROM playground_requests WHERE key='first-chat'")
    assert original == "1"
    assert s.api("POST", f"{path}/chat", retry, "first-chat")["warning"]
    answer = s.api(
        "POST",
        f"{path}/chat",
        {
            "session_id": session,
            "messages": [{"role": "user", "content": "Still here?"}],
            "max_tokens": 4,
        },
    )
    assert answer["warning"]


def check_start(s, path, body, session):
    assert s.api("POST", f"{path}/sessions", body, session)["id"] == session
    tickets = "SELECT count(*) FROM audit_events WHERE action='transfer.ticket_issued'"
    issued = s.sql(tickets)
    assert s.api("POST", f"{path}/sessions", body, session)["id"] == session
    s.api("POST", f"{path}/sessions", {**body, "id": str(uuid.uuid4())}, session, ok=(422,))
    assert s.sql(tickets) == issued


def replay_after_removal(s, path, session, checkpoint):
    s.sql(
        "UPDATE checkpoints SET state='TOMBSTONED' WHERE id=:'ckpt'",
        ckpt=str(db_id(checkpoint)),
    )
    body = {
        "id": session,
        "node_id": s.node_id,
        "subject": checkpoint,
        "engine": "hf-generate",
    }
    assert s.api("POST", f"{path}/sessions", body, session)["id"] == session
    print("Replayed a continued LoRA start after checkpoint removal.")


def test_stack(s, mlx, source):
    prj, version, template, base, dataset = seed(s, mlx, source)
    path = f"/projects/{prj}/playground"
    catalog = s.api("GET", path)
    assert version in [m["id"] for m in catalog["models"]]
    prompts = {"name": "Examples", "prompts": ["Hello", "Hi"]}
    s.api("PUT", f"{path}/prompts", prompts)
    assert s.api("GET", path)["prompt_sets"] == [prompts]

    def start(template="changed", subject=version):
        session = str(uuid.uuid4())
        body = {
            "id": session,
            "node_id": s.node_id,
            "subject": subject,
            "engine": "mlx" if mlx else "hf-generate",
        }
        begin = time.monotonic()
        check_start(s, path, body, session)
        s.sql(
            "UPDATE playground_sessions SET training_template=:'template' WHERE id=:'sid'",
            sid=session,
            template=template,
        )

        def ready():
            status = s.sql("SELECT state FROM playground_sessions WHERE id=:'sid'", sid=session)
            if status in ("STOPPED", "FAILED"):
                raise RuntimeError(
                    s.sql("SELECT kind,state,result FROM agent_commands ORDER BY seq DESC LIMIT 4")
                )
            return status == "READY"

        s.wait(ready, 600, "the model to load")
        print(f"{body['engine']} ready in {time.monotonic() - begin:.1f}s", flush=True)
        return session

    def released():
        s.wait(
            lambda: (
                s.sql(
                    "SELECT count(*) FROM resource_reservations WHERE owner_kind='deployment' "
                    "AND state NOT IN ('RELEASED','EXPIRED')"
                )
                == "0"
            ),
            120,
            "release",
        )
        assert s.sql("SELECT count(*) FROM reservation_devices WHERE active") == "0"

    session = start()
    key = s.api("POST", f"{path}/sessions/{session}/token")["key"]
    exercise(s, path, session, key)
    feedback(s, prj, path, session)
    restart_core(s, path, session)
    reconnect(s, path, session)
    s.sql("UPDATE playground_sessions SET used_at=now()-interval '31 minutes'")
    released()
    assert s.sql("SELECT state FROM playground_sessions WHERE id=:'sid'", sid=session) == "STOPPED"
    session = start()
    kill_agent(s)
    s.start_agent()
    released()
    session = start(hashlib.sha256(template.encode()).hexdigest() if template else "changed")
    if template:
        assert not next(row for row in s.api("GET", path)["sessions"] if row["id"] == session)[
            "warning"
        ]
    s.api("DELETE", f"{path}/sessions/{session}")
    released()
    print("Idle stop, restart, agent crash and explicit stop released all reservations.")
    if not mlx:
        checkpoint = continued_lora(s, prj, base, dataset)
        session = start(subject=checkpoint)
        s.api(
            "POST",
            f"{path}/chat",
            {
                "session_id": session,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 4,
            },
        )
        s.api("DELETE", f"{path}/sessions/{session}")
        released()
        replay_after_removal(s, path, session, checkpoint)
        # Exercise the owner script against the disposable local node before laptop day.
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("laptop.py")),
                "--port",
                str(s.api_port),
                "--project",
                prj,
                "--model",
                version,
                "--node",
                s.node_id,
            ],
            env={**os.environ, "MRL_LAUNCH_SECRET": s.secret},
            check=True,
        )
        released()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlx", action="store_true")
    parser.add_argument(
        "--model-dir", type=Path, help="Import local weights instead of using the tiny fixture"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="p45-", dir=ROOT / "target") as folder:
        work = Path(folder)
        s = MacStack(work, "mrl_p45_" + uuid.uuid4().hex)
        s.extra_env["MRL_GATEWAY__MAX_CLOCK_SKEW_SECONDS"] = "50"
        s.extra_env["MRL_OBJECT_STORE__URL"] = (work / "objects").as_uri()
        try:
            test_stack(s, args.mlx, args.model_dir)
        except Exception:
            for name in ("agent.log", "core.log"):
                file = work / name
                if file.exists():
                    print(file.read_text(encoding="utf-8")[-1800:])
            raise
        finally:
            # This stack only uses the temporary file store. Leave dev S3 alone.
            s.stop_agent()
            s.stop_core()
            subprocess.run(
                [
                    "dropdb",
                    "--if-exists",
                    "--force",
                    "--maintenance-db",
                    f"{PG}/masterrl",
                    s.db_name,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
