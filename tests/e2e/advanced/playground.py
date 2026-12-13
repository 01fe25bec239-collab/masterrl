"""Exercise GGUF exports, chat and lease release on a disposable Mac core and agent."""

import importlib
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/e2e/playground"))
p45 = importlib.import_module("serve")
build = importlib.import_module("fixture").build


def check_scope(s, prj, path, version, request):
    other = uuid.uuid4()
    s.sql(
        "INSERT INTO projects (id, org_id, workspace_id, slug, name) "
        "SELECT :'id', org_id, workspace_id, 'other-p48', 'Other' FROM projects WHERE id=:'prj'",
        id=other,
        prj=p45.db_id(prj),
    )
    other_id = importlib.import_module("stack").public_id("prj", other)
    assert s.call("POST", f"/projects/{other_id}/playground/sessions", request())[0] == 404
    s.sql(
        "DELETE FROM license_acknowledgements WHERE model_id="
        "(SELECT model_id FROM model_versions WHERE id=:'mv')",
        mv=p45.db_id(version),
    )
    assert s.call("POST", path + "/sessions", request())[0] == 409
    p45.MacRun(s).accept_license(version)


def chat(s, path, session):
    body = {
        "session_id": session,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16,
        "temperature": 0,
    }
    begin = time.monotonic()
    answer = s.api("POST", path + "/chat", body, "first-gguf-chat")
    print(f"Playground chat in {time.monotonic() - begin:.3f}s {answer!r}", flush=True)
    assert answer["text"]
    assert answer["warning"], answer
    print(
        "Prompt and answer tokens",
        s.sql(
            "SELECT prompt_tokens,completion_tokens FROM playground_generations "
            "WHERE session_id=:'sid'",
            sid=session,
        ),
        flush=True,
    )
    assert s.api("POST", path + "/chat", body, "first-gguf-chat") == answer


def quantize(s, version):
    begin = time.monotonic()
    job = s.api("POST", f"/gguf/{version}/exports", {"format": "q8_0"})
    s.wait_job(job["id"])
    print(f"Q8_0 job completed in {time.monotonic() - begin:.2f}s", flush=True)


def server_sockets(s):
    commands = subprocess.check_output(["ps", "-axo", "command="], text=True)
    for line in commands.splitlines():
        if (
            str(s.work / "agent-state/envs") in line
            and "/mrl-llama-b9000/llama-server " in line
            and " --host " in line
        ):
            yield line.split(" --host ", 1)[1].split(" --offline", 1)[0]


def promote(s, prj, version, base):
    """A promoted full checkpoint used template A in training and now ships B."""
    public_id = importlib.import_module("stack").public_id
    run, checkpoint = uuid.uuid4(), uuid.uuid4()
    org = s.sql("SELECT org_id FROM projects WHERE id=:'prj'", prj=p45.db_id(prj))
    s.sql(
        """
        UPDATE model_versions SET chat_template_sha256=decode(repeat('ab',32),'hex')
        WHERE id=:'base';
        INSERT INTO experiments(id,org_id,project_id,name,created_by)
        VALUES (:'exp',:'org',:'prj','p48','seed');
        INSERT INTO runs(id,org_id,project_id,experiment_id,name,kind,algorithm_id,
                         base_model_version_id,submit_key,submit_fingerprint,created_by)
        VALUES (:'run',:'org',:'prj',:'exp','sft','TRAIN','sft',:'base',:'run','','seed');
        INSERT INTO jobs(id,org_id,project_id,kind,run_id,state,resource_request,retry_policy,
                         created_by)
        VALUES (:'job',:'org',:'prj','TRAIN',:'run','COMPLETED','{}','{}','seed');
        INSERT INTO job_attempts(id,org_id,job_id,attempt_no,epoch,state)
        VALUES (:'attempt',:'org',:'job',1,1,'EXITED_OK');
        INSERT INTO checkpoints(id,org_id,storage_org,run_id,job_id,attempt_id,attempt_epoch,
                                global_step,kind,layout,state)
        VALUES (:'ckpt',:'org','local',:'run',:'job',:'attempt',1,2,'weights_only',
                'hf-trainer-v1','COMMITTED');
        UPDATE model_versions SET source_kind='checkpoint',
        source_ref=jsonb_build_object('run_id',:'rid'::text,'checkpoint_id',:'cid'::text)
        WHERE id=:'mv';
    """,
        prj=p45.db_id(prj),
        org=org,
        base=p45.db_id(base),
        mv=p45.db_id(version),
        exp=uuid.uuid4(),
        job=uuid.uuid4(),
        attempt=uuid.uuid4(),
        run=run,
        ckpt=checkpoint,
        rid=public_id("run", run),
        cid=public_id("ckpt", checkpoint),
    )


def kill_upstream(s, start, released):
    start()
    commands = subprocess.check_output(["ps", "-axo", "pid=,command="], text=True)
    (upstream,) = [
        int(line.split()[0])
        for line in commands.splitlines()
        if str(s.work / "agent-state/envs") in line
        and "/mrl-llama-b9000/llama-server -m " in line
        and "supervise.py" not in line
    ]
    os.kill(upstream, signal.SIGKILL)
    released()
    print("Upstream death released the reservation", flush=True)


def disconnect(s, start, released):
    start()
    (worker,) = p45.workers(s.agent)
    os.kill(int(worker), signal.SIGKILL)
    released()
    print("Worker death released the reservation", flush=True)
    start()
    p45.kill_agent(s)
    s.start_agent()
    released()
    print("Agent disconnect and reconnect released the reservation", flush=True)


def exercise(s):
    source = s.work / "tiny"
    build(ROOT / "tests/fixtures/models/.cache/tiny-llama", source)
    prj, version, _, base, _ = p45.seed(s, False, source)
    promote(s, prj, version, base)
    path = f"/projects/{prj}/playground"
    catalog = s.api("GET", path)
    assert any(e["id"] == "llama_cpp" and not e.get("unavailable") for e in catalog["engines"])
    assert any(m["id"] == version for m in catalog["models"])

    def request():
        return {
            "id": str(uuid.uuid4()),
            "node_id": s.node_id,
            "subject": version,
            "engine": "llama_cpp",
        }

    sockets = set()

    def start():
        body = request()
        sid = body["id"]
        begin = time.monotonic()
        s.api("POST", path + "/sessions", body)

        def ready():
            state = s.sql("SELECT state FROM playground_sessions WHERE id=:'sid'", sid=sid)
            if state in ("FAILED", "STOPPED"):
                raise RuntimeError(f"Unexpected session state {state}")
            return state == "READY"

        s.wait(ready, 180, "GGUF readiness", every=0.25)
        address = next(server_sockets(s))
        assert Path(address).is_socket()
        sockets.add(Path(address).parent)
        print(f"Ready in {time.monotonic() - begin:.2f}s", flush=True)
        return sid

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
            "deployment release",
        )
        assert s.sql("SELECT count(*) FROM reservation_devices WHERE active") == "0"
        assert not p45.workers(s.agent)
        s.wait(lambda: not any(server_sockets(s)), 10, "llama-server shutdown", every=0.1)

        s.wait(lambda: not any(d.exists() for d in sockets), 10, "socket cleanup", every=0.1)

    # A safetensors version without an export is refused before reservation.
    assert s.call("POST", path + "/sessions", request())[0] == 422
    released()
    quantize(s, version)
    check_scope(s, prj, path, version, request)
    released()
    session = start()
    chat(s, path, session)
    s.api("DELETE", f"{path}/sessions/{session}")
    released()
    print("Stop released the reservation", flush=True)
    kill_upstream(s, start, released)
    disconnect(s, start, released)
    p45.late_renewal(s, start, released)


def main():
    with tempfile.TemporaryDirectory(prefix="p48-", dir=ROOT / "target") as tmp:
        work = Path(tmp)
        s = p45.MacStack(work, "mrl_p48_" + uuid.uuid4().hex)
        s.extra_env["MRL_GATEWAY__MAX_CLOCK_SKEW_SECONDS"] = "1"
        s.extra_env["MRL_OBJECT_STORE__URL"] = (work / "objects").as_uri()
        try:
            exercise(s)
        except Exception:
            for name in ("agent.log", "core.log"):
                file = work / name
                if file.exists():
                    print(file.read_text(encoding="utf-8")[-1800:])
            raise
        finally:
            s.stop_agent()
            s.stop_core()
            subprocess.run(
                [
                    "dropdb",
                    "--if-exists",
                    "--force",
                    "--maintenance-db",
                    f"{p45.PG}/masterrl",
                    s.db_name,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
