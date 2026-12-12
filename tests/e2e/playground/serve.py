"""A private core, agent and real OpenAI SDK. Pass --mlx on an Apple silicon Mac."""

import argparse
import importlib
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tests/mac"), str(ROOT / "tests/e2e/m1")]
from e2e1 import Run  # noqa: E402  # pyright: ignore[reportMissingImports]
from e2e_mac import MacRun, MacStack  # noqa: E402  # pyright: ignore[reportMissingImports]
from stack import PG  # noqa: E402  # pyright: ignore[reportMissingImports]

sdk = importlib.import_module("openai")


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
    reply = s.api(
        "POST", f"{path}/chat", {"session_id": session, "messages": [message], "max_tokens": 16}
    )
    assert reply["warning"]
    task = s.api(
        "POST", f"/projects/{prj}/feedback/tasks", {"name": "playground", "kind": "pairwise"}
    )
    body = {
        "items": [
            {
                "prompt": "Hello",
                "response_a": reply["text"],
                "response_b": "Goodbye",
                "origin": {"preferred": "a", "session_a": session},
            }
        ]
    }
    route = f"/feedback/tasks/{task['id']}/items"
    ids = s.api("POST", route, body, "mark-better")["ids"]
    assert len(ids) == 1
    assert s.api("POST", route, body, "mark-better")["ids"] == ids


def test_stack(s, mlx):
    s.up(set())
    prj, version, _ = Run(s).seed()
    if mlx:
        version = MacRun(s).import_l2(prj)
    path = f"/projects/{prj}/playground"
    catalog = s.api("GET", path)
    assert version in [m["id"] for m in catalog["models"]]
    prompts = {"name": "Examples", "prompts": ["Hello", "Hi"]}
    s.api("PUT", f"{path}/prompts", prompts)
    assert s.api("GET", path)["prompt_sets"] == [prompts]

    def start():
        session = str(uuid.uuid4())
        body = {
            "id": session,
            "node_id": s.node_id,
            "subject": version,
            "engine": "mlx" if mlx else "hf-generate",
        }
        begin = time.monotonic()
        for _ in range(2):
            assert s.api("POST", f"{path}/sessions", body)["id"] == session
        s.sql(
            "UPDATE playground_sessions SET training_template='changed' WHERE id=:'sid'",
            sid=session,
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
    s.stop_core(kill=True)
    s.start_core()
    s.sql("UPDATE playground_sessions SET used_at=now()-interval '31 minutes'")
    released()
    session = start()
    s.stop_agent(kill=True)
    s.start_agent()
    released()
    session = start()
    s.api("DELETE", f"{path}/sessions/{session}")
    released()
    print("Idle stop, restart, agent crash and explicit stop released all reservations.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlx", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="p45-", dir=ROOT / "target") as folder:
        work = Path(folder)
        s = MacStack(work, "mrl_p45_" + uuid.uuid4().hex)
        s.extra_env["MRL_OBJECT_STORE__URL"] = (work / "objects").as_uri()
        try:
            test_stack(s, args.mlx)
        except Exception:
            for name in ("agent.log", "core.log"):
                file = work / name
                if file.exists():
                    print(file.read_text(encoding="utf-8")[-1800:])
            raise
        finally:
            s.down()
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
