"""Run on the Mac after enrolling laptop A. Supply MRL_LAUNCH_SECRET in the environment."""

import argparse
import importlib
import os
import re
import time
import uuid


def chat(session, access, httpx):
    sdk = importlib.import_module("openai")
    if not re.fullmatch(r"http://127\.0\.0\.1:\d+/v1", access["base_url"]):
        raise ValueError("The endpoint must be local to the Mac.")
    with sdk.OpenAI(
        base_url=access["base_url"],
        api_key=access["key"],
        http_client=httpx.Client(trust_env=False),
        max_retries=0,
    ) as client:
        begin = time.monotonic()
        args_chat = {
            "model": session,
            "messages": [{"role": "user", "content": "What is two plus two?"}],
            "max_tokens": 16,
            "temperature": 0,
        }
        reply = client.chat.completions.create(**args_chat)
        print(f"Mac chat in {time.monotonic() - begin:.2f}s, {reply.usage}")
        parts = client.chat.completions.create(**args_chat, stream=True)
        text = "".join(p.choices[0].delta.content or "" for p in parts)
        assert reply.usage.completion_tokens
        assert text == reply.choices[0].message.content
        print(f"Matching streamed reply: {text!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="Mac core API port")
    parser.add_argument("--project", required=True, help="Project ID")
    parser.add_argument("--node", required=True, help="Laptop A node ID")
    parser.add_argument("--model", required=True, help="Ready tiny model version ID")
    args = parser.parse_args()
    if not re.fullmatch("prj_[a-zA-Z0-9]+", args.project) or not 1 <= args.port <= 65535:
        parser.error("Check the project ID and API port.")
    base = f"http://127.0.0.1:{args.port}/api/v1/projects/{args.project}/playground"
    httpx = importlib.import_module("httpx2")
    session = str(uuid.uuid4())
    spec = {"id": session, "node_id": args.node, "subject": args.model, "engine": "hf-generate"}
    headers = {"x-mrl-launch-secret": os.environ["MRL_LAUNCH_SECRET"]}
    with httpx.Client(base_url=base, headers=headers, trust_env=False, timeout=60) as core:
        machines = core.get(base).raise_for_status().json()["machines"]
        if args.node not in [m["id"] for m in machines]:
            parser.error("Check that laptop A is online in this project.")
        path = f"sessions/{session}"
        begin = time.monotonic()
        try:
            core.post("sessions", json=spec).raise_for_status()
            while time.monotonic() - begin < 610:
                sessions = core.get(base).raise_for_status().json()["sessions"]
                current = next((s for s in sessions if s["id"] == session), None)
                if not current or current["state"] == "FAILED":
                    raise RuntimeError("Laptop A could not load this model.")
                if current["state"] == "READY":
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Laptop A did not become ready.")
            print(f"Laptop A ready in {time.monotonic() - begin:.1f}s")
            access = core.post(f"{path}/token").raise_for_status().json()
            chat(session, access, httpx)
        finally:
            stop = core.delete(path)
            if stop.status_code != 404:
                stop.raise_for_status()
            for _ in range(60):
                sessions = core.get(base).raise_for_status().json()["sessions"]
                if not any(s["id"] == session and s["state"] != "FAILED" for s in sessions):
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Check the reservation on laptop A.")


if __name__ == "__main__":
    main()
