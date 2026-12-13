"""Owner-run session against a local, already enrolled laptop and two tiny models."""

import argparse
import json
import os
import re
import time
import uuid
from http.client import HTTPConnection


def identifier(value: str) -> str:
    if not re.fullmatch(r"[a-z]+_[A-Za-z0-9]+", value):
        raise argparse.ArgumentTypeError("Use the ID shown in the app.")
    return value


def experiments(api, project, node, base, other):
    path = f"/projects/{project}"
    session = str(uuid.uuid4())
    template = {"model_version_id": base, "control": {"method": "linear", "other": other}}
    plan = {
        "goal": "Compare three merge ratios on one machine",
        "variables": {"ratio": [0, 1]},
        "success": "exact_match",
        "guards": [],
        "providers": [],
        "machines": [node],
        "max_runs": 3,
        "max_gpu_hours": 0,
        "wall_seconds": 1800,
        "max_spend": 0,
        "template": template,
    }
    start = time.monotonic()
    api("POST", path + "/experimenter", {"session": session, "action": "open", "plan": plan})
    print("Session", session, flush=True)
    try:
        for ratio in (0.25, 0.5, 0.75):
            call = {
                "session": session,
                "id": str(uuid.uuid4()),
                "name": "apply_weight_control",
                "arguments": {**template, "control": {**template["control"], "ratio": ratio}},
            }
            result = api("POST", path + "/tools", call)
            version = result["model_version_id"]
            while time.monotonic() - start < 1800:
                state = api("GET", f"/model-versions/{version}")
                if state["state"] == "READY":
                    assert state["stage"] == "EXPERIMENTAL"
                    print(ratio, version, round(time.monotonic() - start, 1), "seconds elapsed")
                    break
                if state["state"] == "INVALID":
                    raise RuntimeError(state.get("state_reason"))
                time.sleep(2)
            else:
                raise TimeoutError("The session reached 30 minutes.")
        history = api("GET", path + "/experimenter")["sessions"]
        record = next(s for s in history if s["id"] == session)
        assert record["runs"] == 3
        assert record["gpu_seconds"] == 0
        assert record["spend"] == 0
        assert [j["state"] for j in record["journal"]] == ["done"] * 3
    finally:
        api("POST", path + "/experimenter", {"session": session, "action": "stop"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    for name in ("project", "node", "base", "other"):
        parser.add_argument("--" + name, required=True, type=identifier)
    args = parser.parse_args()
    headers = {
        "x-mrl-launch-secret": os.environ["MRL_LAUNCH_SECRET"],
        "content-type": "application/json",
    }

    def api(method, path, data=None):
        connection = HTTPConnection("127.0.0.1", args.port, timeout=60)
        try:
            body = json.dumps(data) if data is not None else None
            connection.request(method, "/api/v1" + path, body, headers)
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                raise RuntimeError(f"{path} returned HTTP {response.status}. Check the journal.")
            return json.loads(response.read())
        finally:
            connection.close()

    experiments(api, args.project, args.node, args.base, args.other)


if __name__ == "__main__":
    main()
