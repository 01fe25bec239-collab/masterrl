"""Private local core, real CPU worker and tiny weights. No shared object storage."""

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from laptop import experiments
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/e2e/m1"))
from e2e1 import Run  # noqa: E402  # pyright: ignore[reportMissingImports]
from stack import PG, Stack  # noqa: E402  # pyright: ignore[reportMissingImports]


class Planner(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        message = {"content": json.dumps({"ratio": 0.25})}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": message}]}).encode())


def exercise(stack, port):
    stack.up(set())
    project, base, _ = Run(stack).seed()
    path = f"/projects/{project}"
    source = stack.work / "export" / "candidate"
    shutil.copytree(ROOT / "tests/fixtures/models/.cache/tiny-llama", source)
    weights = source / "model.safetensors"
    tensors = load_file(weights)
    name = next(n for n in tensors if "q_proj" in n)
    tensors[name] += np.float32(0.125)
    save_file(tensors, weights, metadata={"format": "pt"})
    spec = {"name": "trial", "source": {"kind": "node_path", "path": str(source)}}
    other = stack.api("POST", path + "/models:import", spec)["id"]
    stack.wait_version(other)
    provider = stack.api(
        "POST",
        path + "/providers",
        {
            "kind": "local",
            "server": "ollama",
            "base_url": f"http://127.0.0.1:{port}/v1",
            "name": "planner",
            "model": "tiny",
        },
    )
    plan = {
        "goal": "Improve accuracy",
        "variables": {"ratio": [0, 1]},
        "guards": [],
        "success": "exact_match",
        "providers": [provider["id"]],
        "machines": [stack.node_id],
        "max_runs": 1,
        "max_gpu_hours": 0,
        "wall_seconds": 600,
        "max_spend": 0,
        "template": {"model_version_id": base, "control": {"method": "linear", "other": other}},
    }
    session = str(uuid.uuid4())
    api = path + "/experimenter"
    stack.api("POST", api, {"session": session, "action": "open", "plan": plan})
    step = {"session": session, "action": "step", "id": str(uuid.uuid4())}
    trial = stack.api("POST", api, step)
    assert stack.api("POST", api, step) == trial
    version = trial["model_version_id"]
    ready = stack.wait_version(version, 180)
    assert ready["stage"] == "EXPERIMENTAL"
    assert ready["base_model_version_id"] == base
    inspector = path + "/weight-lab"
    req = {"id": str(uuid.uuid4()), "model_version_id": version}
    job = stack.api("POST", inspector, req)
    stack.wait_job(job["job_id"], 180)
    assert stack.api("POST", inspector, req) == job
    stats = stack.api("GET", inspector + "?version=" + version)["stats"]
    change = next(t["change"] for t in stats["tensors"] if t["name"] == name)
    assert np.isclose(change, np.sqrt(tensors[name].size) * 0.125 * 0.25)
    print(f"{stats['parameters']} parameters, {len(stats['tensors'])} tensors, change {change}")
    experiments(stack.api, project, stack.node_id, base, other)


def main():
    with tempfile.TemporaryDirectory(dir=ROOT / "target", prefix="p49-") as folder:
        s = Stack(Path(folder), "mrl_p49_" + uuid.uuid4().hex)
        s.extra_env["MRL_OBJECT_STORE__URL"] = (s.work / "objects").as_uri()
        with HTTPServer(("127.0.0.1", 0), Planner) as planner:
            threading.Thread(target=planner.serve_forever, daemon=True).start()
            try:
                exercise(s, planner.server_port)
            except Exception:
                for name in ["core.log", "agent.log"]:
                    log = s.work / name
                    if log.exists():
                        print(log.read_text(encoding="utf8")[-1600:])
                raise
            finally:
                planner.shutdown()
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
