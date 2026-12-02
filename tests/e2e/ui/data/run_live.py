"""Run the browser suite with an isolated Solo database, storage and enrolled CPU agent."""

import json
import os
import secrets
import subprocess
import tempfile
import urllib.request
from contextlib import ExitStack
from pathlib import Path


def run(folder: Path) -> None:
    root = Path(__file__).resolve().parents[4]
    fixture = root / "tests/fixtures/models/.cache/tiny-llama"
    if not (fixture / "model.safetensors").is_file():
        raise ValueError("Generate the CPU model with uv run tools/fixtures/make_fixtures.py.")
    secret = secrets.token_hex(32)
    key = folder / "launch"
    key.write_text(secret)
    core_config = folder / "core.toml"
    core_config.write_text(
        f'[pgbundle]\ndata_dir = {json.dumps(str(folder / "pg"))}\n[keychain]\nbackend = "file"\n'
    )
    binary = root / "target/debug"
    with ExitStack() as cleanup:
        core = subprocess.Popen(
            [
                binary / "mrl-server",
                "--mode",
                "solo",
                "--config",
                core_config,
                "--stop-on-stdin-close",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=folder,
            text=True,
            env={
                **os.environ,
                "MRL_LAUNCH_SECRET": secret,
                "MRL_SERVER__LISTENERS__GRPC": "127.0.0.1:0",
            },
        )
        cleanup.callback(core.wait, 60)
        assert core.stdin is not None
        assert core.stdout is not None
        cleanup.callback(core.stdin.close)
        for line in core.stdout:
            if line.startswith("{") and '"grpc_port"' in line:
                ports = json.loads(line)
                break
        else:
            raise RuntimeError("The core stopped before opening its listeners.")
        url = f"http://127.0.0.1:{ports['port']}"

        def api(path, body=None):
            request = urllib.request.Request(
                url + "/api/v1" + path,
                headers={"x-mrl-launch-secret": secret, "content-type": "application/json"},
                data=None if body is None else json.dumps(body).encode(),
            )
            with urllib.request.urlopen(request, timeout=30) as reply:
                return json.load(reply)

        org = api("/orgs")["items"][0]["id"]
        named = {"name": "Browser tests", "slug": "browser-tests"}
        ws = api(f"/orgs/{org}/workspaces", named)["id"]
        project = api(f"/workspaces/{ws}/projects", named)["id"]
        pool = api("/pools", {"name": "browser-tests"})["id"]
        token = api(f"/pools/{pool}/enrollment-tokens", {})["token"]
        config = folder / "agent.toml"
        config.write_text(
            f"state_dir = {json.dumps(str(folder / 'agent'))}\n"
            f"allowed_paths = [{json.dumps(str(fixture))}]\n"
            "[cache]\nmin_free_bytes = 2147483648\nmax_bytes = 4294967296\n"
            f'[transfer]\nserver_url = "{url}"\n'
            f"server_launch_secret_file = {json.dumps(str(key))}\n"
        )
        agent_cmd = [binary / "mrl-agent", "--config", config]
        enrolled = subprocess.run(
            [*agent_cmd, "enroll", "--server", f"127.0.0.1:{ports['grpc_port']}", "--token", token],
            cwd=folder,
            capture_output=True,
            check=False,
            timeout=60,
        )
        if enrolled.returncode:
            raise RuntimeError("The CPU agent could not enroll with the temporary core.")
        agent = subprocess.Popen([*agent_cmd, "run"], cwd=folder)
        cleanup.callback(agent.wait, 30)
        cleanup.callback(agent.terminate)
        connection = folder / "live.json"
        connection.write_text(
            json.dumps({"url": url, "secret": secret, "prj": project, "fixture": str(fixture)})
        )
        subprocess.run(
            [
                "pnpm",
                "--filter",
                "desktop",
                "exec",
                "playwright",
                "test",
                "--config",
                "../../tests/e2e/ui/data/playwright.config.mjs",
            ],
            cwd=root,
            env={**os.environ, "MRL_UI_LIVE_CONFIG": str(connection)},
            check=True,
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mrl-browser-test-") as directory:
        run(Path(directory))
