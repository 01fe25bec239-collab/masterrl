"""Run the training browser tests twice on fresh databases with real CPU workers."""

import contextlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

M1 = Path(__file__).resolve().parents[2] / "m1"
sys.path.insert(0, str(M1))
from e2e1 import Run  # pyright: ignore[reportMissingImports]  # noqa: E402
from stack import ROOT, Stack, db_id, fresh_work  # pyright: ignore[reportMissingImports]  # noqa: E402


class Bridge(BaseHTTPRequestHandler):
    """Loopback renderer bridge, including unbuffered SSE and its replay header."""

    stack: ClassVar[Stack]

    def cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:5196")
        self.send_header(
            "Access-Control-Allow-Headers",
            "authorization,content-type,idempotency-key,last-event-id,x-csrf-token",
        )
        self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.cors()
        self.end_headers()

    def forward(self) -> None:
        if self.headers.get("Authorization") != "Bearer training-browser":
            self.send_error(403)
            return
        if self.command == "POST" and self.path == "/restart-test-core":
            self.stack.stop_core(kill=True)
            time.sleep(3)
            self.stack.start_core()
            self.send_response(204)
            self.cors()
            self.end_headers()
            return
        if self.command == "POST" and self.path == "/check-test-resume":
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pinned = self.stack.sql(
                "SELECT a.resume_from_checkpoint_id FROM job_attempts a "
                "JOIN jobs j ON j.id = a.job_id WHERE j.run_id = :'run' AND a.attempt_no = 2",
                run=db_id(body["run"]),
            )
            self.send_response(204 if pinned == str(db_id(body["checkpoint"])) else 409)
            self.cors()
            self.end_headers()
            return
        if not self.path.startswith("/api/v1/"):
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        headers = {
            name: self.headers[name]
            for name in ("content-type", "idempotency-key", "last-event-id")
            if name in self.headers
        }
        headers["x-mrl-launch-secret"] = self.stack.secret
        conn = http.client.HTTPConnection("127.0.0.1", self.stack.api_port, timeout=180)
        try:
            try:
                conn.request(self.command, self.path, body, headers)
                reply = conn.getresponse()
            except (OSError, http.client.HTTPException):
                self.send_response(503)
                self.cors()
                self.send_header("content-type", "application/problem+json")
                self.end_headers()
                self.wfile.write(b'{"status":503,"detail":"The core is restarting."}')
                return
            self.send_response(reply.status)
            self.cors()
            for name in ("content-type", "content-length", "content-disposition"):
                if value := reply.getheader(name):
                    self.send_header(name, value)
            self.end_headers()
            with contextlib.suppress(OSError, http.client.HTTPException):
                while data := reply.read1(65536):
                    self.wfile.write(data)
                    self.wfile.flush()
        finally:
            conn.close()

    def do_GET(self) -> None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.forward()

    def do_POST(self) -> None:
        self.do_GET()

    def do_PUT(self) -> None:
        self.do_GET()

    def do_DELETE(self) -> None:
        self.do_GET()

    def log_message(self, format: str, *args: object) -> None:
        pass


def main() -> None:
    for attempt in range(int(os.getenv("MRL_TRAINING_REPETITIONS", "2"))):
        start = time.monotonic()
        stack = Stack(fresh_work("ui-training"), "mrl_ui_" + uuid.uuid4().hex[:12])
        stack.extra_env["MRL_ENGINES__DEV_ENGINES"] = "false"
        print(f"CPU browser run {attempt + 1}. Logs: {stack.work}", flush=True)
        try:
            stack.up({"trl"})
            project, model, dataset = Run(stack).seed()
            scopes = stack.api("GET", "/me/scopes")["orgs"]
            org, workspace = next(
                (org["id"], workspace["id"])
                for org in scopes
                for workspace in org["workspaces"]
                if any(p["id"] == project for p in workspace["projects"])
            )
            datasets = stack.api("GET", f"/projects/{project}/datasets")["items"]
            wrong = next(
                row["id"]
                for item in datasets
                for row in stack.api("GET", f"/datasets/{item['id']}/versions")["items"]
                if row["schema_id"] == "pretrain.text.v1"
            )
            Bridge.stack = stack
            with ThreadingHTTPServer(("127.0.0.1", 0), Bridge) as bridge:
                thread = threading.Thread(target=bridge.serve_forever, daemon=True)
                thread.start()
                try:
                    subprocess.run(
                        [
                            "pnpm",
                            "--filter",
                            "desktop",
                            "exec",
                            "playwright",
                            "test",
                            "--config",
                            "../../tests/e2e/ui/training/playwright.config.mjs",
                        ],
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "MRL_UI_TRAINING_URL": f"http://127.0.0.1:{bridge.server_port}",
                            "MRL_UI_TRAINING_INPUTS": json.dumps(
                                {
                                    "project": project,
                                    "org": org,
                                    "workspace": workspace,
                                    "model": model,
                                    "data": dataset,
                                    "wrong": wrong,
                                }
                            ),
                            "MRL_UI_TRAINING_OUTPUT": str(stack.work / "playwright"),
                        },
                        check=True,
                    )
                finally:
                    bridge.shutdown()
                    thread.join()
            print(
                f"CPU browser run {attempt + 1} passed in {time.monotonic() - start:.1f}s",
                flush=True,
            )
        finally:
            stack.down()
            shutil.rmtree(stack.work / "agent-state" / "envs", ignore_errors=True)


if __name__ == "__main__":
    main()
