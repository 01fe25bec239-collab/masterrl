"""CPU role fixture. The rollout process exits once the prepared trainer starts."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

role, port, root = sys.argv[1:]
folder = Path(root)
(folder / f"{role}.pid").write_text(str(os.getpid()))
if role != "rollout":
    if role == "trainer" and not (folder / "model-served").exists():
        (folder / "trainer-too-early").touch()
    time.sleep(60)
    sys.exit(0)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            healthy = (folder / "allow-health").exists()
            self.send_response(200 if healthy else 503)
            self.end_headers()
            if not healthy:
                (folder / "waiting-for-health").touch()
        if self.path == "/v1/models":
            loaded = (folder / "allow-model").exists()
            if loaded:
                (folder / "model-served").touch()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps({"data": [{"id": "fixture" if loaded else "other"}]}).encode()
            )
            if not loaded:
                (folder / "waiting-for-model").touch()


with HTTPServer(("127.0.0.1", int(port)), Handler) as server:
    server.timeout = 0.05
    while not (folder / "trainer.pid").exists():
        server.handle_request()
sys.exit(42)
