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
    time.sleep(60)
    sys.exit(0)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/v1/models":
            self.wfile.write(json.dumps({"data": [{"id": "fixture"}]}).encode())


with HTTPServer(("127.0.0.1", int(port)), Handler) as server:
    server.timeout = 0.05
    while not (folder / "trainer.pid").exists():
        server.handle_request()
sys.exit(42)
