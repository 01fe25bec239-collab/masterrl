"""A real MasterRL stack for M1 acceptance runs: `mrl-server` (solo) on the dev PostgreSQL and
SeaweedFS (or a private SeaweedFS container), one enrolled `mrl-agent`, and the `mrl` CLI, all
from `target/debug`.

The agent and the CLI reach the core through two local TCP forwarders on fixed ports (a solo
core binds a new API port at every start; the gRPC forwarder can also cut the link).

Used by `e2e1.py` (E2E-1) and the chaos suite (`tests/chaos`). Standard library only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BIN = ROOT / "target" / "debug"
PG = os.environ.get("MRL_M1_PG", "postgres://mrl:mrl-dev-only@127.0.0.1:55432")
# The TRL adapter project the agent runs in process mode (its runtime is `uv:sha256:<lock>`).
TRL = ROOT / "python" / "adapters" / "mrl-adapter-trl"

CATALOG = {
    e["code"]: e
    for e in json.loads((ROOT / "guidance" / "build" / "catalog.json").read_text())["errors"]
}


class StackError(RuntimeError):
    """A step of the run did not do what it should."""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def db_id(public_id: str) -> uuid.UUID:
    """Decode a MasterRL public ID for database assertions."""
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    bits = 0
    for digit in public_id.split("_", 1)[1].upper():
        bits = (bits << 5) | alphabet.index(digit)
    return uuid.UUID(int=bits)


def public_id(prefix: str, value: str | uuid.UUID) -> str:
    """Encode a database UUID as a MasterRL public ID (the inverse of `db_id`)."""
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    bits, digits = uuid.UUID(str(value)).int, ""
    for _ in range(26):
        bits, digit = divmod(bits, 32)
        digits = alphabet[digit] + digits
    return f"{prefix}_{digits}"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


@dataclass
class Stack:
    """One stack in `work` (logs, agent state, CLI settings, exports)."""

    work: Path
    db_name: str
    # A private SeaweedFS container (chaos pauses it) instead of the dev stack's.
    own_storage: bool = False
    # What the agent and the CLI use (the forwarders) and where the core listens.
    api_port: int = field(default_factory=free_port)
    grpc_port: int = field(default_factory=free_port)
    core_grpc_port: int = field(default_factory=free_port)
    internal_port: int = field(default_factory=free_port)
    storage_port: int = 8333
    storage: str | None = None
    core: subprocess.Popen | None = None
    agent: subprocess.Popen | None = None
    node_id: str | None = None
    api_link: Forwarder | None = None
    grpc_link: Forwarder | None = None
    # Extra core settings (tier G: the core's SSH known_hosts).
    extra_env: dict[str, str] = field(default_factory=dict)
    secret: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)

    # ---- processes -------------------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    @property
    def db_url(self) -> str:
        return f"{PG}/{self.db_name}"

    def core_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "MRL_DATABASE__URL": self.db_url,
                "MRL_LAUNCH_SECRET": self.secret,
                "MRL_ENGINES__DEV_ENGINES": "true",
                "MRL_KEYCHAIN__BACKEND": "file",
                "MRL_PGBUNDLE__DATA_DIR": str(self.work / "core-data"),
                "MRL_OBJECT_STORE__URL": "s3://masterrl-dev",
                "MRL_OBJECT_STORE__ENDPOINT": f"http://127.0.0.1:{self.storage_port}",
                "AWS_ACCESS_KEY_ID": "mrl-dev",
                "AWS_SECRET_ACCESS_KEY": "mrl-dev-only",
                "AWS_REGION": "us-east-1",
                "MRL_SERVER__LISTENERS__GRPC": f"127.0.0.1:{self.core_grpc_port}",
                "MRL_SERVER__LISTENERS__INTERNAL": f"127.0.0.1:{self.internal_port}",
                # CI runners have little free disk; a node under the default 5 GiB is DEGRADED.
                "MRL_GATEWAY__MIN_DISK_FREE_BYTES": str(1 << 30),
            }
        )
        env.update(self.extra_env)
        return env

    def cli_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "MRL_SERVER": self.url,
                "MRL_LAUNCH_SECRET": self.secret,
                "MRL_CONFIG": str(self.work / "cli.toml"),
                "MRL_SEED_MODEL_DIR": str(
                    ROOT / "tests" / "fixtures" / "models" / ".cache" / "tiny-llama"
                ),
            }
        )
        return env

    def create_db(self) -> None:
        for sql in (
            f'DROP DATABASE IF EXISTS "{self.db_name}"',
            f'CREATE DATABASE "{self.db_name}"',
        ):
            subprocess.run(["psql", f"{PG}/masterrl", "-qc", sql], check=True)
        subprocess.run(
            [str(BIN / "mrl-server"), "migrate"],
            env=self.core_env(),
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def start_core(self) -> None:
        logfile = self.work / "core.log"
        seen = logfile.read_text().count('"event":"listening"') if logfile.exists() else 0
        with logfile.open("ab") as out:  # the child keeps its own descriptor
            self.core = subprocess.Popen(
                [str(BIN / "mrl-server")],
                env=self.core_env(),
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        def listening() -> bool:
            # A solo core picks its API port; it prints `{"event":"listening","port":…}`.
            lines = [
                line for line in logfile.read_text().splitlines() if '"event":"listening"' in line
            ]
            if len(lines) <= seen:
                return False
            port = json.loads(lines[-1])["port"]
            if self.api_link is None:
                self.api_link = Forwarder(self.api_port, port)
                self.grpc_link = Forwarder(self.grpc_port, self.core_grpc_port)
            self.api_link.target = port
            return True

        self.wait(listening, 90, "the core to listen")
        self.wait(self.ready, 90, "the core to answer")

    def ready(self) -> bool:
        try:
            return self.call("GET", "/engines")[0] == 200
        except (OSError, urllib.error.URLError):
            return False

    def stop_core(self, kill: bool = False) -> None:
        stop(self.core, kill)
        self.core = None

    def write_agent_config(self) -> Path:
        state = self.work / "agent-state"
        runtimes = state / "runtimes"
        runtimes.mkdir(parents=True, exist_ok=True)
        link = runtimes / f"uv-sha256-{sha256_file(TRL / 'uv.lock')}"
        if not link.exists():
            link.symlink_to(TRL)
        (self.work / "export").mkdir(exist_ok=True)
        (self.work / "launch-secret").write_text(self.secret)
        cfg = self.work / "agent.toml"
        allowed = [str(ROOT / "tests" / "fixtures"), str(self.work / "export")]
        cfg.write_text(
            f'state_dir = "{state}"\n'
            f"allowed_paths = {json.dumps(allowed)}\n"
            "[cache]\nmin_free_bytes = 1073741824\n"
            f'[transfer]\nserver_url = "{self.url}"\n'
            f'server_launch_secret_file = "{self.work / "launch-secret"}"\n'
        )
        return cfg

    def enroll_agent(self) -> None:
        cfg = self.write_agent_config()
        pool = self.api("POST", "/pools", {"name": "m1"})["id"]
        token = self.api("POST", f"/pools/{pool}/enrollment-tokens", {})["token"]
        subprocess.run(
            [
                str(BIN / "mrl-agent"),
                "--config",
                str(cfg),
                "enroll",
                "--force",
                "--server",
                f"127.0.0.1:{self.grpc_port}",
                "--token",
                token,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.pool = pool

    def start_agent(self) -> None:
        with (self.work / "agent.log").open("ab") as out:  # the child keeps its own descriptor
            self.agent = subprocess.Popen(
                [str(BIN / "mrl-agent"), "--config", str(self.work / "agent.toml"), "run"],
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        def online() -> bool:
            nodes = self.api("GET", f"/pools/{self.pool}/nodes")["items"]
            for n in nodes:
                if n["status"] == "ONLINE":
                    self.node_id = n["id"]
                    return True
            return False

        self.wait(online, 90, "the agent to come online")

    def stop_agent(self, kill: bool = False) -> None:
        stop(self.agent, kill)
        self.agent = None

    def up(self, engines: set[str]) -> None:
        """Database, core, enrolled agent, probed engines."""
        self.work.mkdir(parents=True, exist_ok=True)
        log(f"stack in {self.work} (db {self.db_name}, api {self.url})")
        if self.own_storage:
            self.start_storage()
        self.create_db()
        self.start_core()
        self.enroll_agent()
        self.start_agent()

        self.wait_for_engines(engines, 600)

    def wait_for_engines(self, engines: set[str], seconds: float, *, every: float = 1.0) -> None:
        def enabled() -> bool:
            ready = {
                engine["name"]
                for engine in self.api("GET", "/engines")["items"]
                if any(version["status"] == "ENABLED" for version in engine["versions"])
            }
            return engines <= ready

        self.wait(enabled, seconds, f"engines {', '.join(sorted(engines))} to be enabled", every)

    def down(self) -> None:
        """Stop the processes, then delete what the run left in the shared dev stack."""
        self.stop_agent()
        self.stop_core()
        if self.storage:
            subprocess.run(["docker", "rm", "-f", self.storage], check=False, capture_output=True)
            self.storage = None
        else:
            self.drop_org_files()
        subprocess.run(
            [
                "psql",
                f"{PG}/masterrl",
                "-qc",
                f'DROP DATABASE IF EXISTS "{self.db_name}" WITH (FORCE)',
            ],
            check=False,
            capture_output=True,
        )

    def drop_org_files(self) -> None:
        """Delete this database's orgs from the dev S3 bucket (models and checkpoints: GBs)."""
        orgs = subprocess.run(
            ["psql", self.db_url, "-Atc", "SELECT id FROM organizations"],
            check=False,
            capture_output=True,
            text=True,
        )
        seaweed = subprocess.run(
            [
                "docker",
                "ps",
                "-q",
                "--filter",
                "label=com.docker.compose.project=masterrl-dev",
                "--filter",
                "label=com.docker.compose.service=seaweedfs",
            ],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.split()
        ids = [public_id("org", line) for line in orgs.stdout.split() if line]
        if orgs.returncode != 0 or not seaweed or not ids:
            return
        script = "".join(f"fs.rm -r /buckets/masterrl-dev/orgs/{org}\n" for org in ids)
        subprocess.run(
            ["docker", "exec", "-i", seaweed[0], "weed", "shell"],
            input=script,
            check=False,
            capture_output=True,
            text=True,
        )

    def start_storage(self) -> None:
        """A private SeaweedFS (same image and S3 keys as the dev stack) with the bucket."""
        self.storage_port = free_port()
        name = self.storage = f"mrl-m1-s3-{self.db_name}"
        s3 = ROOT / "deploy" / "local" / "seaweedfs" / "s3.json"
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "-p",
                f"127.0.0.1:{self.storage_port}:8333",
                "-v",
                f"{s3}:/etc/seaweedfs/s3.json:ro",
                "chrislusf/seaweedfs:4.52",
                "server",
                "-dir=/data",
                "-ip.bind=0.0.0.0",
                "-s3",
                "-s3.config=/etc/seaweedfs/s3.json",
            ],
            check=True,
            capture_output=True,
        )

        def bucket() -> bool:
            r = subprocess.run(
                [
                    "docker",
                    "exec",
                    name,
                    "sh",
                    "-c",
                    "echo 's3.bucket.create -name masterrl-dev' | weed shell",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            return r.returncode == 0 and "error" not in (r.stdout + r.stderr).lower()

        self.wait(bucket, 120, "the private SeaweedFS bucket", every=2)

    @contextlib.contextmanager
    def paused_storage(self) -> Iterator[None]:
        """Freeze this stack's private object store and always thaw it."""
        name = self.storage
        if name is None:
            raise StackError("this stack has no private object store to pause")
        subprocess.run(["docker", "pause", name], check=True, capture_output=True)
        try:
            yield
        finally:
            subprocess.run(["docker", "unpause", name], check=True, capture_output=True)

    # ---- HTTP and CLI ----------------------------------------------------------------
    def api(
        self,
        method: str,
        path: str,
        body: object | None = None,
        key: str | None = None,
        ok: tuple[int, ...] = (200, 201, 202, 204),
    ) -> dict:
        status, data = self.call(method, path, body, key)
        if status not in ok:
            raise StackError(f"{method} {path} answered {status}: {json.dumps(data)[:2000]}")
        return data

    def call(
        self, method: str, path: str, body: object | None = None, key: str | None = None
    ) -> tuple[int, dict]:
        headers = {"x-mrl-launch-secret": self.secret}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["content-type"] = "application/json"
        if key:
            headers["idempotency-key"] = key
        req = urllib.request.Request(
            f"{self.url}/api/v1{path}", data=data, method=method, headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, {"body": raw.decode(errors="replace")}

    def cli(self, *args: str) -> str:
        r = subprocess.run(
            [str(BIN / "mrl"), *args],
            check=False,
            env=self.cli_env(),
            capture_output=True,
            text=True,
            timeout=900,
        )
        if r.returncode != 0:
            raise StackError(f"mrl {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
        return r.stdout

    def invariants(self) -> list[str]:
        """`just invariants` over this stack's database: the broken rules (empty: all hold)."""
        env = dict(os.environ, DATABASE_URL=self.db_url, MRL_DATABASE__URL=self.db_url)
        r = subprocess.run(
            ["just", "invariants"],
            check=False,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        lines = [line for line in r.stdout.splitlines() if line.strip()]
        if r.returncode == 0:
            return []
        if r.returncode == 1:
            return lines
        raise StackError(f"just invariants could not run:\n{r.stdout}\n{r.stderr}")

    def sql(self, query: str, **bindings: object) -> str:
        """Run SQL against this test's private database with psql variable bindings."""
        options = [arg for name, value in bindings.items() for arg in ("-v", f"{name}={value}")]
        return subprocess.run(
            ["psql", self.db_url, "-XAt", "-v", "ON_ERROR_STOP=1", *options],
            input=query,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def failure_ux(self, run: str) -> list[dict]:
        """What the API tells the user about each failed attempt of `run`: the failure class
        and sub-code, the reason (timeline) with its guidance entry (what happened, why, what
        to do), and estimate vs actual (`/resources`). `missing` names what isn't there."""
        timeline = self.api("GET", f"/runs/{run}/timeline?limit=200")["items"]
        reasons = [
            (e["payload"].get("epoch"), e["payload"].get("reason") or {})
            for e in timeline
            if e["type"] in ("job.retry_scheduled", "job.failed")
        ]
        res = self.api("GET", f"/runs/{run}/resources")
        out = []
        for a in self.api("GET", f"/runs/{run}/attempts")["items"]:
            if a["state"] not in {"EXITED_ERROR", "LOST"} and not a.get("failure_class"):
                continue
            # LoseLease fences the attempt by advancing the job epoch before retry or failure.
            job_epoch = a["epoch"] + 1 if a["state"] == "LOST" else a["epoch"]
            reason = next((r for epoch, r in reasons if epoch == job_epoch), {})
            code = reason.get("code") or a.get("failure_class") or ""
            entry = CATALOG.get(code) or CATALOG.get(code.split("/")[0])
            seen = {
                "attempt": a["attempt_no"],
                "failure_class": a.get("failure_class"),
                "sub_code": a.get("failure_sub_code"),
                "reason": code,
                "message": reason.get("message"),
                "guidance": entry["title"]
                if entry and entry.get("why") and entry.get("what_to_do")
                else None,
                "estimate": (res.get("estimate") or {}).get("verdict"),
                "actual_peaks": sum(p["attempt_id"] == a["id"] for p in res.get("actual") or []),
            }
            seen["missing"] = [k for k, v in seen.items() if v in (None, 0)]
            out.append(seen)
        return out

    def failures(self) -> list[dict]:
        """Every failed job or attempt in this stack's database, with its reason and the
        attempt's exit report failure, for the summary when a step does not hold."""
        query = (
            "SELECT coalesce(json_agg(f), '[]') FROM (SELECT j.kind, j.state, j.state_reason, "
            "a.attempt_no, a.failure_class, a.exit_report -> 'failure' AS failure FROM jobs j "
            "LEFT JOIN job_attempts a ON a.job_id = j.id "
            "WHERE j.state = 'FAILED' OR a.failure_class IS NOT NULL) f"
        )
        r = subprocess.run(
            ["psql", self.db_url, "-At", "-c", query], check=False, capture_output=True, text=True
        )
        return json.loads(r.stdout) if r.returncode == 0 else [{"psql": r.stderr.strip()}]

    # ---- waiting ---------------------------------------------------------------------
    @staticmethod
    def wait(check, seconds: float, what: str, every: float = 1.0):
        deadline = time.monotonic() + seconds
        last_error = None
        while time.monotonic() < deadline:
            try:
                got = check()
                if got:
                    return got
            except StackError as e:  # not there yet (a 404 while a row is being made)
                last_error = e
            time.sleep(every)
        raise StackError(
            f"timed out after {seconds:.0f} s waiting for {what}"
            + (f" (last error: {last_error})" if last_error else "")
        )

    def run_state(self, run: str) -> dict:
        return self.api("GET", f"/runs/{run}")

    def wait_run(self, run: str, states: set[str], seconds: float = 900) -> dict:
        def done():
            r = self.run_state(run)
            if r["state"] in states:
                return r
            if r["state"] in {"FAILED", "REJECTED", "CANCELLED", "COMPLETED"} - states:
                raise RuntimeError(
                    f"run {run} ended {r['state']}: {json.dumps(r.get('state_reason'))}"
                )
            return None

        return self.wait(done, seconds, f"run {run} to reach {sorted(states)}")

    def wait_job(self, job: str, seconds: float = 600) -> dict:
        def done():
            j = self.api("GET", f"/jobs/{job}")
            if j["state"] in {"FAILED", "REJECTED", "CANCELLED"}:
                raise RuntimeError(
                    f"job {job} ended {j['state']}: {json.dumps(j.get('state_reason'))}"
                )
            return j if j["state"] == "COMPLETED" else None

        return self.wait(done, seconds, f"job {job} to complete")

    def wait_version(self, mv: str, seconds: float = 600) -> dict:
        def done():
            v = self.api("GET", f"/model-versions/{mv}")
            if v["state"] == "INVALID":
                raise RuntimeError(
                    f"model version {mv} is INVALID: {json.dumps(v.get('state_reason'))}"
                )
            return v if v["state"] == "READY" else None

        return self.wait(done, seconds, f"model version {mv} to be READY")


def stop(proc: subprocess.Popen | None, kill: bool = False) -> None:
    """Stops a process and its group: SIGTERM and up to 30 s (SIGKILL when `kill`)."""
    if proc is None or proc.poll() is not None:
        return
    sig = signal.SIGKILL if kill else signal.SIGTERM
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


class Sse(threading.Thread):
    """Reads `GET /streams?topics=…` in the background; `events` holds `(event, data)` pairs."""

    def __init__(self, stack: Stack, topics: list[str]):
        super().__init__(daemon=True)
        self.url = f"{stack.url}/api/v1/streams?topics={','.join(topics)}"
        self.events: list[tuple[str, dict]] = []
        self.error: str | None = None
        self.secret = stack.secret

    def run(self) -> None:
        req = urllib.request.Request(self.url, headers={"x-mrl-launch-secret": self.secret})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                event, data = "message", []
                for raw in r:
                    line = raw.decode().rstrip("\n")
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].strip())
                    elif not line:
                        if data:
                            with contextlib.suppress(ValueError):
                                self.events.append((event, json.loads("\n".join(data))))
                        event, data = "message", []
        except (OSError, urllib.error.URLError) as e:
            self.error = str(e)

    def losses(self, run: str) -> list[tuple[int, float]]:
        """`train/loss` points `(step, value)` seen for `run`, in arrival order."""
        out = []
        for event, data in list(self.events):
            if event != "metrics":
                continue
            for r in data.get("runs", []):
                if r.get("run_id") != run:
                    continue
                for s in r.get("series", []):
                    if s.get("name") == "train/loss":
                        out.extend((int(p[0]), float(p[1])) for p in s.get("points", []))
        return out


def fresh_work(name: str) -> Path:
    root = ROOT / "target" / "m1"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-", dir=root))


class Forwarder:
    """Forwards TCP from `127.0.0.1:port` to `127.0.0.1:target`, one thread pair per
    connection. `drop(seconds)` closes every connection and refuses new ones for a while."""

    def __init__(self, port: int, target: int, upstream_host: str = "127.0.0.1"):
        self.target = target
        self.upstream_host = upstream_host
        self.refuse_until = 0.0
        self.lock = threading.Lock()
        self.open: list[socket.socket] = []
        self.listener = socket.create_server(("127.0.0.1", port))
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self) -> None:
        while True:
            client, _ = self.listener.accept()
            if time.monotonic() < self.refuse_until:
                client.close()
                continue
            try:
                upstream = socket.create_connection((self.upstream_host, self.target), timeout=5)
                upstream.settimeout(None)
            except OSError:
                client.close()
                continue
            with self.lock:
                if time.monotonic() < self.refuse_until:
                    client.close()
                    upstream.close()
                    continue
                self.open += [client, upstream]
            for a, b in ((client, upstream), (upstream, client)):
                threading.Thread(target=pump, args=(a, b), daemon=True).start()

    def drop(self, seconds: float) -> None:
        with self.lock:
            self.refuse_until = time.monotonic() + seconds
            for sock in self.open:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()
            self.open.clear()


def pump(a: socket.socket, b: socket.socket) -> None:
    with contextlib.suppress(OSError):
        while data := a.recv(65536):
            b.sendall(data)
    for sock in (a, b):
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
