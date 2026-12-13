# /// script
# requires-python = ">=3.11"
# ///
"""M1 chaos suite on real binaries (TRL SFT LoRA on CPU, tiny-llama), one stack with a
private SeaweedFS. Each case breaks something mid-run, the run must recover (by itself, or
through `:resume` where the platform hands the decision to the user), and `just invariants`
must be clean afterwards. Failed attempts are checked for what the user is told (`ux`).

    uv run --script tests/chaos/chaos.py [--case NAME ...] [--keep]

Cases: worker_kill, agent_kill, core_kill, reboot, link_drop, corrupt_checkpoint,
storage_pause, cancel_during_upload. A forced GPU OOM needs the 4 GB laptop (tests/gpu/m1).
Writes `target/m1/chaos-<time>/summary.json`.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import json
import os
import signal
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e" / "m1"))
from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]  (on sys.path above)
from stack import Stack, StackError, db_id, fresh_work, log  # pyright: ignore[reportMissingImports]  (on sys.path above)

STEPS = 150
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "REJECTED"}


class Chaos:
    def __init__(self, stack: Stack, run: Run, prj: str, mv: str, dsv: str):
        self.stack, self.run, self.prj, self.mv, self.dsv = stack, run, prj, mv, dsv

    # ---- helpers ---------------------------------------------------------------------
    def submit(self, name: str) -> str:
        sub = submission(self.mv, self.dsv)
        sub["name"] = f"chaos-{name}"
        sub["config"]["engine"]["max_steps"] = STEPS
        # As the wizard does: the check records the estimate `/resources` compares against.
        checked = self.stack.api("POST", f"/projects/{self.prj}/runs:validate", sub)
        if not checked["ok"]:
            raise StackError(f"{name}: validate found errors: {checked['issues']}")
        run = self.stack.api("POST", f"/projects/{self.prj}/runs", sub, key=str(uuid.uuid4()))
        if run["state"] != "QUEUED":
            raise StackError(f"{name}: submit answered {run['state']}: {run.get('state_reason')}")
        return run["id"]

    def committed(self, run: str, at_least: int = 1) -> list[dict]:
        def enough():
            c = [c for c in self.run.checkpoints(run) if c["state"] == "COMMITTED"]
            return c if len(c) >= at_least else None

        return self.stack.wait(enough, 900, f"{at_least} COMMITTED checkpoint(s) of {run}")

    def settle(self, run: str, seconds: float = 1200) -> dict:
        return self.stack.wait(
            lambda: (r := self.stack.run_state(run))["state"] in TERMINAL and r,
            seconds,
            f"run {run} to finish",
        )

    def recover(self, run: str, allow_resume: bool, timeout: float = 1200) -> dict:
        """The run's outcome: COMPLETED by itself, or (when allowed) after `:resume`."""
        end = self.settle(run, timeout)
        facts = {
            "ended": end["state"],
            "failure_class": end.get("failure_class"),
            "ux": self.stack.failure_ux(run),
        }
        if end["state"] != "COMPLETED":
            if not allow_resume:
                raise StackError(f"{run} ended {end['state']}: {end.get('state_reason')}")
            child = self.stack.api("POST", f"/runs/{run}:resume", key=str(uuid.uuid4()))["id"]
            end = self.settle(child)
            if end["state"] != "COMPLETED":
                raise StackError(f"resumed {child} ended {end['state']}: {end.get('state_reason')}")
            facts["resumed_as"] = child
            facts["ux"].extend(self.stack.failure_ux(child))
        facts["attempts"] = [
            (a["attempt_no"], a["state"], a.get("failure_class"))
            for a in self.stack.api("GET", f"/runs/{run}/attempts")["items"]
        ]
        return facts

    @staticmethod
    def worker_alive(pid: int, start: int) -> bool:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart=", "-o", "state="],
            capture_output=True,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
            check=False,
        )
        value = result.stdout.strip()
        if not value or value[25:].strip().startswith("Z"):
            return False
        return int(time.mktime(time.strptime(value[:24], "%a %b %d %H:%M:%S %Y"))) == start

    def worker_pids(self, run: str) -> list[tuple[int, int]]:
        attempts = self.stack.api("GET", f"/runs/{run}/attempts")["items"]
        live = {a["id"] for a in attempts if a["state"] == "RUNNING"}
        workers = []
        for record in (self.stack.work / "agent-state" / "jobs").glob("*/attempt.json"):
            saved = json.loads(record.read_text())
            if saved["spec"]["attempt"]["attempt_id"] not in live:
                continue
            for worker in saved["workers"]:
                identity = worker["identity"]
                if identity["kind"] == "pid":
                    pid, start = identity["pid"], identity["start_time"]
                    if self.worker_alive(pid, start):
                        workers.append((pid, start))
        if not workers:
            raise StackError(f"{run} has no identifiable live worker to kill")
        return workers

    def kill_workers(self, workers: list[tuple[int, int]]) -> int:
        killed = []
        for pid, start in workers:
            if self.worker_alive(pid, start):
                os.kill(pid, signal.SIGKILL)
                killed.append((pid, start))
        if not killed:
            raise StackError("all intended workers exited before fault injection")
        self.stack.wait(
            lambda: not any(self.worker_alive(pid, start) for pid, start in killed),
            30,
            "the signalled workers to exit",
        )
        return len(killed)

    # ---- cases -----------------------------------------------------------------------
    def worker_kill(self) -> dict:
        run = self.submit("worker-kill")
        self.committed(run)
        killed = self.kill_workers(self.worker_pids(run))
        return {"killed_workers": killed, **self.recover(run, allow_resume=True)}

    def agent_kill(self) -> dict:
        run = self.submit("agent-kill")
        self.committed(run)
        os.kill(self.stack.agent.pid, signal.SIGKILL)  # the agent only; its workers keep going
        self.stack.agent.wait()
        time.sleep(3)
        self.stack.start_agent()
        try:
            return self.recover(run, allow_resume=False, timeout=300)
        except StackError as error:
            decisions = self.stack.sql(
                "SELECT c.seq, c.result FROM agent_commands c "
                "JOIN job_attempts a ON a.id = c.attempt_id JOIN jobs j ON j.id = a.job_id "
                "WHERE j.run_id = :'run' AND c.kind = 'CheckpointDecision' AND c.state = 'FAILED'",
                run=db_id(run),
            )
            raise StackError(f"{error}. Failed checkpoint decisions: {decisions}") from error

    def core_kill(self) -> dict:
        run = self.submit("core-kill")
        self.committed(run)
        self.stack.stop_core(kill=True)
        time.sleep(3)
        self.stack.start_core()
        return self.recover(run, allow_resume=False)

    def reboot(self) -> dict:
        """The agent service stops with everything it started, then starts again."""
        run = self.submit("reboot")
        self.committed(run)
        workers = self.worker_pids(run)
        self.stack.stop_agent(kill=True)
        self.kill_workers(workers)
        time.sleep(5)
        self.stack.start_agent()
        return self.recover(run, allow_resume=True)

    def link_drop(self) -> dict:
        run = self.submit("link-drop")
        self.committed(run)
        self.stack.grpc_link.drop(20)
        return self.recover(run, allow_resume=False)

    def corrupt_checkpoint(self) -> dict:
        """Bytes of the latest COMMITTED checkpoint change in storage: a full check marks it
        CORRUPT, the run falls back to the one before, and resume starts there."""
        run = self.submit("corrupt")
        two = self.committed(run, 2)
        self.stack.api("POST", f"/runs/{run}:cancel")
        self.settle(run)
        latest = self.stack.run_state(run)["latest_committed_checkpoint_id"]
        key = self.object_key(latest)
        s3_put(self.stack.storage_port, "masterrl-dev", key, b"not the checkpoint any more")
        child = self.stack.api("POST", f"/runs/{run}:resume", key=str(uuid.uuid4()))
        checked = self.stack.api("GET", f"/checkpoints/{latest}")
        if checked["state"] != "CORRUPT":
            raise StackError(f"the changed checkpoint is {checked['state']}")
        fallback = self.stack.run_state(run)["latest_committed_checkpoint_id"]
        if fallback in (None, latest) or child["parent_checkpoint_id"] != fallback:
            raise StackError(
                f"resume selected {child['parent_checkpoint_id']}, expected {fallback}"
            )
        end = self.settle(child["id"])
        if end["state"] != "COMPLETED":
            raise StackError(
                f"resumed {child['id']} ended {end['state']}: {end.get('state_reason')}"
            )
        return {
            "committed_before": len(two),
            "corrupted": latest,
            "corrupt_reason": checked.get("corrupt_reason"),
            "resumed_from": fallback,
            "resumed_as": child["id"],
            "ux": self.stack.failure_ux(run) + self.stack.failure_ux(child["id"]),
        }

    def storage_pause(self) -> dict:
        run = self.submit("storage-pause")
        self.committed(run)
        with self.stack.paused_storage():
            time.sleep(30)
        return self.recover(run, allow_resume=False)

    def cancel_during_upload(self) -> dict:
        """Cancel while a checkpoint is still being saved: it is never COMMITTED."""
        run = self.submit("cancel-upload")
        self.committed(run)
        with self.stack.paused_storage():
            writing = self.stack.wait(
                lambda: [c for c in self.run.checkpoints(run) if c["state"] == "WRITING"],
                900,
                "a checkpoint being saved",
                every=0.1,
            )
            self.stack.api("POST", f"/runs/{run}:cancel")
        end = self.settle(run, 300)
        if end["state"] != "CANCELLED":
            raise StackError(f"the cancelled run is {end['state']}")
        caught = writing[0]["id"]
        after = self.stack.api("GET", f"/checkpoints/{caught}")
        # Nothing of this run is committed after its cancel was asked for.
        late = self.stack.sql(
            "SELECT count(*) FROM checkpoints c JOIN runs r ON r.id = c.run_id "
            "JOIN jobs j ON j.run_id = r.id JOIN outbox_events e ON e.aggregate_id = j.id "
            "AND e.type = 'job.cancel_requested' "
            "WHERE r.name = :'name' AND c.committed_at > e.created_at",
            name="chaos-cancel-upload",
        )
        if after["state"] == "COMMITTED" or late != "0":
            raise StackError(f"{late} checkpoint(s) were committed after the cancel")
        return {
            "caught": caught,
            "caught_state_then": writing[0]["state"],
            "caught_state_now": after["state"],
            "ux": self.stack.failure_ux(run),
        }

    def object_key(self, ckpt: str) -> str:
        """The stored object of one data file of checkpoint `ckpt`."""
        info = self.stack.api("GET", f"/checkpoints/{ckpt}")
        path = next(f["path"] for f in info["files"] if f["role"] != "manifest")
        key = self.stack.sql(
            "SELECT object_key FROM checkpoint_files WHERE path = :'path' "
            "AND object_key LIKE '%/checkpoints/' || :'checkpoint' || '/%' LIMIT 1",
            path=path,
            checkpoint=ckpt,
        )
        if not key:
            raise StackError(f"no stored object for {ckpt}/{path}")
        return key


def s3_put(port: int, bucket: str, key: str, body: bytes) -> None:
    """A SigV4-signed PUT to the private SeaweedFS (dev keys), path-style."""
    host = f"127.0.0.1:{port}"
    path = f"/{bucket}/" + urllib.parse.quote(key, safe="/-_.~")
    now = datetime.datetime.now(datetime.UTC)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    payload = hashlib.sha256(body).hexdigest()
    signed = "host;x-amz-content-sha256;x-amz-date"
    headers = f"host:{host}\nx-amz-content-sha256:{payload}\nx-amz-date:{amz}\n"
    canonical = f"PUT\n{path}\n\n{headers}\n{signed}\n{payload}"
    scope = f"{day}/us-east-1/s3/aws4_request"
    to_sign = f"AWS4-HMAC-SHA256\n{amz}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    k = b"AWS4mrl-dev-only"
    for part in (day, "us-east-1", "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    auth = f"AWS4-HMAC-SHA256 Credential=mrl-dev/{scope}, SignedHeaders={signed}, Signature={sig}"
    req = urllib.request.Request(
        f"http://{host}{path}",
        data=body,
        method="PUT",
        headers={"Authorization": auth, "x-amz-date": amz, "x-amz-content-sha256": payload},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 200:
            raise StackError(f"S3 PUT {key} answered {r.status}")


CASES = [
    "worker_kill",
    "agent_kill",
    "core_kill",
    "reboot",
    "link_drop",
    "corrupt_checkpoint",
    "storage_pause",
    "cancel_during_upload",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", choices=CASES, help="run only these cases")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--strict-ux", action="store_true", help="fail a case whose failure UX misses a field"
    )
    args = ap.parse_args()
    stack = Stack(
        work=fresh_work("chaos"), db_name=f"mrl_chaos_{uuid.uuid4().hex[:8]}", own_storage=True
    )
    e2e = Run(stack)
    summary: dict = {"work": str(stack.work), "cases": {}}
    ok = True
    try:
        stack.up({"trl"})
        chaos = Chaos(stack, e2e, *e2e.seed())
        for name in args.case or CASES:
            t = time.monotonic()
            try:
                facts = getattr(chaos, name)()
                broken = stack.invariants()
                facts["invariants"] = broken or "clean"
                gaps = sorted({m for u in facts.get("ux", []) for m in u["missing"]})
                facts["ux_missing"] = gaps
                passed = not broken and not (args.strict_ux and gaps)
            except (StackError, RuntimeError, KeyError, StopIteration) as e:
                facts, passed = (
                    {"error": f"{type(e).__name__}: {e}", "invariants": stack.invariants()},
                    False,
                )
            facts.update(passed=passed, seconds=round(time.monotonic() - t, 1))
            summary["cases"][name] = facts
            ok &= passed
            log(f"{'PASS' if passed else 'FAIL'} {name} {json.dumps(facts)}")
    except StackError as e:
        summary["error"], ok = str(e), False
        log(f"FAIL setup: {e}")
    finally:
        summary["ok"] = ok
        (stack.work / "summary.json").write_text(json.dumps(summary, indent=2))
        if not args.keep:
            stack.down()
    log(f"chaos {'PASS' if ok else 'FAIL'}; {stack.work / 'summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
