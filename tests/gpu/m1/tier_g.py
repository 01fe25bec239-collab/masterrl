# /// script
# requires-python = ">=3.11"
# ///
"""Tier G for M1 on laptop A (Doc 28 §2, §7): the core runs here, the agent runs in WSL2 on the
laptop and is connected through the product's SSH transport (the core dials it).

Cases (`--case`, default all that fit `--vram`):
  lora     L2 Qwen2.5-0.5B-Instruct SFT LoRA, 240 steps on CUDA: cancel after a checkpoint,
           resume (loss continuity), COMPLETED, promote → merge → export on the laptop →
           vanilla Transformers load + generate on the laptop
  qlora    L2 Qwen2.5-0.5B-Instruct SFT QLoRA (4-bit), 100 steps → COMPLETED
  full     L1 SmolLM2-135M-Instruct SFT full fine-tune, 100 steps → COMPLETED
  oom      forced OOM on the 4 GB laptop: L2 full fine-tune; refused before start (MRL-CAP-280)
           or FAILED with an OOM class, and what the user is told
Every completed run records its peak memory and step time (calibration samples, P28
`estimator_calibration_samples`). `just invariants` must be clean after each case.

Before running (once per laptop; see the P31 handoff, "Items for the owner"):
  1. On the laptop (WSL2): a checkout at the same commit, `cargo build -p mrl-agent`,
     `uv sync` in `python/adapters/mrl-adapter-trl` (CUDA 13 torch), an SSH server, and the
     Mac's SSH key in `~/.ssh/authorized_keys`.
  2. Here: `just dev`, `cargo build -p mrl-server -p mrl-cli --bins`, the Hub reachable.
Then:
    uv run --script tests/gpu/m1/tier_g.py --ssh-host laptop-a --lan-ip 192.168.1.20 \\
        --remote-checkout /home/me/Master_RL --vram 6 [--case lora --case qlora]

The script prints the laptop's `agent.toml` and the enroll command and waits for the machine.
Writes `target/m1/tier-g-<time>/summary.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e2e" / "m1"))
from e2e1 import GENERATE, Run, project_of, submission  # pyright: ignore[reportMissingImports]  (on sys.path above)
from stack import (  # pyright: ignore[reportMissingImports]  (on sys.path above)
    ROOT,
    SECRET,
    Stack,
    StackError,
    fresh_work,
    log,
    sha256_file,
)

AGENT_PORT = 7443


def pinned(level: str) -> tuple[str, str]:
    """`(repo, revision)` of a level in tests/fixtures/models/test-models.yaml."""
    text = (ROOT / "tests" / "fixtures" / "models" / "test-models.yaml").read_text()
    for block in text.split("  - level: ")[1:]:
        if block.startswith(level):
            repo = re.search(r"^\s+repo: (\S+)", block, re.M)
            rev = re.search(r"^\s+revision: (\S+)", block, re.M)
            if repo and rev:
                return repo.group(1), rev.group(1)
    raise StackError(f"no {level} model in test-models.yaml")


class TierG:
    def __init__(self, stack: Stack, run: Run, args: argparse.Namespace):
        self.stack, self.run, self.args = stack, run, args
        self.prj = ""
        self.dsv = ""

    def ssh(self, command: str, timeout: int = 900) -> str:
        r = subprocess.run(
            ["ssh", self.args.ssh_host, command],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if r.returncode != 0:
            raise StackError(f"ssh {self.args.ssh_host} {command!r} failed:\n{r.stderr[-2000:]}")
        return r.stdout

    def connect(self) -> None:
        """Pool, SSH host key, a token that names the laptop's SSH endpoint; the owner enrolls."""
        s, a = self.stack, self.args
        pool = s.api("POST", "/pools", {"name": "tier-g"})["id"]
        s.pool = pool
        endpoint = {
            "kind": "ssh",
            "host": a.ssh_host,
            "port": None,
            "user": None,
            "agent_port": AGENT_PORT,
            "key_secret": None,
        }
        token = s.api("POST", f"/pools/{pool}/enrollment-tokens", {"endpoint": endpoint})["token"]
        lock = sha256_file(ROOT / "python" / "adapters" / "mrl-adapter-trl" / "uv.lock")
        rc = a.remote_checkout
        print(
            "\n--- On laptop A (WSL2), in a terminal ---\n"
            f"mkdir -p ~/mrl-tier-g/state/runtimes && echo {SECRET} > ~/mrl-tier-g/launch-secret\n"
            f"ln -sfn {rc}/python/adapters/mrl-adapter-trl "
            f"~/mrl-tier-g/state/runtimes/uv-sha256-{lock}\n"
            "cat > ~/mrl-tier-g/agent.toml <<EOF\n"
            'state_dir = "$HOME/mrl-tier-g/state"\n'
            f'allowed_paths = ["{a.remote_export}"]\n'
            "[transfer]\n"
            f'server_url = "http://{a.lan_ip}:{s.api_port}"\n'
            'server_launch_secret_file = "$HOME/mrl-tier-g/launch-secret"\n'
            "[gateway]\n"
            f'listen = "127.0.0.1:{AGENT_PORT}"\n'
            "EOF\n"
            f"{rc}/target/debug/mrl-agent --config ~/mrl-tier-g/agent.toml enroll "
            f"--listen 127.0.0.1:{AGENT_PORT} --token {token} && "
            f"{rc}/target/debug/mrl-agent --config ~/mrl-tier-g/agent.toml run\n"
            "--- waiting for the machine (the core dials it over SSH) ---\n",
            flush=True,
        )

        def online() -> bool:
            for n in s.api("GET", f"/pools/{pool}/nodes")["items"]:
                if n["status"] == "ONLINE":
                    s.node_id = n["id"]
                    return True
            return False

        s.wait(online, 1800, "laptop A to come online over SSH", every=5)
        node = s.api("GET", f"/nodes/{s.node_id}")
        gpus = [(g.get("model"), g.get("vram_bytes")) for g in node.get("gpus", [])]
        self.run.step("connect", node=s.node_id, transport=node.get("transport"), gpus=gpus)

        def probed() -> bool:
            versions = [v for e in s.api("GET", "/engines")["items"] for v in e.get("versions", [])]
            return bool(versions) and not any(v["status"] == "PROBING" for v in versions)

        s.wait(probed, 1800, "the engines to be probed on the laptop", every=5)

    def prepare(self) -> None:
        """Seed (project, datasets) and import the pinned L1/L2 models from the Hub."""
        s = self.stack
        s.cli("dev", "seed")
        self.prj = project_of(s)
        self.dsv = next(
            v["id"]
            for d in s.api("GET", f"/projects/{self.prj}/datasets")["items"]
            for v in s.api("GET", f"/datasets/{d['id']}/versions")["items"]
            if v.get("schema_id") == "sft.messages.v1" and v["state"] == "READY"
        )
        self.models = {}
        for level in ("L1", "L2"):
            repo, rev = pinned(level)
            body = {
                "name": repo.split("/")[-1],
                "source": {"kind": "hub", "repo": repo, "revision": rev},
            }
            mv = s.wait_version(
                s.api("POST", f"/projects/{self.prj}/models:import", body)["id"], 3600
            )
            lic = mv["license"]
            if lic.get("sha256") and not lic.get("acknowledged"):
                s.api(
                    "POST",
                    f"/model-versions/{mv['id']}:acknowledge-license",
                    {"license_sha256": lic["sha256"]},
                )
            self.models[level] = mv["id"]
        self.run.step("models", **self.models)

    def sub(self, level: str, name: str, steps: int, **engine) -> dict:
        sub = submission(self.models[level], self.dsv)
        sub["name"] = f"tier-g-{name}"
        sub["resources"]["roles"][0].update(gpu_count=1, mem_bytes=8 << 30)
        sub["config"]["engine"].update(max_steps=steps, save_steps=max(10, steps // 4), **engine)
        return sub

    def calibration(self, run: str) -> dict:
        """Peak memory, step time and the calibration samples of a completed run."""
        s = self.stack
        res = s.api("GET", f"/runs/{run}/resources")
        attempts = s.api("GET", f"/runs/{run}/attempts")["items"]
        last = attempts[-1]
        r = subprocess.run(
            ["psql", s.db_url, "-At", "-c", "SELECT count(*) FROM estimator_calibration_samples"],
            check=True,
            capture_output=True,
            text=True,
        )
        started, ended = last.get("started_at"), last.get("ended_at")
        secs = None
        if started and ended:
            secs = (
                dt.datetime.fromisoformat(ended) - dt.datetime.fromisoformat(started)
            ).total_seconds()
        steps = last.get("last_step") or 0
        return {
            "peak_gib": max((p["peak_gib"] for p in res.get("actual", [])), default=None),
            "estimate": res.get("estimate"),
            "seconds_per_step": round(secs / steps, 3) if secs and steps else None,
            "calibration_samples": int(r.stdout.strip() or 0),
        }

    def completes(self, sub: dict) -> dict:
        s = self.stack
        run = s.api("POST", f"/projects/{self.prj}/runs", sub, key=str(uuid.uuid4()))
        if run["state"] != "QUEUED":
            raise StackError(
                f"{sub['name']}: submit answered {run['state']}: {run.get('state_reason')}"
            )
        done = s.wait_run(run["id"], {"COMPLETED"}, 7200)
        return {"run": run["id"], **self.calibration(done["id"])}

    # ---- cases -----------------------------------------------------------------------
    def lora(self) -> dict:
        rid, latest, latest_step, ref = self.run.train_and_cancel(
            self.prj, self.sub("L2", "lora", 240)
        )
        done = self.run.resume(rid, latest, latest_step, ref)  # vs the same-seed reference
        s = self.stack
        adapter = s.wait_version(
            s.api("POST", f"/checkpoints/{done['final_checkpoint_id']}:promote")["id"]
        )
        merged = s.wait_version(
            s.api("POST", f"/model-versions/{adapter['id']}:merge-adapter", {})["id"]
        )
        dest = f"{self.args.remote_export}/tier-g-{uuid.uuid4().hex[:8]}"
        target = {"kind": "node_path", "path": dest, "node_id": s.node_id}
        s.wait_job(
            s.api("POST", f"/model-versions/{merged['id']}:export", {"target": target})["job_id"]
        )
        py = shlex.quote(self.args.remote_python)
        text = self.ssh(f"{py} -c {shlex.quote(GENERATE)} {shlex.quote(dest)}")
        return {
            "resumed_run": done["id"],
            "generated": text.strip(),
            **self.calibration(done["id"]),
        }

    def qlora(self) -> dict:
        sub = self.sub("L2", "qlora", 100)
        sub["config"]["common"] = {"update": {"strategy": "qlora"}}
        return self.completes(sub)

    def full(self) -> dict:
        sub = self.sub("L1", "full", 100)
        sub["config"]["preset"] = "sft-full"
        return self.completes(sub)

    def oom(self) -> dict:
        sub = self.sub("L2", "oom", 50, per_device_train_batch_size=16, max_length=2048)
        sub["config"]["preset"] = "sft-full"
        s = self.stack
        run = s.api("POST", f"/projects/{self.prj}/runs", sub, key=str(uuid.uuid4()))
        if run["state"] == "REJECTED":
            reason = run.get("state_reason") or {}
            if reason.get("code") != "MRL-CAP-280":
                raise StackError(f"refused with {reason.get('code')}, not MRL-CAP-280")
            return {
                "outcome": "refused before start",
                "code": reason["code"],
                "message": reason.get("message"),
            }
        end = s.wait(
            lambda: (r := s.run_state(run["id"]))["state"] in {"FAILED", "COMPLETED"} and r,
            3600,
            "the OOM run to end",
        )
        if end["state"] != "FAILED" or not str(end.get("failure_class", "")).startswith("OOM"):
            raise StackError(
                f"the run ended {end['state']} ({end.get('failure_class')}), not an OOM"
            )
        return {
            "outcome": "failed",
            "failure_class": end["failure_class"],
            "reason": end.get("state_reason"),
            **self.calibration(run["id"]),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh-host", required=True, help="SSH host or ~/.ssh/config alias of laptop A")
    ap.add_argument("--lan-ip", required=True, help="this Mac's address the laptop reaches")
    ap.add_argument("--remote-checkout", required=True, help="the checkout's path in WSL2")
    ap.add_argument("--remote-python", default="", help="python with transformers on the laptop")
    ap.add_argument("--remote-export", default="/tmp/mrl-tier-g-export")
    ap.add_argument("--vram", type=int, choices=(4, 6), required=True, help="the laptop's GPU GiB")
    ap.add_argument("--case", action="append", choices=("lora", "qlora", "full", "oom"))
    args = ap.parse_args()
    args.remote_python = args.remote_python or (
        f"{args.remote_checkout}/python/adapters/mrl-adapter-trl/.venv/bin/python"
    )
    cases = args.case or (["lora", "qlora", "full"] if args.vram == 6 else ["full", "oom"])
    work = fresh_work("tier-g")
    known = work / "known_hosts"
    scan = subprocess.run(
        ["ssh-keyscan", args.ssh_host], check=True, capture_output=True, text=True
    )
    known.write_text(scan.stdout)
    shown = subprocess.run(
        ["ssh-keygen", "-lf", str(known)], check=True, capture_output=True, text=True
    )
    print(f"Host keys of {args.ssh_host} (check them against the laptop):\n{shown.stdout}")
    stack = Stack(
        work=work,
        db_name=f"mrl_tierg_{uuid.uuid4().hex[:8]}",
        bind="0.0.0.0",
        extra_env={"MRL_GATEWAY__KNOWN_HOSTS": str(known)},
    )
    run = Run(stack)
    summary = {"work": str(work), "vram": args.vram, "cases": {}}
    ok = True
    try:
        stack.work.mkdir(parents=True, exist_ok=True)
        stack.create_db()
        stack.start_core()
        g = TierG(stack, run, args)
        g.connect()
        g.prepare()
        for name in cases:
            t = time.monotonic()
            try:
                facts = getattr(g, name)()
                broken = stack.invariants()
                facts.update(invariants=broken or "clean", passed=not broken)
            except (StackError, RuntimeError, KeyError, StopIteration) as e:
                facts = {"error": f"{type(e).__name__}: {e}", "passed": False}
            facts["seconds"] = round(time.monotonic() - t, 1)
            summary["cases"][name] = facts
            ok &= facts["passed"]
            log(f"{'PASS' if facts['passed'] else 'FAIL'} {name} {json.dumps(facts)}")
    except StackError as e:
        summary["error"], ok = str(e), False
        log(f"FAIL setup: {e}")
    finally:
        summary["ok"], summary["steps"] = ok, run.summary["steps"]
        (work / "summary.json").write_text(json.dumps(summary, indent=2))
        stack.down()
    log(f"tier G {'PASS' if ok else 'FAIL'}; {work / 'summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
