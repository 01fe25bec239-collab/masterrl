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
  oom      forced OOM on the 4 GB laptop by reserving test GPU memory after preflight
  link_drop  cut the core's SSH connection past lease expiry and check recovery and failure UX
Every completed run records its peak memory and step time (calibration samples, P28
`estimator_calibration_samples`). `just invariants` must be clean after each case.

Before running (once per laptop; see the P31 handoff, "Items for the owner"):
  1. On the laptop (WSL2): a checkout at the same commit, `cargo build -p mrl-agent`,
     `cargo build -p mrl-cli`, and `uv sync` in `python/adapters/mrl-adapter-trl` (CUDA 13 torch).
     Start SSH and authorize the Mac's key in `~/.ssh/authorized_keys`.
  2. Here: `just dev`, `cargo build -p mrl-server -p mrl-cli --bins`, the Hub reachable.
Then:
    uv run --script tests/gpu/m1/tier_g.py --ssh-host laptop-a \\
        --host-fingerprint SHA256:... --remote-checkout /home/me/Master_RL --vram 6

The script enrolls an isolated agent over SSH and stops it when the cases finish.
Writes `target/m1/tier-g-<time>/summary.json`.
"""

from __future__ import annotations

import argparse
import contextlib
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
    Forwarder,
    Stack,
    StackError,
    db_id,
    free_port,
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
        self.remote_agent: subprocess.Popen | None = None
        self.transfer: subprocess.Popen | None = None

    def ssh(self, command: str, timeout: int = 900) -> str:
        r = subprocess.run(
            ["ssh", "-o", "StrictHostKeyChecking=yes", self.args.ssh_host, command],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if r.returncode != 0:
            raise StackError(f"ssh {self.args.ssh_host} failed:\n{r.stderr[-2000:]}")
        return r.stdout

    def connect(self) -> None:
        """Pool, SSH host key, a token that names the laptop's SSH endpoint; the owner enrolls."""
        s, a = self.stack, self.args
        pool = s.api("POST", "/pools", {"name": "tier-g"})["id"]
        s.pool = pool
        endpoint = {
            "kind": "ssh",
            "host": "127.0.0.1",
            "port": self.args.proxy_port,
            "user": a.ssh_user,
            "agent_port": AGENT_PORT,
            "key_secret": None,
        }
        token = s.api("POST", f"/pools/{pool}/enrollment-tokens", {"endpoint": endpoint})["token"]
        lock = sha256_file(ROOT / "python" / "adapters" / "mrl-adapter-trl" / "uv.lock")
        home = self.ssh('printf %s "$HOME"')
        state = f"{home}/mrl-tier-g/{s.db_name}"
        self.remote_state = state
        rc = a.remote_checkout
        fixture = f"{rc}/tests/fixtures/models/.cache/tiny-llama"
        self.transfer = subprocess.Popen(
            [
                "ssh",
                "-NT",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-R",
                f"127.0.0.1:{s.api_port}:127.0.0.1:{s.api_port}",
                a.ssh_host,
            ]
        )
        torl = f"{rc}/python/adapters/mrl-adapter-trl"
        cfg = (
            f"state_dir = {json.dumps(state)}\n"
            f"allowed_paths = {json.dumps([fixture, a.remote_export])}\n"
            f'[transfer]\nserver_url = "http://127.0.0.1:{s.api_port}"\n'
            f"server_launch_secret_file = {json.dumps(state + '/launch-secret')}\n"
            f'[gateway]\ntransport = "ssh"\nlisten = "127.0.0.1:{AGENT_PORT}"\n'
        )
        self.ssh(
            f"umask 077 && mkdir -p {shlex.quote(state + '/runtimes')}"
            f" {shlex.quote(a.remote_export)}"
            f" && ln -s {shlex.quote(torl)} {shlex.quote(state + '/runtimes/uv-sha256-' + lock)}"
            f" && printf %s {shlex.quote(s.secret)} > {shlex.quote(state + '/launch-secret')}"
            f" && printf %s {shlex.quote(cfg)} > {shlex.quote(state + '/agent.toml')}"
        )
        agent = shlex.quote(f"{rc}/target/debug/mrl-agent")
        config = shlex.quote(f"{state}/agent.toml")
        command = (
            f"{agent} --config {config} enroll --listen 127.0.0.1:{AGENT_PORT} "
            f"--transport ssh --token {shlex.quote(token)} && "
            f"echo $$ > {shlex.quote(state + '/agent.pid')} && exec {agent} --config {config} run"
        )
        with (s.work / "remote-agent.log").open("wb") as out:
            self.remote_agent = subprocess.Popen(
                ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", a.ssh_host, command],
                stdout=out,
                stderr=subprocess.STDOUT,
            )

        def online() -> bool:
            if self.remote_agent is None or self.remote_agent.poll() is not None:
                raise RuntimeError("remote agent exited, see remote-agent.log")
            if self.transfer is None or self.transfer.poll() is not None:
                raise RuntimeError("SSH transfer tunnel exited")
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
        rc = self.args.remote_checkout
        state = self.remote_state
        self.ssh(
            f"cd {shlex.quote(rc)} && uv run --locked python tools/fixtures/make_fixtures.py"
            f" && MRL_SERVER={shlex.quote(s.url)} MRL_CONFIG={shlex.quote(state + '/cli.toml')}"
            f" MRL_SEED_MODEL_DIR={shlex.quote(rc + '/tests/fixtures/models/.cache/tiny-llama')}"
            f" MRL_LAUNCH_SECRET=$(cat {shlex.quote(state + '/launch-secret')})"
            f" {shlex.quote(rc + '/target/debug/mrl')} dev seed"
        )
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
        last = s.api("GET", f"/runs/{run}/attempts")["items"][-1]
        attempt = last["id"]
        q = (
            "SELECT coalesce(c.global_step, 0), EXISTS "
            "(SELECT 1 FROM estimator_calibration_samples s "
            "WHERE s.attempt_id = a.id) FROM job_attempts a LEFT JOIN checkpoints c "
            "ON c.id = a.resume_from_checkpoint_id WHERE a.id = :'attempt'"
        )

        def sample():
            res = s.api("GET", f"/runs/{run}/resources")
            peaks = [
                p["peak_gib"]
                for p in res.get("actual", [])
                if p["attempt_id"] == attempt
                and p["device"]
                and p["signal"] in {"process_peak", "torch_reserved_peak", "torch_allocated_peak"}
            ]
            offset, found = (
                subprocess.run(
                    [
                        "psql",
                        s.db_url,
                        "-XAt",
                        "-v",
                        "ON_ERROR_STOP=1",
                        "-v",
                        f"attempt={db_id(attempt)}",
                    ],
                    input=q,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                .stdout.strip()
                .split("|")
            )
            if found == "t" and peaks and res.get("estimate"):
                return int(offset), max(peaks), res["estimate"]
            return None

        offset, peak, estimate = s.wait(sample, 90, f"calibration sample for {attempt}")
        started, ended = last.get("started_at"), last.get("ended_at")
        steps = (last.get("last_step") or 0) - offset
        if not started or not ended or steps <= 0:
            raise StackError(f"{attempt} is missing timing or its executed step count")
        seconds = (
            dt.datetime.fromisoformat(ended) - dt.datetime.fromisoformat(started)
        ).total_seconds()
        return {
            "peak_gib": peak,
            "estimate": estimate,
            "seconds_per_step": seconds / steps,
            "attempt": attempt,
        }

    def completes(self, sub: dict) -> dict:
        s = self.stack
        checked = s.api("POST", f"/projects/{self.prj}/runs:validate", sub)
        if not checked["ok"] or not checked.get("estimate", {}).get("estimate_id"):
            raise StackError(f"preflight did not measure {sub['name']}: {checked.get('issues')}")
        run = s.api("POST", f"/projects/{self.prj}/runs", sub, key=str(uuid.uuid4()))
        if run["state"] != "QUEUED":
            raise StackError(
                f"{sub['name']}: submit answered {run['state']}: {run.get('state_reason')}"
            )
        done = s.wait_run(run["id"], {"COMPLETED"}, 7200)
        return {"run": run["id"], **self.calibration(done["id"])}

    # ---- cases -----------------------------------------------------------------------
    def lora(self) -> dict:
        return self.resume_and_export(self.sub("L2", "lora", 240), adapter=True)

    def resume_and_export(self, sub: dict, *, adapter: bool) -> dict:
        cancelled = self.run.train_and_cancel(self.prj, sub)
        steps = sub["config"]["engine"]["max_steps"]
        done = self.run.resume(cancelled, gpu=True, max_steps=steps)
        s = self.stack
        promoted = s.wait_version(
            s.api("POST", f"/checkpoints/{done['final_checkpoint_id']}:promote")["id"]
        )
        model = (
            s.wait_version(
                s.api("POST", f"/model-versions/{promoted['id']}:merge-adapter", {})["id"]
            )
            if adapter
            else promoted
        )
        dest = f"{self.args.remote_export}/tier-g-{uuid.uuid4().hex[:8]}"
        target = {"kind": "node_path", "path": dest, "node_id": s.node_id}
        s.wait_job(
            s.api("POST", f"/model-versions/{model['id']}:export", {"target": target})["job_id"]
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
        return self.resume_and_export(sub, adapter=False)

    def oom(self) -> dict:
        sub = self.sub("L1", "oom", 50)
        sub["config"]["preset"] = "sft-full"
        s = self.stack
        checked = s.api("POST", f"/projects/{self.prj}/runs:validate", sub)
        if not checked["ok"] or not checked.get("estimate", {}).get("estimate_id"):
            raise StackError(f"OOM setup needs a measured, fitting run: {checked.get('issues')}")
        # Hold memory only on the dedicated test laptop. EOF releases it even if the Mac exits.
        hold = """
import sys, torch
free, _ = torch.cuda.mem_get_info()
reserve = torch.empty(free - (384 << 20), dtype=torch.uint8, device='cuda')
print('ready', flush=True)
sys.stdin.read(1)
"""
        py = shlex.quote(self.args.remote_python)
        with (
            (s.work / "oom-holder.log").open("w") as out,
            subprocess.Popen(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "StrictHostKeyChecking=yes",
                    self.args.ssh_host,
                    f"{py} -c {shlex.quote(hold)}",
                ],
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
            ) as holder,
        ):
            try:
                s.wait(
                    lambda: "ready" in (s.work / "oom-holder.log").read_text().splitlines(),
                    45,
                    "the GPU test allocation",
                )
                run = s.api("POST", f"/projects/{self.prj}/runs", sub, key=str(uuid.uuid4()))
                if run["state"] == "REJECTED":
                    raise StackError(f"GPU OOM was not exercised: {run.get('state_reason')}")
                end = s.wait(
                    lambda: (r := s.run_state(run["id"]))["state"] in {"FAILED", "COMPLETED"} and r,
                    3600,
                    "the OOM run to end",
                )
            finally:
                if holder.stdin is not None:
                    holder.stdin.close()
                try:
                    holder.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    holder.kill()
                    holder.wait()
        attempt = s.api("GET", f"/runs/{run['id']}/attempts")["items"][-1]
        if end["state"] != "FAILED" or attempt.get("failure_sub_code") != "OOM_GPU":
            raise StackError(f"expected a GPU OOM, got {end.get('state_reason')}")
        ux = s.failure_ux(run["id"])
        if not ux or any(entry["missing"] for entry in ux):
            raise StackError(f"incomplete GPU OOM guidance or resource evidence: {ux}")
        return {"outcome": "failed", "ux": ux}

    def link_drop(self) -> dict:
        sub = self.sub("L2", "link-drop", 120)
        s = self.stack
        checked = s.api("POST", f"/projects/{self.prj}/runs:validate", sub)
        if not checked["ok"] or not (checked.get("estimate") or {}).get("estimate_id"):
            raise StackError(f"SSH outage setup needs a measured run: {checked.get('issues')}")
        run = s.api("POST", f"/projects/{self.prj}/runs", sub, key=str(uuid.uuid4()))["id"]
        s.wait(
            lambda: any(c["state"] == "COMMITTED" for c in self.run.checkpoints(run)),
            1800,
            "the GPU checkpoint before cutting SSH",
        )
        self.args.proxy.drop(110)
        s.wait_run(run, {"COMPLETED"}, 7200)
        attempts = s.api("GET", f"/runs/{run}/attempts")["items"]
        if (
            len(attempts) < 2
            or attempts[0]["state"] != "LOST"
            or attempts[-1]["epoch"] <= attempts[0]["epoch"]
        ):
            raise StackError(f"SSH outage did not fence and replace the attempt: {attempts}")
        ux = s.failure_ux(run)
        if not ux or any(entry["missing"] for entry in ux):
            raise StackError(f"incomplete SSH outage failure details: {ux}")
        return {"run": run, "attempts": [a["id"] for a in attempts], "ux": ux}

    def close(self) -> None:
        if self.remote_agent is not None:
            with contextlib.suppress(StackError, subprocess.SubprocessError):
                pidfile = shlex.quote(self.remote_state + "/agent.pid")
                self.ssh(
                    f'if test -s {pidfile}; then kill -TERM "$(cat {pidfile})"; fi', timeout=10
                )
        for process in (self.remote_agent, self.transfer):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def ssh_proxy(args: argparse.Namespace, work: Path) -> Path:
    known = work / "known_hosts"
    ssh_config = subprocess.run(
        ["ssh", "-G", args.ssh_host], check=True, capture_output=True, text=True
    )
    options = [line.split(" ", 1) for line in ssh_config.stdout.splitlines() if " " in line]
    settings = dict(options)
    args.ssh_user = settings["user"]
    target = settings["hostname"]
    target_port = int(settings["port"])
    args.proxy_port = free_port()
    scan = subprocess.run(
        ["ssh-keyscan", "-p", str(target_port), target], check=True, capture_output=True, text=True
    )
    for row in scan.stdout.splitlines():
        key_type, key = row.split()[1:3]
        fingerprint = subprocess.run(
            ["ssh-keygen", "-lf", "-"],
            input=f"{key_type} {key}\n",
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()[1]
        if fingerprint == args.host_fingerprint:
            known.write_text(f"[127.0.0.1]:{args.proxy_port} {key_type} {key}\n")
            break
    else:
        raise StackError("laptop SSH host key does not match the verified fingerprint")
    # The core resolves the proxy address, so carry over the laptop alias's identities.
    identities = [value for name, value in options if name == "identityfile" and value != "none"]
    (work / "ssh_config").write_text(
        "Host 127.0.0.1\n" + "".join(f'    IdentityFile "{path}"\n' for path in identities)
    )
    args.proxy = Forwarder(args.proxy_port, target_port, target)
    return known


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh-host", required=True, help="SSH host or ~/.ssh/config alias of laptop A")
    ap.add_argument(
        "--host-fingerprint",
        required=True,
        help="verified SHA256 fingerprint of the laptop SSH host key",
    )
    ap.add_argument("--remote-checkout", required=True, help="the checkout's path in WSL2")
    ap.add_argument("--remote-python", default="", help="python with transformers on the laptop")
    ap.add_argument("--remote-export", default="/tmp/mrl-tier-g-export")
    ap.add_argument("--vram", type=int, choices=(4, 6), required=True, help="the laptop's GPU GiB")
    ap.add_argument(
        "--case", action="append", choices=("lora", "qlora", "full", "oom", "link_drop")
    )
    args = ap.parse_args()
    args.remote_python = args.remote_python or (
        f"{args.remote_checkout}/python/adapters/mrl-adapter-trl/.venv/bin/python"
    )
    cases = args.case or (["lora", "qlora", "link_drop"] if args.vram == 6 else ["full", "oom"])
    work = fresh_work("tier-g")
    known = ssh_proxy(args, work)
    stack = Stack(
        work=work,
        db_name=f"mrl_tierg_{uuid.uuid4().hex[:8]}",
        extra_env={
            "MRL_GATEWAY__KNOWN_HOSTS": str(known),
            "MRL_GATEWAY__SSH_CONFIG": str(work / "ssh_config"),
        },
    )
    run = Run(stack)
    summary = {"work": str(work), "vram": args.vram, "cases": {}}
    ok = True
    g = TierG(stack, run, args)
    try:
        stack.work.mkdir(parents=True, exist_ok=True)
        stack.create_db()
        stack.start_core()
        g.connect()
        g.prepare()
        for name in cases:
            t = time.monotonic()
            try:
                facts = getattr(g, name)()
                broken = stack.invariants()
                facts.update(invariants=broken or "clean", passed=not broken)
            except (RuntimeError, KeyError, StopIteration, subprocess.SubprocessError) as e:
                facts = {"error": f"{type(e).__name__}: {e}", "passed": False}
            facts["seconds"] = round(time.monotonic() - t, 1)
            summary["cases"][name] = facts
            ok &= facts["passed"]
            log(f"{'PASS' if facts['passed'] else 'FAIL'} {name} {json.dumps(facts)}")
    except StackError as e:
        summary["error"], ok = str(e), False
        log(f"FAIL setup: {e}")
    finally:
        g.close()
        summary["ok"], summary["steps"] = ok, run.summary["steps"]
        (work / "summary.json").write_text(json.dumps(summary, indent=2))
        stack.down()
    log(f"tier G {'PASS' if ok else 'FAIL'}; {work / 'summary.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
