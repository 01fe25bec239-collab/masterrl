# /// script
# requires-python = ">=3.11"
# ///
"""E2E-1 (M1 acceptance), on real binaries with the TRL engine on CPU:

seed → import tiny-llama → upload a dataset → preflight → SFT LoRA → SSE loss → checkpoint →
cancel → resume (a branch from the latest checkpoint) → COMPLETED → promote → merge → export →
re-import → generate, with `just invariants` after the cancel and at the end. An uninterrupted
run with the same seed runs alongside; the resumed run's mean loss over the WINDOW steps after
the resume point must be within 5 % of the reference's (Doc 15a S08-T02), and the step k+1
difference is recorded.

Run from the repository root after `just dev`, `uv run python tools/fixtures/make_fixtures.py`
and `cargo build -p mrl-server -p mrl-agent -p mrl-cli --bins`:

    uv run --script tests/e2e/m1/e2e1.py [--keep]

Writes `target/m1/e2e1-<time>/summary.json` (ids, timings, losses) and exits non-zero on the
first step that does not hold.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack import Sse, Stack, StackError, db_id, fresh_work, log

MAX_STEPS = 300  # long enough that the cancel lands mid-run
SAVE_STEPS = 10
SEED = 1234
WINDOW = 20  # steps after the resume point compared with the reference
GPU_TOLERANCE = 0.05
CPU_TOLERANCE = 0.0001

GENERATE = """
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p = sys.argv[1]
tok = AutoTokenizer.from_pretrained(p)
model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=False)
ids = tok('Hello', return_tensors='pt')
with torch.no_grad():
    assert torch.isfinite(model(**ids).logits).all(), 'non-finite logits'
    out = model.generate(**ids, max_new_tokens=8, do_sample=False)
assert out.shape[1] > ids['input_ids'].shape[1], 'nothing generated'
print(repr(tok.decode(out[0][ids['input_ids'].shape[1]:])))
"""


class Run:
    """One E2E-1 pass: each stage records what it saw in `summary`."""

    def __init__(self, stack: Stack):
        self.stack = stack
        self.summary: dict = {"work": str(stack.work), "db": stack.db_name, "steps": {}}
        self.t0 = time.monotonic()

    def step(self, name: str, **facts) -> None:
        self.summary["steps"][name] = {"at_s": round(time.monotonic() - self.t0, 1), **facts}
        log(f"ok  {name} {json.dumps(facts) if facts else ''}")

    def clean(self, when: str) -> None:
        if broken := self.stack.invariants():
            raise StackError(f"invariants after {when}: {broken}")

    def checkpoints(self, run: str) -> list[dict]:
        return self.stack.api("GET", f"/runs/{run}/checkpoints?limit=100")["items"]

    def losses(self, run: str, attempt: str | None = None) -> list[tuple[int, float]]:
        """Loss by step from raw batches. History queries collapse same-step points."""
        sql = (
            "SELECT p.step, p.value FROM metric_points p "
            "JOIN metric_series s ON s.id = p.series_id "
            "WHERE s.run_id = :'run' AND s.name = 'train/loss' "
            "AND (NULLIF(:'attempt', '') IS NULL OR p.attempt_id = NULLIF(:'attempt', '')::uuid) "
            "ORDER BY p.batch_id, p.step"
        )
        raw = self.stack.sql(sql, run=db_id(run), attempt=db_id(attempt) if attempt else "")
        return [
            (int(step), float(loss))
            for step, loss in (line.split("|") for line in raw.splitlines())
        ]

    # ---- stages ----------------------------------------------------------------------
    def seed(self) -> tuple[str, str, str]:
        """Org, workspace, project; tiny-llama imported from its folder; datasets uploaded."""
        s = self.stack
        seeded = s.cli("dev", "seed")
        prj = project_of(s)
        models = s.api("GET", f"/projects/{prj}/models")["items"]
        model = next(m for m in models if m["name"] == "tiny-llama")
        mv = s.api("GET", f"/models/{model['id']}/versions")["items"][0]
        if mv["state"] != "READY":
            raise StackError(f"tiny-llama is {mv['state']} after the seed")
        tail = seeded.strip().splitlines()[-3:]
        self.step("seed+import", project=prj, model_version=mv["id"], output=tail)
        dsv = next(
            (
                v["id"]
                for d in s.api("GET", f"/projects/{prj}/datasets")["items"]
                for v in s.api("GET", f"/datasets/{d['id']}/versions")["items"]
                if v.get("schema_id") == "sft.messages.v1" and v["state"] == "READY"
            ),
            None,
        )
        if dsv is None:
            raise StackError("no READY sft.messages.v1 dataset version after the seed")
        self.step("upload dataset", dataset_version=dsv)
        lic = s.api("GET", f"/model-versions/{mv['id']}")["license"]
        if lic.get("sha256") and not lic.get("acknowledged"):
            body = {"license_sha256": lic["sha256"]}
            s.api("POST", f"/model-versions/{mv['id']}:acknowledge-license", body)
        return prj, mv["id"], dsv

    def train_and_cancel(self, prj: str, sub: dict) -> tuple[str, str, int, str]:
        """Preflight, submit (and the uninterrupted reference), loss over SSE, a COMMITTED
        checkpoint, then cancel."""
        s = self.stack
        checked = s.api("POST", f"/projects/{prj}/runs:validate", sub)
        if not checked["ok"]:
            raise StackError(f"validate found errors: {json.dumps(checked['issues'])}")
        self.step(
            "preflight",
            checked=checked.get("checked"),
            verdict=(checked.get("preflight") or {}).get("verdict"),
            estimate=checked.get("estimate", {}).get("verdict"),
        )
        run = s.api("POST", f"/projects/{prj}/runs", sub, key=f"e2e1-{uuid.uuid4()}")
        rid = run["id"]
        if run["state"] != "QUEUED":
            reason = json.dumps(run.get("state_reason"))
            raise StackError(f"submit answered {run['state']}: {reason}")
        sse = Sse(s, [f"run:{rid}:state", f"run:{rid}:metrics"])
        sse.start()
        reference = {**sub, "name": "e2e1-reference"}
        ref = s.api("POST", f"/projects/{prj}/runs", reference, key=f"e2e1-ref-{uuid.uuid4()}")
        self.step("submit", run=rid, reference=ref["id"])
        s.wait_run(rid, {"RUNNING"}, 900)
        first = s.wait(
            lambda: [c for c in self.checkpoints(rid) if c["state"] == "COMMITTED"],
            900,
            "a COMMITTED checkpoint",
        )
        s.wait(lambda: sse.losses(rid), 120, "train/loss over SSE")
        self.step("checkpoint", step=first[0]["step"], sse_loss_points=len(sse.losses(rid)))
        cancelled = s.api("POST", f"/runs/{rid}:cancel")
        s.wait_run(rid, {"CANCELLED"}, 300)
        committed = [c for c in self.checkpoints(rid) if c["state"] == "COMMITTED"]
        latest = s.run_state(rid)["latest_committed_checkpoint_id"]
        latest_step = next(c["step"] for c in committed if c["id"] == latest)
        self.step(
            "cancel",
            state_after_request=cancelled["state"],
            committed=[c["step"] for c in committed],
            latest_step=latest_step,
        )
        self.clean("the cancel")
        return rid, latest, latest_step, ref["id"]

    def prepare_paused_resume(self, rid: str, max_steps: int) -> None:
        s = self.stack
        # The API has no pause action. Set up the PAUSED state after the original worker
        # exited and released its reservation. Resume and the next attempt are real.
        s.sql(
            "UPDATE jobs SET state = 'PAUSED', state_version = state_version + 1, "
            "finished_at = NULL, state_reason = NULL, failure_class = NULL "
            "WHERE run_id = :'run' AND state = 'CANCELLED'",
            run=db_id(rid),
        )
        # Model a resolver producing different settings from the saved run config.
        submitted = s.sql("SELECT submitted FROM run_configs WHERE run_id = :'run'", run=db_id(rid))
        set_submitted = """
            BEGIN;
            ALTER TABLE run_configs DISABLE TRIGGER run_configs_immutable;
            UPDATE run_configs SET submitted = :'submitted' WHERE run_id = :'run';
            ALTER TABLE run_configs ENABLE TRIGGER run_configs_immutable;
            COMMIT;
        """
        changed = json.loads(submitted)
        changed["config"]["engine"]["max_steps"] = max_steps + 1
        s.sql(set_submitted, submitted=json.dumps(changed), run=db_id(rid))
        try:
            status, problem = s.call("POST", f"/runs/{rid}:resume")
            if status != 422 or "needs different settings" not in json.dumps(problem):
                raise StackError(f"resume accepted different resolved settings: {status} {problem}")
            if s.run_state(rid)["state"] != "PAUSED":
                raise StackError("resume changed the state after refusing the new settings")
        finally:
            s.sql(set_submitted, submitted=submitted, run=db_id(rid))

    def resume(
        self,
        cancelled: tuple[str, str, int, str],
        *,
        gpu: bool = False,
        max_steps: int = MAX_STEPS,
        branch_steps: int | None = None,
        paused: bool = False,
    ) -> dict:
        """`:resume` of the CANCELLED run: a branch from its latest checkpoint that runs to
        COMPLETED, its loss over the next WINDOW steps matching the reference run's."""
        s = self.stack
        rid, latest, latest_step, ref = cancelled
        action = "branch" if branch_steps is not None else "resume"
        body = (
            None
            if branch_steps is None
            else {
                "checkpoint_id": latest,
                "config_patch": {"engine": {"max_steps": branch_steps}},
            }
        )
        if paused:
            self.prepare_paused_resume(rid, max_steps)
        key = f"e2e1-resume-{uuid.uuid4()}"
        resumed = s.api("POST", f"/runs/{rid}:{action}", body, key=key)
        child = resumed["id"]
        replay = s.api("POST", f"/runs/{rid}:{action}", body, key=key)
        if replay["id"] != child:
            raise StackError(f"{action} retry returned {replay['id']}, expected {child}")
        if paused:
            if child != rid:
                raise StackError(f"paused resume started child {child}")
        elif resumed["parent_checkpoint_id"] != latest:
            raise StackError(
                f"resume started from {resumed['parent_checkpoint_id']}, expected {latest}"
            )
        window = range(latest_step + 1, latest_step + 1 + WINDOW)
        reference = s.wait(
            lambda: (got := dict(self.losses(ref))) and all(k in got for k in window) and got,
            1800,
            f"reference loss through step {window[-1]}",
        )
        if s.run_state(ref)["state"] not in {"COMPLETED", "CANCELLED", "FAILED", "REJECTED"}:
            status, result = s.call("POST", f"/runs/{ref}:cancel")
            if status != 200 and (status != 409 or s.run_state(ref)["state"] != "COMPLETED"):
                raise StackError(f"cancelling reference answered {status}: {result}")
        done = s.wait_run(child, {"COMPLETED"}, 1800)
        attempt = s.api("GET", f"/runs/{child}/attempts")["items"][-1]["id"]
        pinned = s.sql(
            "SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = :'attempt'",
            attempt=db_id(attempt),
        )
        if pinned != str(db_id(latest)):
            raise StackError(f"attempt {attempt} pinned {pinned}, expected {latest}")
        points = self.losses(child, attempt if paused else None)
        steps = [k for k, _ in points]
        last = branch_steps if branch_steps is not None else max_steps
        if steps != list(range(latest_step + 1, last + 1)):
            raise StackError(
                f"expected one loss per step {latest_step + 1} through {last}, got {steps}"
            )
        resumed = dict(points)
        mean_resumed = sum(resumed[k] for k in window) / WINDOW
        mean_ref = sum(reference[k] for k in window) / WINDOW
        drift = abs(mean_resumed - mean_ref) / max(abs(mean_ref), 1e-12)
        first_delta = abs(resumed[window[0]] - reference[window[0]])
        error, limit = (drift, GPU_TOLERANCE) if gpu else (first_delta, CPU_TOLERANCE)
        if not math.isfinite(error) or error > limit:
            raise StackError(f"{action} loss difference {error:.6g} exceeds {limit:.6g}")
        self.step(
            f"{'paused resume' if paused else action} → COMPLETED",
            run=child,
            first_step=steps[0],
            window_mean_loss=round(mean_resumed, 4),
            reference_mean_loss=round(mean_ref, 4),
            window_drift=round(drift, 5),
            step_k1_delta=first_delta,
            last_step=max(resumed),
            final_checkpoint=done["final_checkpoint_id"],
        )
        self.clean("completion")
        return done

    def reject_bad_branch(self, prj: str, cancelled: tuple[str, str, int, str], sub: dict) -> None:
        rid, checkpoint, _, _ = cancelled
        bad = {"learning_rate": "invalid"}
        config = {**sub["config"], "engine": {**sub["config"]["engine"], **bad}}
        check = self.stack.api("POST", f"/projects/{prj}/runs:validate", {**sub, "config": config})
        codes = {issue["code"] for issue in check["issues"] if issue["severity"] == "error"}
        status, branch = self.stack.call(
            "POST",
            f"/runs/{rid}:branch",
            {"checkpoint_id": checkpoint, "config_patch": {"engine": bad}},
        )
        if not codes or not (status == 422 or branch.get("state") == "REJECTED"):
            raise StackError(f"invalid branch was not refused: {status} {branch}")
        if not any(code in json.dumps(branch) for code in codes):
            raise StackError(f"invalid branch omitted validator codes {codes}: {branch}")

    def ship(self, prj: str, done: dict) -> None:
        """Promote → merge → export to a node folder → re-import → generate."""
        s = self.stack
        promoted = s.api("POST", f"/checkpoints/{done['final_checkpoint_id']}:promote")
        adapter = s.wait_version(promoted["id"])
        merged = s.api("POST", f"/model-versions/{adapter['id']}:merge-adapter", {})
        merged = s.wait_version(merged["id"])
        self.step(
            "promote+merge", adapter=adapter["id"], merged=merged["id"], kind=merged.get("kind")
        )
        dest = s.work / "export" / "merged"
        target = {"kind": "node_path", "path": str(dest), "node_id": s.node_id}
        exported = s.api("POST", f"/model-versions/{merged['id']}:export", {"target": target})
        s.wait_job(exported["job_id"])
        if not any(dest.rglob("*.safetensors")):
            raise StackError(f"the export wrote no safetensors under {dest}")
        folder = next(dest.rglob("config.json")).parent
        self.step("export", job=exported["job_id"], folder=str(folder))
        body = {"name": "e2e1-reimport", "source": {"kind": "node_path", "path": str(folder)}}
        reimported = s.wait_version(s.api("POST", f"/projects/{prj}/models:import", body)["id"])
        if reimported.get("weights_sha256") != merged.get("weights_sha256"):
            raise StackError("the re-imported weights differ from the exported version")
        sha = reimported.get("weights_sha256")
        self.step("re-import", model_version=reimported["id"], weights_sha256=sha)
        self.step("generate", text=generate(folder, s.work / "agent-state"))


def project_of(stack: Stack) -> str:
    """The seeded `demo` project."""
    for org in stack.api("GET", "/orgs")["items"]:
        for ws in stack.api("GET", f"/orgs/{org['id']}/workspaces")["items"]:
            for prj in stack.api("GET", f"/workspaces/{ws['id']}/projects")["items"]:
                if "demo" in (prj.get("slug"), prj.get("name")):
                    return prj["id"]
    raise StackError("the seed made no `demo` project")


def submission(model: str, dataset: str) -> dict:
    trainer = {
        "role": "trainer",
        "replicas": 1,
        "gpu_count": 0,
        "cpu_millis": 2000,
        "mem_bytes": 4 << 30,
    }
    return {
        "name": "e2e1-sft-lora",
        "algorithm_id": "sft",
        "base_model_version_id": model,
        "dataset_version_ids": [dataset],
        "config": {
            "preset": "sft-lora-beginner",
            "common": {"seed": SEED},
            "engine": {"max_steps": MAX_STEPS, "save_steps": SAVE_STEPS, "logging_steps": 1},
        },
        "resources": {"roles": [trainer]},  # CPU only: one trainer, no GPU
    }


def generate(folder: Path, agent_state: Path) -> str:
    """Loads `folder` with vanilla Transformers (no remote code) and generates 8 tokens, in the
    agent's TRL environment (it has torch and transformers)."""
    for py in sorted((agent_state / "envs").rglob("bin/python")):
        probe = subprocess.run(
            [str(py), "-c", "import transformers"], check=False, capture_output=True
        )
        if probe.returncode == 0:
            break
    else:
        raise StackError(f"no agent environment with transformers under {agent_state / 'envs'}")
    r = subprocess.run(
        [str(py), "-c", GENERATE, str(folder)],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if r.returncode != 0:
        raise StackError(
            f"Transformers could not load and generate from {folder}:\n{r.stderr[-3000:]}"
        )
    return r.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="leave the stack running at the end")
    args = ap.parse_args()
    stack = Stack(work=fresh_work("e2e1"), db_name=f"mrl_e2e1_{uuid.uuid4().hex[:8]}")
    e2e = Run(stack)
    try:
        stack.up({"trl"})
        e2e.step("stack", node=stack.node_id)
        prj, mv, dsv = e2e.seed()
        sub = submission(mv, dsv)
        cancelled = e2e.train_and_cancel(prj, sub)
        _, _, latest_step, _ = cancelled
        done = e2e.resume(cancelled)
        branch_steps = latest_step + WINDOW
        e2e.resume(cancelled, branch_steps=branch_steps)
        e2e.reject_bad_branch(prj, cancelled, sub)
        e2e.resume(cancelled, paused=True)
        e2e.ship(prj, done)
        e2e.clean("export and re-import")
        e2e.summary["ok"] = True
    except (RuntimeError, StopIteration, KeyError, subprocess.SubprocessError) as e:
        e2e.summary.update(ok=False, error=f"{type(e).__name__}: {e}")
        log(f"FAIL {e2e.summary['error']}")
        e2e.summary["failed_jobs"] = stack.failures()
    finally:
        e2e.summary["seconds"] = round(time.monotonic() - e2e.t0, 1)
        (stack.work / "summary.json").write_text(json.dumps(e2e.summary, indent=2))
        if not args.keep:
            stack.down()
    verdict = "PASS" if e2e.summary["ok"] else "FAIL"
    log(f"{verdict} in {e2e.summary['seconds']} s; {stack.work / 'summary.json'}")
    return 0 if e2e.summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
