# /// script
# requires-python = ">=3.11"
# ///
"""Mac E2E (P40), on real binaries with the MLX engine on an Apple Silicon Mac:

seed → import Qwen2.5-0.5B-Instruct (an L2 model) → MLX SFT LoRA with the 24 GB preset →
checkpoint → cancel → resume (the loss curve continues: one point per step, matching an
uninterrupted reference run) → promote → merge → export → load and generate with vanilla
Transformers → evaluate before and after (P32) → the adapter, merged model and evaluation
show in the registry. `just invariants` holds after the cancel and at the end.

Records the numbers the hardware profile needs: peak unified memory MLX used, step time and
tokens per second, from the run's own metrics.

Run from the repository root after `just dev`, `uv run python tools/fixtures/make_fixtures.py`,
`cargo build -p mrl-server -p mrl-agent -p mrl-cli --bins` and with the model in the Hugging
Face cache (`hf download Qwen/Qwen2.5-0.5B-Instruct`):

    uv run --script tests/mac/e2e_mac.py [--keep]

Writes `target/m1/mac-e2e-<time>/summary.json` and exits non-zero on the first step that does
not hold. `tests/mac/test_mac_e2e.py` runs it under pytest when MRL_MAC_E2E=1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests" / "e2e" / "m1"))
from e2e1 import GENERATE, Run, project_of  # noqa: E402  # pyright: ignore[reportMissingImports]
from stack import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    Sse,
    Stack,
    StackError,
    db_id,
    fresh_work,
    log,
    sha256_file,
)

MLX = ROOT / "python" / "adapters" / "mrl-adapter-mlx"
LMEVAL = ROOT / "python" / "adapters" / "mrl-adapter-lmeval"
L2_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
L2_NAME = "qwen2.5-0.5b-instruct"
EVAL_FIXTURE = ROOT / "tests" / "fixtures" / "datasets" / "eval.v1.jsonl"
# The node installs index packages only as prebuilt wheels, and the lm-eval lock needs
# rouge-score, which ships only a source archive. Until that changes (an item for A1), an
# evaluation that fails for exactly this reason is scored in process instead.
UNBUILDABLE_LMEVAL = ("rouge-score", "has no binary distribution")
MAX_STEPS = 160
SAVE_STEPS = 20
SEED = 4242
WINDOW = 20
# MLX on the GPU repeats a resumed step exactly (P40 spike: 0.0 for LoRA); allow float noise.
RESUME_TOLERANCE = 1e-3
# The stack, the agent's environments, the copied model, checkpoints, merge and export grow the
# work folder to about 18 GiB (measured on the M4 Pro); the node cache stops below 1 GiB free.
MIN_FREE_DISK = 20 << 30


def l2_snapshot() -> Path:
    """The cached Qwen2.5-0.5B-Instruct snapshot (HF_HOME or ~/.cache/huggingface)."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snapshots = home / "hub" / f"models--{L2_REPO.replace('/', '--')}" / "snapshots"
    found = sorted(p for p in snapshots.glob("*") if (p / "config.json").exists())
    if not found:
        raise StackError(f"{L2_REPO} is not in the Hugging Face cache: hf download {L2_REPO}")
    return found[-1]


class MacStack(Stack):
    """The M1 stack, with the agent able to run the MLX and lm-eval projects and to read the
    copied L2 model."""

    def write_agent_config(self) -> Path:
        cfg = super().write_agent_config()
        runtimes = self.work / "agent-state" / "runtimes"
        for project in (MLX, LMEVAL):
            link = runtimes / f"uv-sha256-{sha256_file(project / 'uv.lock')}"
            if not link.exists():
                link.symlink_to(project)
        text = cfg.read_text().replace(
            json.dumps(str(self.work / "export")),
            f"{json.dumps(str(self.work / 'export'))}, {json.dumps(str(self.work / 'models'))}",
        )
        cfg.write_text(text)
        return cfg


class MacRun(Run):
    """One Mac E2E pass (stages record what they saw in `summary`)."""

    def import_l2(self, prj: str) -> str:
        """Copy the cached snapshot (its files are links into the cache) and import it."""
        s = self.stack
        folder = s.work / "models" / L2_NAME
        shutil.copytree(l2_snapshot(), folder, symlinks=False)
        body = {"name": L2_NAME, "source": {"kind": "node_path", "path": str(folder)}}
        mv = s.wait_version(s.api("POST", f"/projects/{prj}/models:import", body)["id"], 900)
        self.accept_license(mv["id"])
        self.step("import L2", model_version=mv["id"], params=mv.get("param_count"))
        return mv["id"]

    def accept_license(self, mv: str) -> None:
        """Acknowledge a model version's license, as the project owner would."""
        s = self.stack
        lic = s.api("GET", f"/model-versions/{mv}")["license"]
        if lic.get("sha256") and not lic.get("acknowledged"):
            ack = {"license_sha256": lic["sha256"]}
            s.api("POST", f"/model-versions/{mv}:acknowledge-license", ack)

    def seed(self) -> tuple[str, str]:  # type: ignore[override]
        """The seeded project and its READY sft.messages.v1 dataset version."""
        s = self.stack
        s.cli("dev", "seed")
        prj = project_of(s)
        for d in s.api("GET", f"/projects/{prj}/datasets")["items"]:
            for v in s.api("GET", f"/datasets/{d['id']}/versions")["items"]:
                if v.get("schema_id") == "sft.messages.v1" and v["state"] == "READY":
                    self.step("seed", project=prj, dataset_version=v["id"])
                    return prj, v["id"]
        raise StackError("no READY sft.messages.v1 dataset version after the seed")

    def upload_dataset(self, prj: str, path: Path, schema: str, name: str) -> str:
        """A dataset version from a local file, through the resumable upload API."""
        s = self.stack
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        body = {"project_id": prj, "filename": path.name, "size": len(data), "sha256": sha}
        upload = s.api("POST", "/uploads", body, key=f"mac-upload-{uuid.uuid4()}")
        tickets = s.api("POST", f"/uploads/{upload['id']}:presign")["tickets"]
        for t in tickets:
            url = t["ticket"]["url"]
            req = urllib.request.Request(
                f"{s.url}{url}",
                data=data,
                method="PUT",
                headers={"x-mrl-launch-secret": s.secret},
            )
            with urllib.request.urlopen(req, timeout=60):
                pass
        s.api("POST", f"/uploads/{upload['id']}:complete")
        dataset = s.api("POST", f"/projects/{prj}/datasets", {"name": name, "license": "MIT"})
        body = {"source": "upload", "schema_id": schema, "uploads": [upload["id"]]}
        version = s.api("POST", f"/datasets/{dataset['id']}/versions", body)

        def ready() -> dict | None:
            v = s.api("GET", f"/dataset-versions/{version['id']}")
            if v["state"] == "INVALID":
                raise RuntimeError(f"{schema} upload is INVALID: {v.get('state_reason')}")
            return v if v["state"] == "READY" else None

        s.wait(ready, 300, f"the {schema} dataset to be READY")
        return version["id"]

    def train_cancel_resume(self, prj: str, sub: dict) -> dict:
        """Preflight, submit with a reference, cancel after a COMMITTED checkpoint, resume
        from it to COMPLETED, and compare the loss curves."""
        s = self.stack
        checked = s.api("POST", f"/projects/{prj}/runs:validate", sub)
        if not checked["ok"]:
            raise StackError(f"validate found errors: {json.dumps(checked['issues'])}")
        estimate = checked.get("estimate") or {}
        self.step(
            "preflight",
            verdict=(checked.get("preflight") or {}).get("verdict"),
            estimate=estimate.get("verdict"),
            warnings=[i["code"] for i in checked.get("issues", [])],
        )
        run = s.api("POST", f"/projects/{prj}/runs", sub, key=f"mac-{uuid.uuid4()}")
        rid = run["id"]
        if run["state"] != "QUEUED":
            raise StackError(
                f"submit answered {run['state']}: {json.dumps(run.get('state_reason'))}"
            )
        sse = Sse(s, [f"run:{rid}:state", f"run:{rid}:metrics"])
        sse.start()
        reference = {**sub, "name": "mac-e2e-reference"}
        ref = s.api("POST", f"/projects/{prj}/runs", reference, key=f"mac-ref-{uuid.uuid4()}")
        self.step("submit", run=rid, reference=ref["id"])
        s.wait_run(rid, {"RUNNING"}, 1800)
        first = s.wait(
            lambda: [c for c in self.checkpoints(rid) if c["state"] == "COMMITTED"],
            1800,
            "a COMMITTED checkpoint",
        )
        s.wait(lambda: sse.losses(rid), 120, "train/loss over SSE")
        self.step("checkpoint", step=first[0]["step"], sse_loss_points=len(sse.losses(rid)))
        s.api("POST", f"/runs/{rid}:cancel")
        s.wait_run(rid, {"CANCELLED"}, 300)
        committed = [c for c in self.checkpoints(rid) if c["state"] == "COMMITTED"]
        latest = s.run_state(rid)["latest_committed_checkpoint_id"]
        latest_step = next(c["step"] for c in committed if c["id"] == latest)
        self.step("cancel", committed=[c["step"] for c in committed], latest_step=latest_step)
        self.clean("the cancel")

        key = f"mac-resume-{uuid.uuid4()}"
        child = s.api("POST", f"/runs/{rid}:resume", None, key=key)["id"]
        done = s.wait_run(child, {"COMPLETED"}, 1800)
        reference_done = s.wait_run(ref["id"], {"COMPLETED"}, 1800)
        points = self.losses(child)
        steps = [k for k, _ in points]
        if steps != list(range(latest_step + 1, MAX_STEPS + 1)):
            raise StackError(f"expected one loss per step {latest_step + 1}..{MAX_STEPS}: {steps}")
        resumed, ref_losses = dict(points), dict(self.losses(ref["id"]))
        window = range(latest_step + 1, min(latest_step + 1 + WINDOW, MAX_STEPS + 1))
        deltas = [abs(resumed[k] - ref_losses[k]) for k in window]
        if not all(math.isfinite(d) for d in deltas) or max(deltas) > RESUME_TOLERANCE:
            raise StackError(f"resumed loss differs from the reference by {max(deltas):.6g}")
        self.step(
            "resume → COMPLETED",
            run=child,
            first_step=steps[0],
            last_step=steps[-1],
            max_delta_vs_reference=max(deltas),
            loss_first10_mean=round(sum(ref_losses[k] for k in range(1, 11)) / 10, 4),
            loss_last10_mean=round(
                sum(resumed[k] for k in range(MAX_STEPS - 9, MAX_STEPS + 1)) / 10, 4
            ),
            final_checkpoint=done["final_checkpoint_id"],
        )
        self.summary["numbers"] = self.numbers(ref["id"])
        self.summary["numbers"]["reference_state"] = reference_done["state"]
        self.clean("completion")
        return done

    def series(self, run: str, name: str) -> dict[int, float]:
        sql = (
            "SELECT p.step, p.value FROM metric_points p "
            "JOIN metric_series s ON s.id = p.series_id "
            "WHERE s.run_id = :'run' AND s.name = :'name' ORDER BY p.batch_id, p.step"
        )
        raw = self.stack.sql(sql, run=db_id(run), name=name)
        return {int(k): float(v) for k, v in (line.split("|") for line in raw.splitlines())}

    def numbers(self, run: str) -> dict:
        """Peak memory, step time and tokens/s of an uninterrupted run, from its metrics
        (logging every step: tokens/s covers one step, so step time = its tokens / tokens/s)."""
        peak = self.series(run, "train/mlx_peak_memory_gib")
        tps = self.series(run, "train/tokens_per_second")
        tokens = self.series(run, "train/num_tokens")
        steady = [k for k in sorted(tps) if k > 5 and k - 1 in tokens]  # past MLX's warm-up
        step_s = [(tokens[k] - tokens[k - 1]) / tps[k] for k in steady if tps[k] > 0]
        return {
            "peak_memory_gib": round(max(peak.values()), 3),
            "step_time_s_median": round(sorted(step_s)[len(step_s) // 2], 4),
            "tokens_per_second_median": round(sorted(tps[k] for k in steady)[len(steady) // 2], 1),
            "steps": len(tps),
        }

    def ship(self, prj: str, done: dict) -> dict:
        """Promote → merge → export → vanilla Transformers loads and generates."""
        s = self.stack
        promoted = s.api("POST", f"/checkpoints/{done['final_checkpoint_id']}:promote")
        adapter = s.wait_version(promoted["id"], 900)
        merged = s.api("POST", f"/model-versions/{adapter['id']}:merge-adapter", {})
        merged = s.wait_version(merged["id"], 900)
        self.step("promote+merge", adapter=adapter["id"], merged=merged["id"])
        dest = s.work / "export" / "merged"
        target = {"kind": "node_path", "path": str(dest), "node_id": s.node_id}
        exported = s.api("POST", f"/model-versions/{merged['id']}:export", {"target": target})
        s.wait_job(exported["job_id"], 900)
        folder = next(dest.rglob("config.json")).parent
        self.step("export", job=exported["job_id"], folder=str(folder))
        self.step("generate", text=generate(folder, s.work / "agent-state"))
        return {"adapter": adapter, "merged": merged, "folder": folder}

    def evaluate(self, prj: str, base: str, models: dict) -> None:
        """A custom eval.v1 suite on the merged model, with the base model as the baseline."""
        s = self.stack
        self.accept_license(models["merged"]["id"])
        dsv = self.upload_dataset(prj, EVAL_FIXTURE, "eval.v1", "mac-e2e-repeat")
        task = {
            "id": "repeat",
            "provider": "custom",
            "dataset_version_id": dsv,
            "metrics": [{"name": "loss"}, {"name": "exact_match"}],
            "primary_metric": "loss",
        }
        suite = s.api(
            "POST",
            f"/projects/{prj}/eval-suites",
            {"name": "mac-e2e-repeat", "spec": {"tasks": [task], "min_paired": 20}},
        )
        evsv = suite["versions"][-1]["id"] if suite.get("versions") else suite["version"]["id"]
        body = {
            "suite_version_id": evsv,
            "model_version_id": models["merged"]["id"],
            "baseline_model_version_id": base,
            "use_gpu": False,
        }
        evaluation = s.api(
            "POST", f"/projects/{prj}/evaluations", body, key=f"mac-ev-{uuid.uuid4()}"
        )
        evr = evaluation["id"]

        def finished() -> dict | None:
            e = s.api("GET", f"/evaluations/{evr}")
            if e["state"] in {"FAILED", "CANCELLED", "REJECTED"}:
                return e
            return e if e["state"] == "COMPLETED" else None

        ended = s.wait(finished, 1800, f"evaluation {evr}", every=3)
        if ended["state"] != "COMPLETED":
            reason = (ended.get("state_reason") or {}).get("message", "")
            if ended["state"] == "FAILED" and all(w in reason for w in UNBUILDABLE_LMEVAL):
                self.evaluate_in_process(evr, reason, models)
                return
            detail = json.dumps(ended)[:1500]
            raise RuntimeError(f"evaluation {evr} ended {ended['state']}: {detail}")
        results = s.api("GET", f"/evaluations/{evr}/results")
        rows = results.get("items", results.get("results", []))
        primary = next((r for r in rows if r.get("primary")), None)
        if primary is None:
            raise StackError(
                f"evaluation {evr} has no primary result: {json.dumps(results)[:1500]}"
            )
        self.step("evaluate", evaluation=evr, loss=primary["value"], n=primary["n"])
        listed = s.api("GET", f"/projects/{prj}/evaluations?model_version={models['merged']['id']}")
        if evr not in {e["id"] for e in listed["items"]}:
            raise StackError("the evaluation is not listed for the merged model version")

    def evaluate_in_process(self, evr: str, reason: str, models: dict) -> None:
        """The platform evaluation failed only because the node can't install the lm-eval
        environment (a source-only dependency, an item for A1): score the base and the exported
        merged model with the same P32 engine in process, on the same items."""
        out = self.stack.work / "lmeval-pair.json"
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        cmd = ["uv", "run", "--project", str(LMEVAL), "--locked", "python"]
        cmd += [str(HERE / "lmeval_pair.py"), str(self.stack.work / "models" / L2_NAME)]
        cmd += [str(models["folder"]), str(EVAL_FIXTURE), str(out)]
        done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise StackError(f"the in-process evaluation failed: {done.stderr[-2000:]}")
        pair = json.loads(out.read_text(encoding="utf-8"))
        losses = (pair["loss_before"], pair["loss_after"])
        if pair["n"] != 50 or not all(math.isfinite(x) for x in losses):
            raise StackError(f"the in-process evaluation is incomplete: {pair}")
        self.step("evaluate", platform=evr, platform_blocked=reason[:300], in_process=pair)

    def registry(self, prj: str, run: str, models: dict) -> None:
        """The adapter and merged versions are in the project's model registry, and the
        adapter points back at the MLX run."""
        s = self.stack
        found = {}
        for m in s.api("GET", f"/projects/{prj}/models")["items"]:
            for v in s.api("GET", f"/models/{m['id']}/versions")["items"]:
                found[v["id"]] = v
        missing = [k for k in ("adapter", "merged") if models[k]["id"] not in found]
        if missing:
            raise StackError(f"not in the registry: {missing}")
        adapter = s.api("GET", f"/model-versions/{models['adapter']['id']}")
        lineage = json.dumps(adapter)
        if run not in lineage and str(db_id(run)) not in lineage:
            raise StackError(f"the adapter version does not name its run {run}")
        self.step("registry", versions=len(found), adapter_kind=adapter.get("kind"))


def generate(folder: Path, agent_state: Path) -> str:
    """Loads `folder` with vanilla Transformers (no remote code) and generates, in an agent
    environment with torch and transformers (the MLX one has transformers but no torch)."""
    probe = "import torch, transformers"
    for py in sorted((agent_state / "envs").rglob("bin/python")):
        found = subprocess.run([str(py), "-c", probe], check=False, capture_output=True)
        if found.returncode == 0:
            break
    else:
        raise StackError(f"no agent environment with torch and transformers in {agent_state}")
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


def submission(model: str, dataset: str) -> dict:
    trainer = {
        "role": "trainer",
        "replicas": 1,
        "gpu_count": 1,
        "gpu": {"vendor": "apple"},
        "cpu_millis": 2000,
        "mem_bytes": 8 << 30,
    }
    return {
        "name": "mac-e2e-mlx-lora",
        "algorithm_id": "sft",
        "base_model_version_id": model,
        "dataset_version_ids": [dataset],
        "config": {
            "preset": "mlx-24gb",
            "common": {"engine": "mlx", "seed": SEED},
            "engine": {
                "max_steps": MAX_STEPS,
                "save_steps": SAVE_STEPS,
                "logging_steps": 1,
                "max_length": 256,
            },
        },
        "resources": {"roles": [trainer]},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="leave the stack running at the end")
    args = ap.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        log("SKIP: the Mac E2E needs an Apple Silicon Mac")
        return 0
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_DISK:
        log(
            f"FAIL: the Mac E2E needs {MIN_FREE_DISK >> 30} GiB free disk, "
            f"and {free / 2**30:.1f} GiB is free"
        )
        return 1
    stack = MacStack(work=fresh_work("mac-e2e"), db_name=f"mrl_mac_{uuid.uuid4().hex[:8]}")
    e2e = MacRun(stack)
    e2e.summary["machine"] = {"chip": platform.processor(), "macos": platform.mac_ver()[0]}
    try:
        stack.up({"mlx", "lmeval"})
        e2e.step("stack", node=stack.node_id)
        prj, dsv = e2e.seed()
        mv = e2e.import_l2(prj)
        done = e2e.train_cancel_resume(prj, submission(mv, dsv))
        models = e2e.ship(prj, done)
        e2e.evaluate(prj, mv, models)
        e2e.registry(prj, done["id"], models)
        e2e.clean("the end")
        e2e.summary["ok"] = True
    except (RuntimeError, StopIteration, KeyError, OSError, subprocess.SubprocessError) as e:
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
    print(f"SUMMARY {stack.work / 'summary.json'}", flush=True)
    return 0 if e2e.summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
