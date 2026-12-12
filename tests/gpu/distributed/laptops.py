"""Run the L1 test from a third machine with the MasterRL SDK and a test project.

Use Ethernet and WSL2 mirrored networking. First pass Link Doctor with A listening
and B connecting. Supply MRL_SERVER and MRL_TOKEN (or the solo launch secret).
Use an approved 135M model and a READY SFT dataset with at least 128 short texts.
"""

import argparse
import json
import math
import time
import uuid
from urllib.parse import urlsplit

from mrl_sdk import Client

STEPS = 50


def submission(args, strategy, interrupt=False):
    single = strategy == "single"
    return {
        "name": f"L1 {strategy}" + (" interrupted" if interrupt else ""),
        "algorithm_id": "sft",
        "base_model_version_id": args.model,
        "dataset_version_ids": [args.dataset],
        "seeds": {"global": 71},
        "config": {
            "preset": "sft-full",
            "common": {"seed": 71, "parallelism": strategy, "update": {"strategy": "full"}},
            "engine": {
                "max_steps": STEPS,
                "max_length": 128,
                "save_steps": 10,
                "logging_steps": 1,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 2 if single else 1,
                "samples_every": 0,
            },
        },
        "resources": {
            "roles": [
                {
                    "role": "trainer",
                    "replicas": 1 if single else 2,
                    "node_ids": [args.a] if single else [args.a, args.b],
                    "gpu_count": 1,
                    "gpu": {"vendor": "nvidia", "min_vram_bytes": 4 << 30},
                    "cpu_millis": 2000,
                    "mem_bytes": 4 << 30,
                }
            ]
        },
        # Record the failed attempt before explicitly branching from the saved step.
        "retry": {
            "budgets": {"NODE_LOST": 0, "INFRA_TRANSIENT": 0, "ENGINE_ERROR": 0, "HARNESS_ERROR": 0}
        },
        "max_runtime_seconds": 3600,
    }


def wait(read, ready, seconds=3600):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        row = read()
        if ready(row):
            return row
        if row.get("state") in {"FAILED", "CANCELLED", "REJECTED", "COMPLETED"}:
            raise RuntimeError(f"Unexpected end of test: {row}")
        time.sleep(1)
    raise TimeoutError("The test exceeded its deadline.")


def submit(client, args, strategy, interrupt=False):
    request = submission(args, strategy, interrupt)
    result = client.call("validate_run", path={"prj": args.project}, body=request)
    if not result["ok"]:
        raise RuntimeError(result["issues"])
    run = client.submit_run(args.project, request)["id"]
    print(request["name"], run, flush=True)
    return run


def finish(client, run):
    row = wait(lambda: client.get_run(run), lambda r: r["state"] == "COMPLETED")
    final = client.call("get_checkpoint", path={"ckpt": row["final_checkpoint_id"]})
    if final["state"] != "COMMITTED" or final["step"] != STEPS or not final["is_final"]:
        raise RuntimeError(f"Missing final checkpoint for {run}")
    return final


def losses(client, run):
    def points():
        result = client.call("query_run_metrics", path={"run": run}, query={"series": "train/loss"})
        return {p["x"]: p["value"] for s in result["series"] for p in s["points"]}

    return wait(points, lambda x: set(range(1, STEPS + 1)) <= x.keys(), 60)


def recovery(client, args):
    run = submit(client, args, "ddp", True)

    def watched():
        return client.get_run(run)

    wait(watched, lambda r: r["state"] == "RUNNING" and r["latest_committed_checkpoint_id"])
    print("Unplug B now. Leave A and the server connected.", flush=True)
    failed = wait(watched, lambda r: r["state"] == "FAILED")
    attempts = client.list_run_attempts(run)["items"]
    if len(attempts) != 1 or attempts[0]["state"] not in {"EXITED_ERROR", "LOST", "KILLED"}:
        raise RuntimeError(f"Expected one failed attempt, got {attempts}")
    checkpoint = failed["latest_committed_checkpoint_id"]
    saved = client.call("get_checkpoint", path={"ckpt": checkpoint})
    if (
        saved["state"] != "COMMITTED"
        or saved["kind"] != "full_resume"
        or saved["attempt_id"] != attempts[0]["id"]
        or not 0 < saved["step"] < STEPS
    ):
        raise RuntimeError("Recovery needs a committed intermediate checkpoint.")
    input("Reconnect B and pass Link Doctor again. Press Enter when both agents are online. ")
    child = client.call(
        "branch_run",
        path={"run": run},
        body={"checkpoint_id": checkpoint},
        headers={"idempotency-key": str(uuid.uuid4())},
    )
    if child["parent_checkpoint_id"] != checkpoint:
        raise RuntimeError("The new run did not pin the saved checkpoint.")
    final = finish(client, child["id"])
    print(json.dumps({"saved": checkpoint, "step": saved["step"], "recovered": final["id"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "model", "dataset", "a", "b"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--mode", choices=["parity", "recovery", "both"], default="both")
    parser.add_argument("--tolerance", type=float, default=0.02, help="Relative mean loss error")
    args = parser.parse_args()
    client = Client.from_env()
    url = urlsplit(client.server)
    if url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("Use HTTPS or the local server.")
    if args.a == args.b or not 0 < args.tolerance < 1:
        parser.error("Choose two distinct machines and a tolerance between zero and one.")
    if args.mode != "recovery":
        runs = {}
        for strategy in ("single", "ddp", "fsdp"):
            run = submit(client, args, strategy)
            final = finish(client, run)
            runs[strategy] = losses(client, run)
            if strategy != "single":
                job = client.call("consolidate_checkpoint", path={"ckpt": final["id"]})
                wait(lambda job=job: client.get_job(job["id"]), lambda j: j["state"] == "COMPLETED")
        for strategy in ("ddp", "fsdp"):
            ref = runs["single"]
            error = sum(abs(runs[strategy][i] - ref[i]) for i in range(1, STEPS + 1))
            relative = error / max(sum(abs(ref[i]) for i in range(1, STEPS + 1)), 1e-12)
            print(json.dumps({"strategy": strategy, "relative_mean_error": relative}))
            if not math.isfinite(relative) or relative > args.tolerance:
                raise RuntimeError(f"{strategy} loss differs from single-machine training.")
    if args.mode != "parity":
        recovery(client, args)


if __name__ == "__main__":
    main()
