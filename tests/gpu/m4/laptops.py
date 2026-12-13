"""Owner session only, after upstream and GPU profile verification."""

import argparse
import json
import time
from urllib.parse import urlsplit

from mrl_sdk import Client


def submit(client, args, method, nodes):
    request = {
        "name": f"L1 verl {method}",
        "algorithm_id": method,
        "base_model_version_id": args.model,
        "dataset_version_ids": [args.dataset],
        "reward_version_id": args.reward,
        "seeds": {"global": 47},
        "config": {
            "common": {
                "engine": "verl",
                "parallelism": "ddp",
                "seed": 47,
                "update": {"strategy": "full"},
            },
            "engine": {"max_steps": 50, "num_generations": 4, "max_completion_length": 32},
            "rollout": {"mode": "hf"},
        },
        "resources": {
            "roles": [
                {
                    "role": "trainer",
                    "node_ids": nodes,
                    "replicas": len(nodes),
                    "gpu_count": 1,
                    "gpu": {"vendor": "nvidia", "min_vram_bytes": 4 << 30},
                    "cpu_millis": 2000,
                    "mem_bytes": 8 << 30,
                }
            ]
        },
        "max_runtime_seconds": 3600,
    }
    validation = client.call("validate_run", path={"prj": args.project}, body=request)
    if not validation["ok"]:
        raise RuntimeError(validation["issues"])
    run = client.submit_run(args.project, request)["id"]
    deadline = time.monotonic() + 3660
    while time.monotonic() < deadline:
        row = client.get_run(run)
        if row["state"] == "COMPLETED":
            checkpoint = client.call("get_checkpoint", path={"ckpt": row["final_checkpoint_id"]})
            if checkpoint["state"] != "COMMITTED" or checkpoint["step"] != 50:
                raise RuntimeError("The final save could not be confirmed.")
            metrics = client.call(
                "query_run_metrics", path={"run": run}, query={"series": "rl/reward/mean"}
            )
            print(json.dumps({"run": run, "method": method, "reward": metrics}))
            return
        if row["state"] in ("FAILED", "REJECTED", "CANCELLED"):
            raise RuntimeError(row)
        time.sleep(3)
    raise TimeoutError(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "model", "dataset", "reward", "a", "b"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args()
    client = Client.from_env()
    if args.a == args.b or urlsplit(client.server).scheme != "https":
        parser.error("Use a secure controller and two different machines.")
    for method in ("ppo", "grpo"):
        submit(client, args, method, [args.a, args.b])
