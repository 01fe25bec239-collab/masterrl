"""Run DPO and reward modeling with the real core, storage, agent and installed worker."""

import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m1"))
from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]
from stack import PG, ROOT, Stack, db_id, fresh_work, log  # pyright: ignore[reportMissingImports]


def upload(stack: Stack, project: str) -> str:
    """Exercise actual import, validation and Parquet shard staging."""
    data = (ROOT / "tests/fixtures/datasets/pref.pairwise.v1.jsonl").read_bytes()
    dataset = stack.api("POST", f"/projects/{project}/datasets", {"name": "pairs"})["id"]
    upload_id = stack.api(
        "POST",
        "/uploads",
        {
            "project_id": project,
            "filename": "pairs.jsonl",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    )["id"]
    ticket = stack.api("POST", f"/uploads/{upload_id}:presign")["tickets"][0]["ticket"]["url"]
    assert ticket.startswith("/api/v1/transfer/")
    request = urllib.request.Request(
        stack.url + ticket, method="PUT", data=data, headers={"x-mrl-launch-secret": stack.secret}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        assert 200 <= response.status < 300
    stack.api("POST", f"/uploads/{upload_id}:complete")
    version = stack.api(
        "POST",
        f"/datasets/{dataset}/versions",
        {
            "source": "upload",
            "schema_id": "pref.pairwise.v1",
            "uploads": [upload_id],
        },
    )["id"]

    def ready():
        info = stack.api("GET", f"/dataset-versions/{version}")
        assert info["state"] != "INVALID", info
        return info["state"] == "READY"

    stack.wait(ready, 180, "pair validation")
    return version


def train(stack: Stack, project: str, model: str, dataset: str, method: str) -> None:
    """Check L1, the experimental policy, durable metrics and final checkpoint."""
    body = submission(model, dataset)
    body.update(name=method, algorithm_id=method)
    engine = {"max_steps": 2, "max_length": 128}
    body["config"] = {"common": {"engine": "trl", "update": {"strategy": "lora"}}, "engine": engine}
    if method == "dpo":
        disabled = stack.api(
            "POST", f"/projects/{project}/runs:validate", {**body, "algorithm_id": "orpo"}
        )
        assert not disabled["ok"], disabled
        assert any(i["code"] == "MRL-CAP-022" for i in disabled["issues"]), disabled
        engine["precompute_ref_log_probs"] = True
    # The first L1 probe installs the trainer from the lock in this fresh agent.
    request = urllib.request.Request(
        f"{stack.url}/api/v1/projects/{project}/runs:validate",
        method="POST",
        data=json.dumps(body).encode(),
        headers={"x-mrl-launch-secret": stack.secret, "content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=360) as response:
        checked = json.load(response)
    assert checked["ok"], checked
    assert checked["checked"] == "l1", checked
    assert checked["estimate"]["total_steps"] == 2, checked
    run = stack.api("POST", f"/projects/{project}/runs", body, key=f"p42-{method}")["id"]
    result = stack.wait_run(run, {"COMPLETED"}, 300)
    row = stack.api("GET", f"/checkpoints/{result['final_checkpoint_id']}")
    assert row["state"] == "COMMITTED", row
    assert row["step"] == 2, row
    expected = {"train/loss", "pref/rewards/margins", "pref/rewards/accuracies"}

    def recorded():
        names = stack.sql(
            """SELECT DISTINCT s.name FROM metric_series s
            JOIN metric_points p ON p.series_id=s.id WHERE s.run_id=:'id' AND p.step=2""",
            id=db_id(run),
        )
        return expected <= set(names.splitlines())

    stack.wait(recorded, 30, "stored preference metrics")
    log(f"{method} committed step 2 and reported {sorted(expected)}")


def main() -> None:
    """Own and drop a private S3 service and database even on assertion failure."""
    stack = Stack(
        work=fresh_work("preference"),
        db_name=f"mrl_p42_{uuid.uuid4().hex[:12]}",
        own_storage=True,
        extra_env={"MRL_SUBMISSION__PROBE_TIMEOUT_SECONDS": "300"},
    )
    try:
        stack.up({"trl"})
        project, model, _ = Run(stack).seed()
        dataset = upload(stack, project)
        for method in ("dpo", "reward_model"):
            train(stack, project, model, dataset, method)
        Run(stack).clean("preference training")
    finally:
        stack.down()
        subprocess.run(
            [
                "dropdb",
                "--if-exists",
                "--force",
                "--maintenance-db",
                f"{PG}/masterrl",
                stack.db_name,
            ],
            check=True,
        )
        shutil.rmtree(stack.work)


if __name__ == "__main__":
    main()
