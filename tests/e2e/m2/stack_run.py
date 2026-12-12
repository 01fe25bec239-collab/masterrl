"""Exercise RL launch, policy/reward relay, checkpoint and resume on the real CPU stack."""

import hashlib
import json
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m1"))
from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]
from stack import TRL, Stack, StackError, db_id, fresh_work, log, sha256_file  # pyright: ignore[reportMissingImports]

TRL_VERSION = next(
    line.split(":", 1)[1].strip()
    for line in (TRL / "src/mrl_adapter_trl/mrl-engine.yaml").read_text("utf-8").splitlines()
    if line.startswith("  version:")
)


def prompt_dataset(stack: Stack, project: str) -> str:
    data = b'{"prompt":"1+1?","reference":"2"}\n{"prompt":"2+2?","reference":"4"}\n'
    dataset = stack.api("POST", f"/projects/{project}/datasets", {"name": "m2 prompts"})["id"]
    upload = stack.api(
        "POST",
        "/uploads",
        {
            "project_id": project,
            "filename": "prompts.jsonl",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    )["id"]
    ticket = stack.api("POST", f"/uploads/{upload}:presign")["tickets"][0]["ticket"]["url"]
    assert ticket.startswith("/api/v1/transfer/")
    request = urllib.request.Request(
        stack.url + ticket, method="PUT", data=data, headers={"x-mrl-launch-secret": stack.secret}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        assert 200 <= response.status < 300
    stack.api("POST", f"/uploads/{upload}:complete")
    version = stack.api(
        "POST",
        f"/datasets/{dataset}/versions",
        {"source": "upload", "schema_id": "rl.prompt.v1", "uploads": [upload]},
    )["id"]

    def ready():
        result = stack.api("GET", f"/dataset-versions/{version}")
        assert result["state"] != "INVALID", result
        return result["state"] == "READY"

    stack.wait(ready, 180, "RL prompt dataset validation")
    return version


def published_reward(stack: Stack, project: str) -> str:
    policy = {
        "apiVersion": "mrl.dev/reward/v1",
        "kind": "RewardPolicy",
        "metadata": {"name": "m2-math", "signal": "scalar.sequence"},
        "spec": {
            "components": [{"id": "correct", "use": "builtin/math.verify@1", "weight": 1.0}],
            "aggregation": {"method": "weighted_sum", "where": "platform"},
            "failure": {
                "on_timeout": {"action": "fallback", "fallback_value": 0.0},
                "on_error": {"action": "fallback", "fallback_value": 0.0},
                "max_failure_rate": 0.2,
            },
            "tests": "tests.yaml",
        },
    }
    cases = [
        {
            "name": name,
            "sample": {
                "prompt": "1+1?",
                "completion": f"<think>x</think><answer>{answer}</answer>",
                "reference": "2",
            },
            "expect": {"components": {"correct": wanted}},
        }
        for name, answer, wanted in [("right", "2", 1.0), ("wrong", "3", 0.0)]
    ]
    reward = stack.api(
        "POST",
        f"/projects/{project}/rewards",
        {"name": "m2-math", "version": {"policy": policy, "test_cases": cases}},
    )["versions"][0]["id"]
    report = stack.api("POST", f"/reward-versions/{reward}:test")
    stack.wait_job(report["job_id"])

    def publishable():
        version = stack.api("GET", f"/reward-versions/{reward}")
        if version["state"] == "FAILED_TESTS":
            raise RuntimeError(f"The M2 reward checks failed: {version}")
        return version["publishable"]["ok"]

    stack.wait(publishable, 30, "the reward test report to settle")
    result = stack.api("POST", f"/reward-versions/{reward}:publish")
    assert result["state"] == "PUBLISHED", result
    return reward


def install_mock_rollout(stack: Stack) -> None:
    """Give this stack a CPU rollout role and its test backend."""
    stack.sql(
        """UPDATE engine_versions ev SET manifest = jsonb_set(jsonb_set(jsonb_set(
                ev.manifest, '{spec,capabilities,rollout,providers}',
                (ev.manifest #> '{spec,capabilities,rollout,providers}') - 'hf-generate'),
                '{spec,topology,roles}', (ev.manifest #> '{spec,topology,roles}')
                  || '[{"id":"rollout","kind":"rollout_server","environment":"cpu-uv",
                         "count":1,"reportsVia":"worker_protocol"}]'::jsonb),
                '{spec,runtimes}', (ev.manifest #> '{spec,runtimes}')
                  || '[{"role":"rollout","runtime_ref":"cpu-uv"}]'::jsonb)
           FROM training_engines te
           WHERE te.id=ev.engine_id AND te.name='trl' AND ev.version=:'version'""",
        version=TRL_VERSION,
    )
    digest = sha256_file(TRL / "uv.lock")
    envs = stack.work / "agent-state" / "envs"
    (worker,) = envs.glob(f"uv-sha256-{digest}-*/bin/mrl-worker")
    source = worker.read_text(encoding="utf-8")
    body = Path(__file__).with_name("stack_peer.py").read_text(encoding="utf-8")
    inject = body + "\ninstall()\n"
    marker = 'if __name__ == "__main__":'
    assert source.count(marker) == 1, worker
    patched = worker.with_name("mrl-worker-m2")
    patched.write_text(source.replace(marker, inject + "\n" + marker), encoding="utf-8")
    patched.chmod(worker.stat().st_mode & 0o777)
    patched.replace(worker)


def check_run(stack: Stack, run: str, step: int, reward: str) -> tuple[str, int]:
    try:
        result = stack.wait_run(run, {"COMPLETED"}, 300)
    except StackError as error:
        current = stack.run_state(run)
        raise StackError(f"{error}: {current['state']} {current.get('state_reason')}") from error
    final = result["final_checkpoint_id"]
    row = stack.api("GET", f"/checkpoints/{final}")
    assert row["state"] == "COMMITTED", row
    assert row["step"] == step, row
    policy = int(
        stack.sql("SELECT policy_version FROM checkpoints WHERE id=:'id'", id=db_id(final))
    )

    def recorded():
        return (
            stack.sql(
                """WITH verified AS (
                    SELECT version, attempt_id FROM policy_versions
                    WHERE run_id=:'run'
                      AND summary->>'state' IN (
                        'POLICY_VERSION_STATE_ACTIVE', 'POLICY_VERSION_STATE_SUPERSEDED',
                        'POLICY_VERSION_STATE_ORPHANED'
                      )
                      AND summary->>'fingerprint' <> ''
                      AND (summary->>'acked_workers')::int = 1
                      AND (summary->>'probe_delta')::double precision BETWEEN 0 AND 0.05
                ), batches AS (
                    SELECT attempt_id, summary FROM rollout_batches WHERE run_id=:'run'
                )
                SELECT EXISTS (SELECT FROM verified WHERE version=:'policy')
                    AND EXISTS (SELECT FROM batches)
                    AND NOT EXISTS (
                        SELECT FROM batches b LEFT JOIN verified v
                          ON v.attempt_id=b.attempt_id
                          AND v.version=(b.summary->>'policy_version_min')::bigint
                        WHERE v.version IS NULL
                          OR b.summary->'policy_version_min'
                             IS DISTINCT FROM b.summary->'policy_version_max'
                          OR b.summary->>'reward_version_id' IS DISTINCT FROM :'reward'
                          OR (b.summary->>'n_samples')::int <= 0
                          OR b.summary->'lag_histogram' IS DISTINCT FROM
                             jsonb_build_object('0', b.summary->'n_samples')
                    )
                    AND EXISTS (SELECT FROM metric_points p JOIN metric_series s ON p.series_id=s.id
                                WHERE s.run_id=:'run' AND s.name='reward/mean')""",
                run=db_id(run),
                policy=policy,
                reward=reward,
            )
            == "t"
        )

    stack.wait(recorded, 30, "stored policy proof, attributed zero-lag rollouts and reward metrics")
    (attempt,) = stack.api("GET", f"/runs/{run}/attempts")["items"]
    saved = stack.work / "agent-state" / "jobs" / attempt["id"] / "attempt.json"
    record = json.loads(saved.read_text(encoding="utf-8"))
    assert set(record["prepared"]) == set(record["started"]) == {"trainer", "rollout"}, record
    workers = {worker["role_id"]: worker["identity"] for worker in record["workers"]}
    assert workers.keys() == {"trainer", "rollout"}
    assert workers["trainer"] != workers["rollout"]
    return final, policy


def main() -> None:
    stack = Stack(work=fresh_work("m2"), db_name=f"mrl_m2_{uuid.uuid4().hex[:8]}")
    try:
        stack.up({"trl"})
        project, model, _ = Run(stack).seed()
        dataset = prompt_dataset(stack, project)
        reward = published_reward(stack, project)
        sub = submission(model, dataset)
        sub.update(
            name="m2-grpo",
            algorithm_id="grpo",
            reward_version_id=reward,
            config={
                "common": {
                    "engine": f"trl@{TRL_VERSION}",
                    "seed": 173,
                    "update": {"strategy": "full"},
                },
                "engine": {
                    "max_steps": 1,
                    "num_generations": 2,
                    "per_device_train_batch_size": 2,
                    "max_completion_length": 4,
                    "save_steps": 1,
                },
                "rollout": {"mode": "hf"},
                "reward": {"version_id": "submitted-config"},
            },
        )
        checked = stack.api("POST", f"/projects/{project}/runs:validate", sub)
        assert checked["ok"], checked
        assert "reward" not in checked["resolved_config"], checked
        assert checked["checked"] == "l1", checked
        install_mock_rollout(stack)
        sub["resources"]["roles"][0].update(cpu_millis=1000, mem_bytes=3 << 30)
        sub["resources"]["roles"].append(
            {
                "role": "rollout",
                "replicas": 1,
                "gpu_count": 0,
                "cpu_millis": 1000,
                "mem_bytes": 1 << 30,
            }
        )
        run = stack.api("POST", f"/projects/{project}/runs", sub, key="m2-first")["id"]
        checkpoint, policy = check_run(stack, run, 1, reward)
        branch = stack.api(
            "POST",
            f"/runs/{run}:branch",
            {"checkpoint_id": checkpoint, "config_patch": {"engine": {"max_steps": 2}}},
            key="m2-resume",
        )
        assert branch["parent_checkpoint_id"] == checkpoint, branch
        final, newer = check_run(stack, branch["id"], 2, reward)
        assert newer > policy, (policy, newer)
        recovered = stack.sql(
            """SELECT EXISTS (SELECT FROM policy_versions WHERE run_id=:'run' AND version<:'newer'
               AND summary->>'state'='POLICY_VERSION_STATE_ABORTED')""",
            run=db_id(branch["id"]),
            newer=newer,
        )
        assert recovered == "t", "The resumed rollout did not reject and retry its stale policy."
        violations = stack.invariants()
        assert not violations, violations
        log(f"M2 PASS: {run} committed {checkpoint} and {branch['id']} resumed to {final}")
    finally:
        stack.down()
        log(f"M2 evidence: {stack.work}")


if __name__ == "__main__":
    main()
