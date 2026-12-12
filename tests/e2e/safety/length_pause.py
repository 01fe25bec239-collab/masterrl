"""Replay a recorded length-reward batch against an active CPU trainer."""

from __future__ import annotations

import uuid

from e2e1 import Run, submission  # pyright: ignore[reportMissingImports]
from stack import Stack, StackError, db_id  # pyright: ignore[reportMissingImports]


def length_pause(services: Stack, project: str, model: str, dataset: str) -> dict:
    spec = submission(model, dataset)
    spec["config"]["safety"] = {"detectors": {"D-RH-02": "pause"}}
    run = services.api("POST", f"/projects/{project}/runs", spec, key=str(uuid.uuid4()))["id"]
    e2e = Run(services)
    checkpoint = services.wait(
        lambda: next(
            (c for c in e2e.checkpoints(run) if c["state"] == "COMMITTED" and c["step"] >= 60),
            None,
        ),
        900,
        "a committed checkpoint after length drift",
    )
    # The SFT trainer supplies real checkpoints. Replay RL-only readings at the P22 boundary.
    services.sql(
        """
        WITH batch AS (
          INSERT INTO metric_batches
            (run_id, org_id, attempt_id, agent_seq, point_count, min_step, max_step)
          SELECT id, org_id, :'attempt', -1, 153, 10, 60 FROM runs WHERE id = :'run'
          RETURNING id, org_id, run_id, attempt_id
        ), series AS (
          INSERT INTO metric_series (org_id, run_id, name, freshness, declared)
          SELECT org_id, run_id, name, 'live', true FROM batch CROSS JOIN
            unnest(ARRAY['rl/completion/mean_tokens','rl/reward/mean',
                         'rl/completion/reward_length_spearman']) name
          RETURNING id, name
        )
        INSERT INTO metric_points (series_id, attempt_id, attempt_no, batch_id, step, ts, value)
        SELECT series.id, batch.attempt_id, 1, batch.id, step, now(),
          CASE WHEN series.name LIKE '%spearman' THEN 1 WHEN step <= 50 THEN 10 ELSE 20 END
        FROM series CROSS JOIN batch CROSS JOIN generate_series(10,60) step;
        """,
        run=db_id(run),
        attempt=db_id(checkpoint["attempt_id"]),
    )
    services.wait_run(run, {"PAUSED"}, seconds=300)
    reason = services.sql(
        "SELECT payload #>> '{reason,message}' FROM outbox_events "
        "WHERE type = 'job.pause_requested' AND payload->>'run_id' = :'run'",
        run=run,
    )
    alerts = services.api("GET", f"/alerts?run={run}")["items"]
    events = services.api("GET", f"/runs/{run}/safety-events")["items"]
    for items in (alerts, events):
        if not reason or not any(
            item["code"] == "MRL-RWD-372"
            and item["details"]["action"] == "pause"
            and item["details"].get("message") == reason
            for item in items
        ):
            raise StackError(f"The length detector's pause reason was missing: {items}")
    status, problem = services.call("POST", f"/checkpoints/{checkpoint['id']}:promote")
    if status != 409 or problem.get("code") != "MRL-MODEL-377":
        raise StackError(f"Promotion of the suspect checkpoint answered {status}: {problem}")
    return {
        "state": "PAUSED",
        "reason": reason,
        "checkpoint": checkpoint["id"],
        "promotion": status,
    }
