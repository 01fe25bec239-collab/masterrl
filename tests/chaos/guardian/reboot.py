# /// script
# requires-python = ">=3.11"
# ///
"""Interrupt a CPU training run three times and verify its committed checkpoints survive."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e2e" / "m1"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e2e" / "safety"))
import stack  # pyright: ignore[reportMissingImports]
from chaos import Chaos
from e2e1 import Run  # pyright: ignore[reportMissingImports]
from length_pause import length_pause  # pyright: ignore[reportMissingImports]
from stack import Stack, StackError, db_id, fresh_work  # pyright: ignore[reportMissingImports]

if target_dir := os.environ.get("CARGO_TARGET_DIR"):
    stack.BIN = Path(target_dir) / "debug"


def main() -> int:
    services = Stack(
        work=fresh_work("guardian-reboots"),
        db_name=f"mrl_guard_{uuid.uuid4().hex[:8]}",
        own_storage=True,
    )
    facts: dict = {"interruptions": []}
    try:
        services.up()
        e2e = Run(services)
        pins = e2e.seed()
        facts["length_reward"] = length_pause(services, *pins)
        chaos = Chaos(services, e2e, *pins)
        run = chaos.submit("guardian-reboot")
        for number in range(1, 4):
            committed = {checkpoint["id"] for checkpoint in chaos.committed(run)}
            workers = chaos.worker_pids(run)
            services.stop_agent(kill=True)
            chaos.kill_workers(workers)
            committed |= {checkpoint["id"] for checkpoint in chaos.committed(run)}
            services.start_agent()
            expected_checkpoint = None
            if number < 3:

                def restarted(expected: int = number + 1) -> str | None:
                    state = services.run_state(run)["state"]
                    if state in ("PAUSED", "FAILED", "CANCELLED", "COMPLETED"):
                        raise StackError(f"Run became {state} during recovery {expected - 1}.")
                    attempts = services.api("GET", f"/runs/{run}/attempts")["items"]
                    return next(
                        (
                            attempt["id"]
                            for attempt in attempts
                            if attempt["attempt_no"] == expected and attempt["state"] == "RUNNING"
                        ),
                        None,
                    )

                attempt_id = db_id(services.wait(restarted, 300, f"recovery {number}"))
                # A pending save can commit after the kill. Both events hold the same job lock.
                expected_checkpoint = services.sql(
                    "SELECT c.payload->>'checkpoint_id' FROM outbox_events c "
                    "WHERE c.type = 'checkpoint.committed' AND c.payload->>'run_id' = :'run' "
                    "AND c.id < (SELECT id FROM outbox_events WHERE type = 'attempt.created' "
                    "AND aggregate_id = :'attempt') "
                    "ORDER BY (c.payload->>'step')::bigint DESC, c.id LIMIT 1",
                    run=run,
                    attempt=attempt_id,
                )
                checkpoint = services.sql(
                    "SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = :'attempt'",
                    attempt=attempt_id,
                )
                if not expected_checkpoint or checkpoint != str(db_id(expected_checkpoint)):
                    raise StackError(
                        f"Recovery chose {checkpoint}, expected {expected_checkpoint}."
                    )
            else:
                end = services.wait_run(run, {"FAILED"}, seconds=300)
                reason = (end.get("state_reason") or {}).get("message", "")
                if "twice" not in reason:
                    raise StackError(f"The third interruption did not ask the owner: {end}")
                alerts = services.api("GET", f"/alerts?run={run}")["items"]
                events = services.api("GET", f"/runs/{run}/safety-events")["items"]
                for items in (alerts, events):
                    if not any(
                        item["code"] == "MRL-NODE-371"
                        and item["details"]["action"] == "review_resume"
                        and item["details"].get("message") == reason
                        for item in items
                    ):
                        raise StackError(f"The recovery decision was missing: {items}")
            remaining = {
                checkpoint["id"]
                for checkpoint in e2e.checkpoints(run)
                if checkpoint["state"] == "COMMITTED"
            }
            # Run the same checker as just invariants without rebuilding during training.
            checked = subprocess.run(
                [str(stack.BIN / "mrl-invariants")],
                env={
                    **os.environ,
                    "DATABASE_URL": services.db_url,
                    "MRL_DATABASE__URL": services.db_url,
                },
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if not committed <= remaining or checked.returncode:
                raise StackError(
                    f"Checkpoint progress changed: {committed - remaining}. "
                    f"{checked.stdout.strip()} {checked.stderr.strip()}"
                )
            facts["interruptions"].append(
                {
                    "number": number,
                    "committed_checkpoints": len(remaining),
                    "resume_checkpoint": expected_checkpoint,
                    "invariants": "clean",
                }
            )
        facts["ok"] = True
        return 0
    except (StackError, RuntimeError, KeyError) as error:
        facts.update(ok=False, error=str(error))
        raise
    finally:
        (services.work / "summary.json").write_text(json.dumps(facts, indent=2) + "\n")
        services.down()


if __name__ == "__main__":
    sys.exit(main())
