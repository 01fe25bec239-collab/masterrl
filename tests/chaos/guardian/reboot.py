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


def hold_newer_checkpoints(services: Stack, chaos: Chaos, run: str) -> tuple[dict, dict]:
    first, newer, *_ = sorted(chaos.committed(run, at_least=2), key=lambda c: c["step"])
    # Mark the second save and any later saves from this attempt, including in-flight saves.
    services.sql(
        """
        BEGIN;
        SELECT id FROM jobs WHERE run_id = :'run' FOR UPDATE;
        INSERT INTO safety_holds (run_id, attempt_id, first_suspect_step)
          VALUES (:'run', :'attempt', :'step');
        UPDATE checkpoints SET safety_status = 'SUSPECT'
          WHERE run_id = :'run' AND attempt_id = :'attempt' AND global_step >= :'step';
        COMMIT;
        """,
        run=db_id(run),
        attempt=db_id(newer["attempt_id"]),
        step=newer["step"],
    )
    return first, {"id": newer["id"], "step": newer["step"]}


def verify_recovery_notice(services: Stack, run: str) -> dict:
    end = services.wait_run(run, {"FAILED"}, seconds=300)
    reason = (end.get("state_reason") or {}).get("message", "")
    if "twice" not in reason:
        raise StackError(f"The third interruption did not ask the owner: {end}")
    alerts = services.api("GET", f"/alerts?run={run}")["items"]
    events = services.api("GET", f"/runs/{run}/safety-events")["items"]
    alert = next((item for item in alerts if item["code"] == "MRL-NODE-371"), None)
    event = next((item for item in events if item["code"] == "MRL-NODE-371"), None)
    if (
        not alert
        or not event
        or alert["details"]["action"] != "review_resume"
        or alert["details"].get("message") != reason
        or event["details"] != alert["details"]
    ):
        raise StackError(f"The recovery decision differs from core: {alert}, {event}")
    attempts = services.api("GET", f"/runs/{run}/attempts")["items"]
    failed = next((a for a in attempts if a["attempt_no"] == 3), None)
    if len(attempts) != 3 or not failed or alert["details"].get("attempt_id") != failed["id"]:
        raise StackError(f"The review must precede a fourth attempt: {attempts}, {alert}")
    return alert["details"]


def newest_verified(services: Stack, run: str, cutoff: str, **params: object) -> dict | None:
    """The newest committed, unsuspected checkpoint whose commit event precedes `cutoff`.

    A pending save can commit after a kill. Commits and recovery decisions hold the same
    job lock, so outbox order is the order core saw them in.
    """
    found = services.sql(
        "SELECT json_build_object('id', e.payload->>'checkpoint_id', "
        "'step', c.global_step, 'safety_status', c.safety_status) "
        "FROM outbox_events e JOIN checkpoints c ON c.id = e.aggregate_id "
        "WHERE e.type = 'checkpoint.committed' AND e.payload->>'run_id' = :'run' "
        "AND c.state = 'COMMITTED' AND c.safety_status <> 'SUSPECT' "
        f"AND e.id < ({cutoff}) "
        "ORDER BY c.global_step DESC, c.id DESC LIMIT 1",
        run=run,
        **params,
    )
    return json.loads(found) if found else None


def verify_resumed_checkpoint(services: Stack, run: str, number: int) -> dict:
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
    expected_checkpoint = newest_verified(
        services,
        run,
        "SELECT id FROM outbox_events WHERE type = 'attempt.created' AND aggregate_id = :'attempt'",
        attempt=attempt_id,
    )
    checkpoint = services.sql(
        "SELECT resume_from_checkpoint_id FROM job_attempts WHERE id = :'attempt'",
        attempt=attempt_id,
    )
    if not expected_checkpoint or checkpoint != str(db_id(expected_checkpoint["id"])):
        raise StackError(f"Recovery chose {checkpoint}, expected {expected_checkpoint}.")
    return expected_checkpoint


def main() -> int:
    services = Stack(
        work=fresh_work("guardian-reboots"),
        db_name=f"mrl_guard_{uuid.uuid4().hex[:8]}",
        own_storage=True,
    )
    facts: dict = {"interruptions": []}
    try:
        services.up({"trl"})
        e2e = Run(services)
        pins = e2e.seed()
        facts["length_reward"] = length_pause(services, *pins)
        chaos = Chaos(services, e2e, *pins)
        run = chaos.submit("guardian-reboot")
        first, held = hold_newer_checkpoints(services, chaos, run)
        facts["held_checkpoint"] = held
        committed = set()
        for number in range(1, 4):
            committed.update(checkpoint["id"] for checkpoint in chaos.committed(run))
            workers = chaos.worker_pids(run)
            services.stop_agent(kill=True)
            chaos.kill_workers(workers)
            committed |= {checkpoint["id"] for checkpoint in chaos.committed(run)}
            services.start_agent()
            expected_checkpoint = None
            recovery_notice = None
            if number < 3:
                expected_checkpoint = verify_resumed_checkpoint(services, run, number)
                if number == 1 and expected_checkpoint["id"] != first["id"]:
                    raise StackError(
                        f"First recovery chose {expected_checkpoint}; expected {first['id']}."
                    )
            else:
                recovery_notice = verify_recovery_notice(services, run)
                # Attempts 2 and 3 may save after `first`; the review offers the newest safe one.
                expected_checkpoint = newest_verified(
                    services,
                    run,
                    "SELECT min(id) FROM outbox_events WHERE type = 'guardian.alert.raised' "
                    "AND payload->>'run_id' = :'run' AND payload->>'code' = 'MRL-NODE-371'",
                )
                offered = recovery_notice.get("resume_checkpoint_id")
                if (
                    offered == held["id"]
                    or not expected_checkpoint
                    or offered != expected_checkpoint["id"]
                ):
                    raise StackError(
                        f"Review offered {offered}; expected {expected_checkpoint}, "
                        f"never the held {held['id']}."
                    )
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
            committed.update(remaining)
            facts["interruptions"].append(
                {
                    "number": number,
                    "committed_checkpoints": sorted(remaining),
                    "resume_checkpoint": expected_checkpoint,
                    "recovery_notice": recovery_notice,
                    "invariants": "clean",
                }
            )
        held_status = services.sql(
            "SELECT safety_status FROM checkpoints WHERE id = :'id'",
            id=db_id(held["id"]),
        )
        if held_status != "SUSPECT":
            raise StackError(f"The held checkpoint ended with safety status {held_status!r}.")
        held["safety_status"] = held_status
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
