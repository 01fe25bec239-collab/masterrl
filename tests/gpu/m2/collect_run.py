"""Collect a real M2 run or wait for an in-flight transfer before a manual fault."""

import argparse
import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TRANSFERRING = "POLICY_VERSION_STATE_TRANSFERRING"


def collect_pages(get, path, cursor_key):
    """Fetch the full history, including rows beyond the first page."""
    parameter = cursor_key.removeprefix("next_")
    items = []
    cursor = None
    while True:
        page = get(path if cursor is None else f"{path}?{urlencode({parameter: cursor})}")
        items.extend(page["items"])
        next_cursor = page[cursor_key]
        if next_cursor is None:
            return items
        if next_cursor == cursor:
            raise ValueError(f"The pagination cursor did not advance for {path}.")
        cursor = next_cursor


def wait_for_transfer(get, run_id):
    """Record the attempt and version before the owner interrupts it."""
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        rows = collect_pages(get, f"/runs/{run_id}/policy-versions", "next_after")
        for row in reversed(rows):
            if row["summary"]["state"] == TRANSFERRING:
                return {"run_id": run_id, "observed_at": datetime.now(UTC).isoformat(), **row}
        time.sleep(0.2)
    raise TimeoutError("No in-flight transfer was observed. Try a longer run or a slower transfer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--wait-transfer", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if re.fullmatch(r"run_[0-9A-HJKMNP-TV-Z]{26}", args.run_id) is None:
        parser.error("Supply the run ID from the submission.")
    api = os.environ.get("MRL_SERVER", "http://127.0.0.1:8000").rstrip("/")
    secret = os.environ["MRL_LAUNCH_SECRET"]

    def get(path):
        request = Request(f"{api}/api/v1{path}", headers={"x-mrl-launch-secret": secret})
        with urlopen(request, timeout=15) as response:
            return json.load(response)

    if args.wait_transfer:
        result = wait_for_transfer(get, args.run_id)
    else:
        run = f"/runs/{args.run_id}"
        subprocess.run(
            ["just", "invariants"], cwd=Path(__file__).resolve().parents[3], check=True, timeout=180
        )
        result = {
            "run_id": args.run_id,
            "attempts": collect_pages(get, f"{run}/attempts", "next_cursor"),
            "checkpoints": collect_pages(get, f"{run}/checkpoints", "next_cursor"),
            "policy_versions": collect_pages(get, f"{run}/policy-versions", "next_after"),
            "rollout_batches": collect_pages(get, f"{run}/rollout-batches", "next_after"),
            "invariants": [],
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
