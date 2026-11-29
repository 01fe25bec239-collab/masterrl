"""Select rollout evidence before any text is written to staging."""

import hashlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def sampled(rows, *, batch_no, restricted_pii, run_id):
    """Select the first 50 batches, reward tails, failures and a stable 2% sample."""
    if restricted_pii or not rows:
        return []
    if batch_no < 0:
        raise ValueError("Batch numbers start at zero")
    if batch_no < 50:
        return list(rows)
    ranked = sorted(
        (r for r in rows if r["reward_total"] is not None and math.isfinite(r["reward_total"])),
        key=lambda r: (r["reward_total"], r["sample_id"]),
    )
    count = math.ceil(len(ranked) / 100)
    tails = {r["sample_id"] for r in ranked[:count] + ranked[-count:]} if count else set()
    selected = []
    for row in rows:
        sample = row["sample_id"]
        digest = hashlib.sha256(f"{run_id}\0{batch_no}\0{sample}".encode()).digest()
        if row["status"] != "OK" or sample in tails or int.from_bytes(digest[:8]) < 2**64 // 50:
            selected.append(row)
    return selected


@dataclass(frozen=True)
class RolloutArchive:
    """The staging area and dataset privacy policy for one run."""

    staging: Path
    run_id: str
    restricted_pii: bool

    def stage(self, rows, *, policy_version, batch_no):
        """Stage an archive atomically and return its relative object key."""
        if (
            type(policy_version) is not int
            or type(batch_no) is not int
            or min(policy_version, batch_no) < 0
        ):
            raise ValueError("Policy version and batch number must be non-negative integers")
        chosen = sampled(
            rows, batch_no=batch_no, run_id=self.run_id, restricted_pii=self.restricted_pii
        )
        if not chosen:
            return None
        key = Path("rollouts", str(policy_version), f"{batch_no}.parquet")
        dest = self.staging / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            name = tmp.name
        try:
            pq.write_table(pa.Table.from_pylist(chosen), name)
            Path(name).replace(dest)
        finally:
            Path(name).unlink(missing_ok=True)
        return key.as_posix()
