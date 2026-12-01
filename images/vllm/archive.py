"""Select rollout evidence before any text is written to staging."""

import filecmp
import hashlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MAX_ARCHIVE_BYTES = 64 << 20


def sampled(rows, *, batch_no, restricted_pii, run_id):
    """Select the first 50 batches, reward tails, failures and a stable 2% sample."""
    if restricted_pii is not False:
        return []
    if batch_no < 0:
        raise ValueError("Batch numbers start at zero")
    rows = list(rows)
    if batch_no < 50:
        return rows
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

    @classmethod
    def from_launch(cls, staging, run_id, job_spec):
        """Honor the server's resolved dataset privacy before staging any sample text."""
        return cls(staging, run_id, job_spec.get("rollout_archive_allowed") is not True)

    def stage_batch(self, rows, *, policy_version, batch_no):
        """Return the bounded file descriptor for RolloutBatchSummary.staged_archive."""
        relative = self.stage(rows, policy_version=policy_version, batch_no=batch_no)
        if relative is None:
            return None
        with (self.staging / relative).open("rb") as file:
            size = (self.staging / relative).stat().st_size
            if not 1 <= size <= MAX_ARCHIVE_BYTES:
                raise ValueError("A rollout archive must fit in 64 MiB")
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return {"policy_version": policy_version, "size": size, "sha256": digest}

    def stage(self, rows, *, policy_version, batch_no):
        """Stage an immutable archive and return its relative path for upload."""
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
            path = Path(tmp.name)
        try:
            # Infer types from complete columns so optional fields survive in any row.
            columns = {key for row in chosen for key in row}
            table = pa.table(
                {
                    key: pa.array(
                        [row.get(key) for row in chosen],
                        type=pa.map_(pa.string(), pa.float64()) if key == "components" else None,
                    )
                    for key in sorted(columns)
                }
            )
            pq.write_table(table, path)
            if not 1 <= path.stat().st_size <= MAX_ARCHIVE_BYTES:
                raise ValueError("A rollout archive must fit in 64 MiB")
            try:
                dest.hardlink_to(path)
            except FileExistsError:
                if not filecmp.cmp(path, dest, shallow=False):
                    raise ValueError("This rollout batch already has a different archive") from None
        finally:
            path.unlink(missing_ok=True)
        return key.as_posix()
