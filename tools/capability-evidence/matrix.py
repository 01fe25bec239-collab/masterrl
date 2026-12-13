"""Generate support-matrix.yaml (JSON subset of YAML) from bundles and CI records."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLES = ROOT / "crates/mrl-server/engines/first_party"
OUTPUT = ROOT / "support-matrix.yaml"
RUN = re.compile(r"https://github\.com/01fe25bec239-collab/masterrl/actions/runs/[1-9][0-9]*")


def verified_records(folder: Path, public_key: Path | None) -> list[dict]:
    """Only the protected CI signing key can attest a run. Sign the exact JSON bytes."""
    rows = []
    for file in sorted(folder.glob("*.json")):
        if not public_key:
            raise ValueError("Supply the CI public key to check these records.")
        data = file.read_bytes()
        subprocess.run(
            [
                "openssl",
                "dgst",
                "-sha256",
                "-verify",
                str(public_key),
                "-signature",
                str(file.with_suffix(".sig")),
            ],
            input=data,
            check=True,
            capture_output=True,
        )
        row = json.loads(data)
        if row["suite"] != "TC7" or not RUN.fullmatch(row["run"]):
            raise ValueError(f"Invalid conformance record: {file}")
        rows.append(row)
    return rows


def matrix(bundles: Path, records: list[dict], now: datetime) -> list[dict]:
    """A later failure cancels a pass. Equal timestamps resolve to failure."""
    cells = []
    for file in sorted(bundles.glob("*.json")):
        data = file.read_bytes()
        bundle = json.loads(data)
        if bundle["dev_only"] or bundle["kind"] != "engine":
            continue
        doc = bundle["manifest"]
        meta = doc["metadata"]
        for method in doc["spec"]["algorithms"]:
            for hardware in sorted(doc["spec"]["hardware"]["accelerators"]):
                key = {
                    "engine": meta["name"],
                    "version": meta["version"],
                    "algorithm": method["id"],
                    "hardware": hardware,
                    "bundle_sha256": hashlib.sha256(data).hexdigest(),
                }
                matching = [
                    (datetime.fromisoformat(r["at"]), r["passed"] is not True, r["run"])
                    for r in records
                    if all(r[k] == v for k, v in key.items())
                ]
                cell = {**key, "label": "Estimated"}
                if matching:
                    when, failed, run = max(matching)
                    expiry = when + timedelta(days=14)
                    if not failed and when <= now < expiry:
                        cell.update(label="Verified", run=run, expires=expiry.isoformat())
                cells.append(cell)
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--public-key", type=Path)
    parser.add_argument("--records", type=Path, default=Path(__file__).parent / "records")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        key = args.public_key
        if key is None and (pem := os.environ.get("MRL_TC7_PUBLIC_KEY")):
            key = Path(tmp) / "tc7.pem"
            key.write_text(pem, encoding="ascii")
        evidence = verified_records(args.records, key)
    content = json.dumps(matrix(BUNDLES, evidence, datetime.now(UTC)), indent=2) + "\n"
    if args.check:
        if args.output.read_text(encoding="utf-8") != content:
            raise SystemExit("Run tools/capability-evidence/matrix.py to refresh the matrix.")
    else:
        args.output.write_text(content, encoding="utf-8")
