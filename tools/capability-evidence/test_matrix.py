import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from matrix import BUNDLES, matrix, verified_records

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def test_signature_and_demotion(tmp_path: Path):
    private, public = tmp_path / "key", tmp_path / "pub"
    subprocess.run(["openssl", "genrsa", "-out", private, "2048"], check=True)
    subprocess.run(["openssl", "rsa", "-in", private, "-pubout", "-out", public], check=True)
    cell = matrix(BUNDLES, [], NOW)[0]
    assert cell.pop("label") == "Estimated"
    record = dict(
        cell,
        suite="TC7",
        at=NOW.isoformat(),
        passed=True,
        run="https://github.com/01fe25bec239-collab/masterrl/actions/runs/1234",
    )
    path = tmp_path / "run.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    subprocess.run(
        ["openssl", "dgst", "-sha256", "-sign", private, "-out", path.with_suffix(".sig"), path],
        check=True,
    )
    rows = verified_records(tmp_path, public)
    assert matrix(BUNDLES, rows, NOW)[0]["label"] == "Verified"
    for when in (NOW + timedelta(days=14), NOW - timedelta(seconds=1)):
        assert matrix(BUNDLES, rows, when)[0]["label"] == "Estimated"
    for edit in ({"passed": False}, {"version": "old"}, {"bundle_sha256": "wrong"}):
        assert matrix(BUNDLES, [{**record, **edit}], NOW)[0]["label"] == "Estimated"
    assert matrix(BUNDLES, [*rows, dict(record, passed=False)], NOW)[0]["label"] == "Estimated"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):
        verified_records(tmp_path, public)
