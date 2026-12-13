import json
import os
import subprocess
import sys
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


def test_cli_checks_signed_records_using_ci_key(tmp_path):
    public = tmp_path / "public.pem"
    key = tmp_path / "private.pem"
    subprocess.run(["openssl", "genrsa", "-out", key, "2048"], check=True)
    subprocess.run(["openssl", "rsa", "-in", key, "-pubout", "-out", public], check=True)
    cell = matrix(BUNDLES, [], NOW)[0]
    record = dict(
        cell,
        suite="TC7",
        at=datetime.now(UTC).isoformat(),
        passed=True,
        run="https://github.com/01fe25bec239-collab/masterrl/actions/runs/321",
    )
    path = tmp_path / "test.json"
    output = tmp_path / "matrix.yaml"
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("matrix.py")),
        "--records",
        str(tmp_path),
        "--output",
        str(output),
    ]
    env = {**os.environ, "MRL_TC7_PUBLIC_KEY": public.read_text()}
    for passed in (True, False):
        record["passed"] = passed
        path.write_text(json.dumps(record))
        subprocess.run(
            ["openssl", "dgst", "-sha256", "-sign", key, "-out", path.with_suffix(".sig"), path],
            check=True,
        )
        subprocess.run(cmd, check=True, env=env)
        subprocess.run([*cmd, "--check"], check=True, env=env)
        assert json.loads(output.read_text())[0]["label"] == ("Verified" if passed else "Estimated")
    path.write_text("{}")
    assert subprocess.run(cmd, check=False, env=env, capture_output=True).returncode != 0
