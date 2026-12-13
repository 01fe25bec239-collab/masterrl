"""Create a signed install request with a local Ed25519 publisher key."""

import argparse
import base64
import hashlib
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path


def encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path, help="Ed25519 private key in PEM format")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "src/adapter_hello/mrl-engine.yaml").read_text(encoding="utf-8"))
    if (
        manifest["spec"]["runtime"]["environments"][0]["lockSha256"]
        != hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()
    ):
        parser.error("Update the manifest lock hash before signing.")
    verifier = runpy.run_path(str(root.parents[1] / "crates/mrl-agent/src/probe/verify.py"))
    doc = {
        "kind": "engine",
        "source": verifier["source_digest"](root / "src/adapter_hello"),
        "dev_only": False,
        "manifest": manifest,
        "schemas": {},
    }
    data = verifier["canonical"](doc)
    der = subprocess.check_output(
        ["openssl", "pkey", "-in", args.key, "-pubout", "-outform", "DER"]
    )
    if len(der) != 44 or der[:-32] != bytes.fromhex("302a300506032b6570032100"):
        parser.error("Choose an Ed25519 key.")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bundle.json"
        path.write_bytes(data)
        sig = subprocess.check_output(
            ["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", args.key, "-in", path]
        )
    print(f'publisher_key = "{encode(der[-32:])}"', file=sys.stderr)
    print(f"task = adapter-{hashlib.sha256(data).hexdigest()}", file=sys.stderr)
    print(
        json.dumps(
            {
                "bundle": data.decode(),
                "digest": hashlib.sha256(data).hexdigest(),
                "signature": encode(sig),
            }
        )
    )


if __name__ == "__main__":
    main()
