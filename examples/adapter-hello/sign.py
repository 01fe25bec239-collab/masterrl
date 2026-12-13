"""Create a signed install request with a local Ed25519 publisher key."""

import argparse
import base64
import hashlib
import json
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
    doc = {
        "kind": "engine",
        "source": "adapter-hello",
        "dev_only": False,
        "manifest": manifest,
        "schemas": {},
    }
    data = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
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
