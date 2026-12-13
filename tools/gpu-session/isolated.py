"""Run the existing Mac and Tier G suites with session-owned work directories."""

import importlib
import json
import os
import re
import socket
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

TESTS = Path(__file__).resolve().parents[2] / "tests"


@contextmanager
def work(parent):
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        yield Path(directory)


@contextmanager
def remote(ssh, hostname, session):
    if not re.fullmatch("mrl_tierg_[0-9a-f]{8}", session):
        raise RuntimeError("Invalid remote session name.")
    if ssh("hostname").strip() != hostname:
        raise RuntimeError("The SSH hostname does not match the selected agent.")
    # Reserve a new directory before Tier G starts. Never clean a pre-existing path.
    root = f'"$HOME/mrl-tier-g/{session}"'
    ssh(f'umask 077 && mkdir -p "$HOME/mrl-tier-g" && mkdir {root}')
    try:
        yield
    finally:
        ssh(f"rm -rf -- {root}")


def run(suite, hostname, output):
    mac = suite == "wave-08"
    sys.path.insert(0, str(TESTS / ("mac" if mac else "gpu/m1")))
    driver: Any = importlib.import_module("e2e_mac" if mac else "tier_g")
    with ExitStack() as cleanup:
        scratch = cleanup.enter_context(work(os.environ["TMPDIR"]))
        driver.fresh_work = lambda name: scratch
        if mac:
            if socket.gethostname() != hostname:
                raise RuntimeError("Select the local Mac.")
        else:

            class Session(driver.TierG):
                def connect(self):
                    cleanup.enter_context(remote(self.ssh, hostname, self.stack.db_name))
                    self.args.remote_export = (
                        self.ssh('printf %s "$HOME"')
                        + "/mrl-tier-g/"
                        + self.stack.db_name
                        + "/export"
                    )
                    super().connect()

            driver.TierG = Session
        if driver.main() != 0:
            raise RuntimeError("The GPU workload failed. Check the filtered session log.")
        summary = json.loads((scratch / "summary.json").read_text())
        if mac:
            checks = importlib.import_module("test_mac_e2e")
            checks.test_every_stage_holds(summary)
            checks.test_resume_continues_the_loss_curve(summary)
            checks.test_numbers_are_recorded(summary)
        summary["hostname"] = hostname
        output.write_text(json.dumps(summary))


if __name__ == "__main__":
    wave, host, result = sys.argv[1:4]
    del sys.argv[1:4]
    run(wave, host, Path(result))
