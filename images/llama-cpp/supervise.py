"""Tie the upstream server's lifetime to a pipe held by the service worker."""

import select
import subprocess
import sys
from pathlib import Path

with subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL) as process:
    try:
        while process.poll() is None:
            if select.select([sys.stdin], [], [], 0.2)[0]:
                break  # EOF also arrives when the worker is killed.
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

# The worker normally cleans this directory. On a hard kill only we remain.
Path("llama.sock").unlink(missing_ok=True)
