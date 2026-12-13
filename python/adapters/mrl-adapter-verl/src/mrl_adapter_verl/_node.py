"""Own one Ray node in a fresh interpreter, before any worker gRPC threads exist."""

# pyright: reportMissingImports=false
import os
import signal
import sys
from pathlib import Path

from ray._private.node import Node
from ray._private.parameter import RayParams

from .cluster import session_dir


def main():
    os.setsid()
    root, local, head, assigned, rank, seconds = sys.argv[1:]
    port, primary = int(assigned), rank == "0"
    # Node() may retry a missing GCS for minutes. Bound it even if the
    # driver dies during startup. Ray's reaper and the scratch owner see EOF.
    signal.alarm(int(seconds))
    with session_dir(Path(root)) as tmp:
        params = RayParams(
            node_ip_address=local,
            gcs_server_port=port if primary else None,
            gcs_address=None if primary else f"{head}:{port}",
            num_cpus=1,
            num_gpus=0,
            object_store_memory=96 << 20,
            include_dashboard=False,
            temp_dir=tmp,
            no_monitor=True,
            include_log_monitor=False,
        )
        node = Node(params, head=primary, shutdown_at_exit=False, spawn_reaper=True)
        try:
            signal.alarm(0)
            print(tmp, node.address, node.node_id, flush=True)
            sys.stdin.buffer.read()
        finally:
            signal.alarm(15)
            node.kill_all_processes(check_alive=False, allow_graceful=True, wait=True)


if __name__ == "__main__":
    main()
