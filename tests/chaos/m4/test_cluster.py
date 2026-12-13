"""Real Ray processes, with no global 'ray stop' or shared session."""

# pyright: reportMissingImports=false
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("mrl_adapter_verl")
from mrl_adapter_verl.cluster import Completion, addresses, cluster, release, wait_for_head

from mrl_runtime.adapter import Allocation


def test_peer_must_be_in_measured_group():
    with pytest.raises(ValueError, match=r"Address|address|empty"):
        addresses(Allocation(world_size=2))


@pytest.mark.parametrize("mode", ["single", "failure", "pair"])
def test_driver_lifecycle(mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = dict(os.environ, MRL_RAY_TOKEN=secrets.token_hex(32))
    args = [sys.executable, __file__, port]
    with subprocess.Popen([*args, mode], env=env, start_new_session=True) as head:
        try:
            if mode == "pair":
                subprocess.run(
                    [*args, "peer"], env=env, check=True, timeout=90, start_new_session=True
                )
            assert head.wait(timeout=100) == 0
        finally:
            if head.poll() is None:
                head.kill()


def driver(port, mode):
    import ray  # noqa: PLC0415

    host, assigned = "", "0"
    allocation = Allocation()
    if mode in ("pair", "peer"):
        allocation = Allocation(
            world_size=2,
            node_rank=int(mode == "peer"),
            role_endpoints={
                "master_addr": "127.0.0.1",
                "local_addr": "127.0.0.1",
                "peers": "127.0.0.1",
                "master_port": port,
                "fencing_epoch": "1",
            },
        )
    try:
        with cluster(allocation, Path("/tmp"), "cpu-test") as ray:
            if mode == "peer":
                wait_for_head(ray, allocation, threading.Event())
                return
            host, assigned = ray.get_runtime_context().gcs_address.rsplit(":", 1)
            assert ray.get(ray.remote(lambda: 42).remote(), timeout=30) == 42
            if mode == "failure":
                raise ArithmeticError
            if mode == "pair":
                control = ray.remote(num_cpus=0)(Completion).options(name="completion").remote()
                release(ray, control, 1)
    except ArithmeticError:
        assert mode == "failure"
    assert not ray.is_initialized()
    with socket.socket() as sock:
        assert sock.connect_ex((host, int(assigned))) != 0


if __name__ == "__main__":
    driver(*sys.argv[1:])


def test_killed_driver_releases_listener(tmp_path):
    marker = tmp_path / "gcs"
    script = """
import sys, time
from pathlib import Path
from mrl_adapter_verl.cluster import cluster
from mrl_runtime.adapter import Allocation
with cluster(Allocation(), Path(sys.argv[2]), 'crash') as ray:
    import json
    from ray._private.worker import _global_node
    tmp = _global_node.get_temp_dir_path()
    info = [ray.get_runtime_context().gcs_address, tmp, str(Path(tmp).resolve())]
    Path(sys.argv[1]).write_text(json.dumps(info), encoding="utf-8")
    time.sleep(60)
"""
    scratch = tmp_path / "a-normal-agent-attempt-with-a-long-staging-path" / "scratch"
    scratch.mkdir(parents=True)
    run_killed_worker(script, marker, str(scratch))


def run_killed_worker(script, marker, scratch):
    import time  # noqa: PLC0415

    with subprocess.Popen(
        [sys.executable, "-c", script, str(marker), scratch], start_new_session=True
    ) as p:
        try:
            for _ in range(300):
                if marker.exists() and marker.stat().st_size:
                    break
                time.sleep(0.1)
            address, temp, real = json.loads(marker.read_text(encoding="utf-8"))
        finally:
            p.kill()
    assert Path(real).is_relative_to(Path(scratch).resolve())
    host, port = address.rsplit(":", 1)
    for _ in range(200):
        with socket.socket() as sock:
            if (
                sock.connect_ex((host, int(port))) != 0
                and not Path(temp).is_symlink()
                and not Path(real).exists()
            ):
                return
        time.sleep(0.1)
    pytest.fail("The killed worker left its Ray head or temporary directory behind.")
