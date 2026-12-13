"""Real Ray processes, with no global 'ray stop' or shared session."""

# pyright: reportMissingImports=false
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("mrl_adapter_verl")
from mrl_adapter_verl.cluster import (
    Completion,
    RayConnectionError,
    addresses,
    cluster,
    release,
    wait_for_head,
)

from mrl_runtime.adapter import Allocation, JobContext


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

    allocation = Allocation()
    if mode in ("pair", "peer", "missing"):
        allocation = Allocation(
            world_size=2,
            node_rank=int(mode != "pair"),
            role_endpoints={
                "master_addr": "127.0.0.1",
                "local_addr": "127.0.0.1",
                "peers": "127.0.0.1",
                "master_port": port,
                "fencing_epoch": "1",
            },
        )
    if mode == "missing":
        with (
            patch("mrl_adapter_verl.cluster.NODE_START_SECONDS", 1),
            pytest.raises(RuntimeError, match="Ray could not start"),
            cluster(allocation, Path("/tmp"), "cpu-test"),
        ):
            pytest.fail("The worker joined a missing head.")
        return
    if mode == "lost":
        ready = SimpleNamespace(stdout=BytesIO(f"/tmp 127.0.0.1:{port} unreachable\n".encode()))
        with (
            patch("mrl_adapter_verl.cluster._owner", return_value=nullcontext(ready)),
            pytest.raises(RayConnectionError, match=rf"Ray GCS at 127.0.0.1:{port}.*Link Doctor"),
            cluster(allocation, Path("/tmp"), "cpu-test"),
        ):
            pytest.fail("The driver joined an unreachable GCS.")
        return
    # Linux may resolve the runner hostname even when only loopback is routed.
    ray._private.ray_constants.ENABLE_RAY_CLUSTER = True
    discover = ray._private.services.find_node_ids
    with (
        patch("ray._private.services.node_ip_address_from_perspective", return_value="10.1.0.199"),
        patch(
            "ray._private.services._find_address_from_flag", side_effect=SystemError("proc_cmdline")
        ),
    ):
        exercise_cluster(allocation, mode)
    assert ray._private.ray_constants.ENABLE_RAY_CLUSTER
    assert ray._private.services.find_node_ids is discover


def exercise_cluster(allocation, mode):
    import ray  # noqa: PLC0415

    host, assigned = "", "0"
    try:
        with cluster(allocation, Path("/tmp"), "cpu-test") as ray:
            assert ray.get_runtime_context().gcs_address.startswith("127.0.0.1:")
            assert ray.util.get_node_ip_address() == "127.0.0.1"
            if mode == "peer":
                progress = list(wait_for_head(ray, allocation, threading.Event()))
                assert progress[-1].step == 51
                assert progress[-1].total_steps == 51
                return
            host, assigned = ray.get_runtime_context().gcs_address.rsplit(":", 1)
            assert ray.get(ray.remote(lambda: 42).remote(), timeout=30) == 42
            if mode == "failure":
                raise ArithmeticError
            if mode == "pair":
                control = Completion.on_head(ray)
                ray.get(control.advance.remote(51, 51))
                release(ray, control, 1)
    except ArithmeticError:
        assert mode == "failure"
    assert not ray.is_initialized()
    with socket.socket() as sock:
        assert sock.connect_ex((host, int(assigned))) != 0


if __name__ == "__main__":
    driver(*sys.argv[1:])


@pytest.mark.parametrize(("mode", "timeout"), [("missing", 15), ("lost", 20)])
def test_unreachable_gcs_fails_promptly(mode, timeout):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        subprocess.run(
            [sys.executable, __file__, str(sock.getsockname()[1]), mode],
            env=dict(os.environ, MRL_RAY_TOKEN=secrets.token_hex(32)),
            check=True,
            timeout=timeout,
        )


def test_driver_never_forks_ray_services_with_live_grpc(tmp_path):
    import grpc  # noqa: PLC0415

    # The worker has a live control channel before Ray starts. Ray's service
    # launcher runs Python in preexec_fn, which is unsafe after gRPC starts.
    with (
        grpc.insecure_channel("127.0.0.1:1") as channel,
        patch("ray._private.services.start_ray_process", side_effect=AssertionError("unsafe fork")),
        patch("subprocess._fork_exec", side_effect=AssertionError("fork in gRPC worker")),
        patch(
            "ray._private.runtime_env.uv_runtime_env_hook._get_uv_run_cmdline",
            side_effect=AssertionError("unrelated uv project"),
        ),
    ):
        channel.subscribe(lambda _: None, try_to_connect=True)
        with cluster(Allocation(), tmp_path, "grpc") as ray:
            assert ray.is_initialized()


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


def test_healthy_peer_crosses_watchdog_window(tmp_path):
    from mrl_adapter_verl import manifest  # noqa: PLC0415
    from mrl_adapter_verl.engine import VerlEngine  # noqa: PLC0415

    from mrl_runtime.harness.worker import Harness, HarnessOptions  # noqa: PLC0415

    # Advance the harness clock by ten minutes per training step. A stuck
    # writer must not keep its peer healthy with repeated polling alone.
    control = Completion()
    clock = 0
    harness = Harness(
        VerlEngine(),
        manifest(),
        "",
        HarnessOptions("pair", "nonce", primary=False, spool_dir=tmp_path),
    )
    ctx = Mock(spec=JobContext)
    actor = SimpleNamespace(poll=SimpleNamespace(remote=control.poll))
    ray = SimpleNamespace(
        get_actor=lambda _: actor,
        get=lambda result, timeout: result,
        nodes=lambda: [{"Alive": True}, {"Alive": True}],
    )
    cancel = SimpleNamespace(wait=lambda _: False)
    stream = wait_for_head(ray, Allocation(world_size=2, node_rank=1), cancel)
    with patch("mrl_runtime.harness.worker.time.monotonic", lambda: clock):
        for step in range(1, 6):
            clock += 600
            control.advance(step, 5)
            event = next(stream)
            harness._step(event.step)
            harness._supervise(ctx)
            assert harness._harness_failure is None
        control.finish()
        assert list(stream) == []
        clock += 1801
        harness._supervise(ctx)
        assert harness._harness_failure is not None
        assert harness._harness_failure.sub_code == "NO_PROGRESS"
