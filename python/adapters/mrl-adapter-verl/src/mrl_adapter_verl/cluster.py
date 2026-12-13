"""One Ray node per P44 allocation. Never discover or stop another job's cluster."""

# pyright: reportMissingImports=false
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from ipaddress import IPv4Address
from pathlib import Path

# Ray probes accelerators on import (system_profiler on macOS). Load it
# with the engine, before the harness opens its gRPC control channel.
import ray
from ray._private import ray_constants, services
from ray._raylet import AuthenticationTokenLoader, Config

from mrl_runtime.adapter import Allocation, Progress

NODE_START_SECONDS = 60


class RayConnectionError(ConnectionError):
    """The driver could not attach to its reserved Ray group."""


def addresses(a: Allocation) -> tuple[str, str, int]:
    """Only the measured P44 addresses may participate in a multi-node attempt."""
    if a.world_size == 1 and a.node_rank == 0:
        return "127.0.0.1", "127.0.0.1", 0
    fields = a.role_endpoints
    head = IPv4Address(fields.get("master_addr", ""))
    local = IPv4Address(fields.get("local_addr", ""))
    port = int(fields.get("master_port", "0"))
    peers = {IPv4Address(p) for p in fields.get("peers", "").split(",")}
    if not (
        a.world_size == 2
        and 0 <= a.node_rank < a.world_size
        and 1024 <= port <= 65535
        and len(peers) == a.world_size - 1
        and (head == local if a.node_rank == 0 else head in peers)
        and all(
            ip.is_private and not ip.is_unspecified and not ip.is_multicast
            for ip in peers | {local}
        )
        and int(fields.get("fencing_epoch", "0")) > 0
    ):
        raise ValueError("Use a fenced group of machines checked by Link Doctor.")
    return str(head), str(local), port


def _owner(args, env=None):
    # On supported CPython 3.12 hosts these options select posix_spawn.
    # Even a plain fork can deadlock in gRPC's atfork hooks. Python pipes
    # are non-inheritable and each helper calls setsid after exec.
    return subprocess.Popen(
        [sys.executable, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        close_fds=False,
        env=env,
    )


@contextmanager
def session_dir(scratch: Path):
    # Keep the session in attempt scratch. Ray appends a long Unix socket name,
    # so give it a short alias. EOF also reaches this owner after driver SIGKILL.
    owner = """
import os, pathlib, sys, tempfile
os.setsid()
with (
    tempfile.TemporaryDirectory(dir=sys.argv[1]) as real,
    tempfile.TemporaryDirectory(dir="/tmp", prefix="") as short,
):
    alias = pathlib.Path(short) / "r"
    alias.symlink_to(real, target_is_directory=True)
    print(alias, flush=True)
    sys.stdin.buffer.read()
"""
    scratch.mkdir(parents=True, exist_ok=True)
    with _owner(["-I", "-S", "-c", owner, str(scratch.resolve())], env={}) as process:
        if process.stdout is None or not (name := process.stdout.readline().strip()):
            raise RuntimeError("Could not prepare the Ray session folder.")
        yield os.fsdecode(name)


def _connect(address, local, tmp, attempt, node_id):
    # ray.init otherwise replaces loopback with the runner IP, unreachable
    # from the private trainer network. Keep the addresses Link Doctor tested.
    # Ray 2.61 scans every process for local raylets. The owner already knows
    # its node ID, even where the OS denies access to other command lines.
    discover = services.find_node_ids
    previous = ray_constants.ENABLE_RAY_CLUSTER
    if IPv4Address(address.split(":")[0]).is_loopback or IPv4Address(local).is_loopback:
        ray_constants.ENABLE_RAY_CLUSTER = False
    try:
        services.find_node_ids = lambda: {node_id}
        ray.init(
            address=address,
            namespace=attempt,
            _temp_dir=tmp,
            _node_ip_address=local,
            log_to_driver=False,
        )
    except ConnectionError as exc:
        raise RayConnectionError(
            f"The trainer could not reach Ray GCS at {address}. "
            "Run Link Doctor again and check the private trainer network."
        ) from exc
    finally:
        services.find_node_ids = discover
        ray_constants.ENABLE_RAY_CLUSTER = previous


@contextmanager
def cluster(allocation: Allocation, scratch: Path, attempt: str):
    """Use the pinned Ray node API so the head can bind the reserved GCS port."""
    head, local, port = addresses(allocation)
    token = secrets.token_hex(32) if not port else os.environ.get("MRL_RAY_TOKEN", "")
    if len(token) < 32:
        raise ValueError("The group has no private Ray credential for this attempt.")
    flags = {
        # Agents already stage the pinned project. An ancestor's uv project is unrelated.
        "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
        "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_AUTH_MODE": "token",
        "RAY_AUTH_TOKEN": token,
    }
    # The owner has already joined GCS when it signals ready. Give the driver
    # one connection attempt, with bounded RPC, pubsub and cluster ID waits.
    driver_flags = {
        "RAY_gcs_server_port_wait_time_s": "1",
        "RAY_gcs_rpc_server_connect_timeout_s": "2",
        "RAY_py_gcs_connect_timeout_s": "5",
    }
    previous = {k: os.environ.get(k) for k in flags | driver_flags}
    os.environ.update(flags)
    # The driver caches this flag at import, before these per-job settings.
    previous_uv = ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV
    ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = False
    try:
        if ray.is_initialized():
            raise RuntimeError("A Ray driver is already active in this worker.")
        # Ray forks with preexec_fn. Only the clean node owner can safely
        # do that while the driver has live control and reward channels.
        command = [
            "-m",
            "mrl_adapter_verl._node",
            str(scratch.resolve()),
            local,
            head,
            str(port),
            str(allocation.node_rank),
            str(NODE_START_SECONDS),
        ]
        with _owner(command) as owner:
            if owner.stdout is None or not (ready := owner.stdout.readline()):
                raise RuntimeError("Ray could not start. Check the group address and peer logs.")
            tmp, address, node_id = ready.decode().split()
            os.environ.update(driver_flags)
            Config.initialize("")
            AuthenticationTokenLoader.instance().reset_cache()
            try:
                _connect(address, local, tmp, attempt, node_id)
                deadline = time.monotonic() + 60
                while True:
                    alive = [n for n in ray.nodes() if n["Alive"]]
                    if len(alive) == allocation.world_size:
                        break
                    if len(alive) > allocation.world_size or time.monotonic() > deadline:
                        raise TimeoutError("The reserved Ray group did not form.")
                    time.sleep(0.1)
                yield ray
            finally:
                ray.shutdown()
    finally:
        ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = previous_uv
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class Completion:
    """Peer drivers acknowledge a clean stop before the head shuts down."""

    @classmethod
    def on_head(cls, ray):
        # The peer may exit as soon as it acknowledges. Keep the last read
        # available to the primary even after Ray removes that peer.
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy  # noqa: PLC0415

        head = ray.get_runtime_context().get_node_id()
        return (
            ray.remote(num_cpus=0)(cls)
            .options(
                name="completion", scheduling_strategy=NodeAffinitySchedulingStrategy(head, False)
            )
            .remote()
        )

    def __init__(self):
        self.progress = (0, None)
        self.done = False
        self.stopped = set()

    def advance(self, step, total):
        self.progress = (step, total)

    def finish(self):
        self.done = True
        return len(self.stopped)

    def poll(self, rank):
        if self.done:
            self.stopped.add(rank)
        return self.done, self.progress


def wait_for_head(ray, allocation, cancel):
    until = time.monotonic() + 60
    while True:
        try:
            control = ray.get_actor("completion")
            break
        except ValueError:
            if time.monotonic() >= until:
                raise
            time.sleep(0.1)
    last = 0
    while not cancel.wait(0.2):
        done, (step, total) = ray.get(control.poll.remote(allocation.node_rank), timeout=10)
        if step > last:
            last = step
            yield Progress(step, total)
        if done:
            return
        if sum(n["Alive"] for n in ray.nodes()) != allocation.world_size:
            raise RuntimeError("A training machine left the Ray group.")


def release(ray, control, count):
    until = time.monotonic() + 30
    while ray.get(control.finish.remote(), timeout=10) != count:
        if time.monotonic() >= until:
            raise TimeoutError("A Ray worker did not confirm shutdown.")
        time.sleep(0.1)
