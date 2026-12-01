"""The `link_check` task (LINK_CHECK jobs): the Link Doctor's measurement between two machines.

The core starts one job per machine, pinned to it: `listen` on machine A, `connect` on machine
B. They meet on `port` (B dials A at `peer`), prove they belong to the same check with the
session token, then measure over that one TCP connection:

- latency: 20 round trips (median and lowest), and the clock offset between them (NTP style,
  from the round trip with the lowest delay);
- bandwidth: `bytes` sent each way, timed by the side that receives;
- ports: A listens on each of `ports` (the ones multi-machine jobs use), B tries each.

It also tells whether this machine reaches the other over Wi-Fi. Network trouble is a result,
not a failure: the task always writes `link.json` (format `mrl-link-check/1`) and the server
turns it into findings (firewall, slow link, Wi-Fi, clocks). On NVIDIA pairs, a separately
bounded NCCL collective can also report GPU throughput.

Inputs: {"role": "listen"|"connect", "session": <hex>, "port": int, "ports": [int],
         "peer": <host, connect only>, "seconds": int, "bytes": int}
"""

from __future__ import annotations

import contextlib
import errno
import hmac
import json
import math
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from mrl_runtime.adapter.events import Progress
from mrl_runtime.adapter.types import Issue
from mrl_runtime.builtin.tasks import BuiltinTask, TaskContext, TaskEvent, TaskOutput
from mrl_runtime.errors import TASK_INPUT_INVALID

REPORT = "link.json"
FORMAT = "mrl-link-check/1"
MAGIC = b"MRLLINK1 "
ROUNDS = 20
MAX_PORTS = 16
MAX_BAD_PEERS = 20
CHUNK = 1 << 20
MIN_BYTES, MAX_BYTES = 1 << 20, 1 << 30
MIN_SECONDS, MAX_SECONDS = 5, 600
PORT_TIMEOUT_S = 3.0
_HOST = re.compile(r"^[A-Za-z0-9._:\-\[\]%]{1,253}$")
_SESSION = re.compile(r"^[0-9a-f]{32,128}$")


def _bad(message: str, path: str, hint: str = "") -> Issue:
    return Issue(TASK_INPUT_INVALID, message, path=path, hint=hint)


def _port_ok(p: object) -> bool:
    return isinstance(p, int) and not isinstance(p, bool) and 1024 <= p <= 65535


def _validate(inputs: Mapping[str, Any], staged: Mapping[str, Path]) -> list[Issue]:
    del staged
    issues: list[Issue] = []
    role = inputs.get("role")
    if role not in ("listen", "connect"):
        issues.append(_bad("role must be listen or connect.", "/inputs/role"))
    if not _SESSION.match(str(inputs.get("session", ""))):
        issues.append(_bad("session must be 32 to 128 lowercase hex digits.", "/inputs/session"))
    if not _port_ok(inputs.get("port")):
        issues.append(_bad("port must be a number from 1024 to 65535.", "/inputs/port"))
    ports = inputs.get("ports", [])
    if (
        not isinstance(ports, list)
        or len(cast(list[object], ports)) > MAX_PORTS
        or not all(_port_ok(p) for p in cast(list[object], ports))
    ):
        issues.append(
            _bad(f"ports must be up to {MAX_PORTS} numbers from 1024 to 65535.", "/inputs/ports")
        )
    if role == "connect" and not _HOST.match(str(inputs.get("peer", ""))):
        issues.append(
            _bad(
                "peer must be the other machine's name or address.",
                "/inputs/peer",
                hint="For example 192.168.1.20 or laptop-a.local.",
            )
        )
    seconds = inputs.get("seconds", 60)
    if not isinstance(seconds, int) or not MIN_SECONDS <= seconds <= MAX_SECONDS:
        issues.append(_bad(f"seconds must be {MIN_SECONDS} to {MAX_SECONDS}.", "/inputs/seconds"))
    size = inputs.get("bytes", 64 << 20)
    if not isinstance(size, int) or not MIN_BYTES <= size <= MAX_BYTES:
        issues.append(_bad("bytes must be 1 MiB to 1 GiB.", "/inputs/bytes"))
    if not isinstance(inputs.get("nccl", False), bool):
        issues.append(_bad("nccl must be true or false.", "/inputs/nccl"))
    return issues


# ---- the network the peer is reached over ----


def _linux_addresses() -> dict[str, str]:
    """IPv4 address -> interface, from the kernel (Linux)."""
    import fcntl  # noqa: PLC0415  (POSIX only)

    found: dict[str, str] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for _, name in socket.if_nameindex():
            req = struct.pack("256s", name.encode()[:15])
            with contextlib.suppress(OSError):
                got = fcntl.ioctl(s.fileno(), 0x8915, req)  # SIOCGIFADDR
                found[socket.inet_ntoa(got[20:24])] = name
    return found


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _mac_addresses() -> dict[str, str]:
    found: dict[str, str] = {}
    current = ""
    for line in _run(["ifconfig"]).splitlines():
        if line and not line[0].isspace():
            current = line.split(":", 1)[0]
        elif (m := re.match(r"\s+inet (\d+\.\d+\.\d+\.\d+)", line)) and current:
            found[m.group(1)] = current
    return found


def _mac_wifi_devices() -> set[str]:
    devices: set[str] = set()
    port = ""
    for line in _run(["networksetup", "-listallhardwareports"]).splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and port in ("Wi-Fi", "AirPort"):
            devices.add(line.split(":", 1)[1].strip())
    return devices


@dataclass(frozen=True)
class Network:
    """How this machine reaches the other: the interface and whether it is Wi-Fi."""

    interface: str | None
    wifi: bool | None  # None: can't tell (Windows/WSL2, unknown systems)


def network_for(  # noqa: PLR0913 (keyword-only test seams)
    local_ip: str,
    *,
    platform: str = sys.platform,
    sys_net: Path = Path("/sys/class/net"),
    addresses: Callable[[], dict[str, str]] | None = None,
    mac_wifi: Callable[[], set[str]] = _mac_wifi_devices,
    kernel: Callable[[], str] | None = None,
) -> Network:
    """The interface that holds `local_ip` and whether it is wireless."""
    if platform.startswith("linux"):
        name = (addresses or _linux_addresses)().get(local_ip)
        if name is None:
            return Network(None, None)
        if "microsoft" in (kernel or _kernel_release)().lower():
            return Network(name, None)  # WSL2 mirrors Windows' adapters: sysfs can't tell
        dev = sys_net / name
        return Network(name, (dev / "wireless").exists() or (dev / "phy80211").exists())
    if platform == "darwin":
        name = (addresses or _mac_addresses)().get(local_ip)
        return Network(name, None if name is None else name in mac_wifi())
    return Network(None, None)


def _kernel_release() -> str:
    with contextlib.suppress(OSError):
        return Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
    return ""


# ---- the exchange ----


class _ClosedError(Exception):
    pass


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = s.recv(min(n - len(buf), CHUNK))
        if not part:
            raise _ClosedError
        buf.extend(part)
    return bytes(buf)


def _recv_line(s: socket.socket, limit: int = 64 << 10) -> bytes:
    buf = bytearray()
    while not buf.endswith(b"\n"):
        part = s.recv(1)
        if not part:
            raise _ClosedError
        buf.extend(part)
        if len(buf) > limit:
            raise _ClosedError
    return bytes(buf[:-1])


def _send_bytes(s: socket.socket, n: int) -> None:
    block = os.urandom(min(n, CHUNK))
    s.sendall(struct.pack(">Q", n))
    left = n
    while left:
        piece = block[: min(left, len(block))]
        s.sendall(piece)
        left -= len(piece)


def _receive_bytes(s: socket.socket, limit: int) -> int:
    """Receives a sized block and returns how long it took (ns, first byte to last)."""
    (n,) = struct.unpack(">Q", _recv_exact(s, 8))
    if n > limit:
        raise _ClosedError
    first = _recv_exact(s, min(n, 1)) if n else b""
    start = time.perf_counter_ns()
    left = n - len(first)
    while left:
        part = s.recv(min(left, CHUNK))
        if not part:
            raise _ClosedError
        left -= len(part)
    return max(time.perf_counter_ns() - start, 1)


def _server(port: int) -> socket.socket:
    """A listening socket on every IPv4 address. Not dual-stack: some systems let an IPv6
    socket share a port another program holds on IPv4, which would hide that the port is
    taken. Machines on a LAN or Tailscale reach each other over IPv4."""
    return socket.create_server(("", port), family=socket.AF_INET)


def _plain(address: str) -> str:
    """An IPv4 address seen through a dual-stack socket (`::ffff:a.b.c.d`) as `a.b.c.d`."""
    return address.removeprefix("::ffff:")


def _mbps(n: int, ns: int) -> float:
    return round(n * 8 / (ns / 1e9) / 1e6, 1)


@dataclass
class Result:
    """What one side found; written as `link.json`."""

    role: str
    port: int
    peer: str | None = None
    local_ip: str | None = None
    connected: bool = False
    error: str | None = None  # refused | timeout | unreachable | unknown_host | closed | no_peer
    problem: str | None = None
    rtt_ms: dict[str, float] | None = None
    clock_offset_ms: float | None = None
    send_mbps: float | None = None
    receive_mbps: float | None = None
    ports: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    interface: str | None = None
    wifi: bool | None = None
    disk_free_bytes: int | None = None
    wsl_mirrored: bool | None = None
    peer_view: dict[str, Any] | None = None
    nccl_mbps: float | None = None

    def doc(self) -> dict[str, Any]:
        out = {"format": FORMAT, "method": "nccl" if self.nccl_mbps else "tcp"}
        out.update(self.__dict__)
        return out


def _summary(r: Result) -> bytes:
    keep = ("interface", "wifi", "send_mbps", "receive_mbps", "rtt_ms", "clock_offset_ms", "ports")
    return json.dumps({k: getattr(r, k) for k in keep}).encode() + b"\n"


def _read_summary(s: socket.socket) -> dict[str, Any]:
    doc = json.loads(_recv_line(s))
    if not isinstance(doc, dict):
        raise _ClosedError
    return cast(dict[str, Any], doc)


def _measure_nccl(conn: socket.socket, r: Result, rank: int) -> None:
    if sys.platform != "linux":
        return
    try:
        # A runtime or driver fault cannot keep the TCP result or lease waiting indefinitely.
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "mrl_runtime.builtin.link_nccl",
                str(conn.fileno()),
                str(rank),
                r.interface or "",
                _plain(conn.getsockname()[0]),
            ],
            pass_fds=(conn.fileno(),),
            capture_output=True,
            timeout=25,
            check=True,
        )
        mbps = float(json.loads(result.stdout.splitlines()[-1])["mbps"])
        if math.isfinite(mbps) and mbps > 0:
            r.nccl_mbps = mbps
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError, TypeError):
        # Keep the separately measured TCP result if either side lacks a working collective.
        return


def _listen_side(  # noqa: PLR0912, PLR0915 (one exchange, step by step)
    inputs: Mapping[str, Any], cancelled: Callable[[], bool], r: Result
) -> Iterator[TaskEvent]:
    deadline = time.monotonic() + int(inputs.get("seconds", 60))
    session = str(inputs["session"]).encode()
    size = int(inputs.get("bytes", 64 << 20))
    server = _server(r.port)
    server.settimeout(0.5)
    yield Progress(step=1, total_steps=5, phase="waiting")
    conn: socket.socket | None = None
    bad = 0
    with server:
        while conn is None:
            if cancelled():
                r.error, r.problem = "cancelled", "The check was stopped."
                return
            if time.monotonic() > deadline:
                r.error = "no_peer"
                r.problem = "The other machine didn't connect in time."
                return
            try:
                c, _ = server.accept()
            except TimeoutError:
                continue
            c.settimeout(5)
            try:
                hello = _recv_line(c, 512)
            except (OSError, _ClosedError):
                hello = b""
            if hello.startswith(MAGIC) and hmac.compare_digest(hello[len(MAGIC) :], session):
                conn = c
            else:
                c.close()
                bad += 1
                if bad >= MAX_BAD_PEERS:
                    r.error = "no_peer"
                    r.problem = "Too many connections that weren't the other machine's check."
                    return
    with conn:
        conn.settimeout(max(deadline - time.monotonic(), 30))
        try:
            conn.sendall(b"OK\n")
            r.connected = True
            r.peer = _plain(conn.getpeername()[0])
            r.local_ip = _plain(conn.getsockname()[0])
            net = network_for(r.local_ip)
            r.interface, r.wifi = net.interface, net.wifi
            yield Progress(step=2, total_steps=5, phase="latency")
            for _ in range(ROUNDS):
                t1 = _recv_exact(conn, 8)
                conn.sendall(t1 + struct.pack(">Q", time.time_ns()))
            yield Progress(step=3, total_steps=5, phase="bandwidth")
            r.receive_mbps = _mbps(size, _receive_bytes(conn, size))
            _send_bytes(conn, size)
            (ns,) = struct.unpack(">Q", _recv_exact(conn, 8))
            r.send_mbps = _mbps(size, max(ns, 1))
            yield Progress(step=4, total_steps=5, phase="ports")
            opened: list[socket.socket] = []
            for p in [int(p) for p in inputs.get("ports", [])]:
                try:
                    opened.append(_server(p))
                    r.ports.append({"port": p, "listening": True})
                except OSError as e:
                    r.ports.append(
                        {"port": p, "listening": False, "in_use": e.errno == errno.EADDRINUSE}
                    )
            try:
                conn.sendall(
                    json.dumps([x["port"] for x in r.ports if x["listening"]]).encode() + b"\n"
                )
                tried = _read_summary(conn)
                for x in r.ports:
                    x["open"] = bool(x["listening"] and tried.get(str(x["port"])))
            finally:
                for o in opened:
                    o.close()
            conn.sendall(_summary(r))
            r.peer_view = _read_summary(conn)
            r.rtt_ms = r.peer_view.get("rtt_ms")
            offset = r.peer_view.get("clock_offset_ms")
            r.clock_offset_ms = None if offset is None else -float(offset)
            if inputs.get("nccl", False):
                _measure_nccl(conn, r, 0)
        except (OSError, _ClosedError, ValueError) as e:
            r.error, r.problem = (
                "closed",
                f"The connection dropped during the check: {e or 'closed'}.",
            )
    yield Progress(step=5, total_steps=5, phase="done")


def _dial(
    peer: str, port: int, deadline: float, cancelled: Callable[[], bool], r: Result
) -> socket.socket | None:
    last = "timeout"
    while time.monotonic() < deadline and not cancelled():
        try:
            return socket.create_connection((peer, port), timeout=PORT_TIMEOUT_S)
        except socket.gaierror:
            last = "unknown_host"
        except ConnectionRefusedError:
            last = "refused"
        except TimeoutError:
            last = "timeout"
        except OSError as e:
            last = (
                "unreachable" if e.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH) else "timeout"
            )
        time.sleep(1)
    r.error = "cancelled" if cancelled() else last
    r.problem = {
        "unknown_host": f"This machine can't find {peer} on the network.",
        "refused": f"{peer} turned away the connection on port {port}.",
        "timeout": f"{peer} didn't answer on port {port}.",
        "unreachable": f"This machine has no route to {peer}.",
        "cancelled": "The check was stopped.",
    }[r.error]
    return None


def _check_ports(conn: socket.socket, peer: str, allowed_ports: set[int]) -> list[dict[str, Any]]:
    listening = json.loads(_recv_line(conn))
    tried: dict[str, bool] = {}
    if not isinstance(listening, list):
        raise _ClosedError
    ports: list[int] = []
    for port in cast(list[object], listening):
        if not isinstance(port, int) or not _port_ok(port) or port not in allowed_ports:
            raise _ClosedError
        ports.append(port)
    for p in dict.fromkeys(ports):
        try:
            socket.create_connection((peer, p), timeout=PORT_TIMEOUT_S).close()
            tried[str(p)] = True
        except OSError:
            tried[str(p)] = False
    conn.sendall(json.dumps(tried).encode() + b"\n")
    return [{"port": int(p), "open": ok} for p, ok in tried.items()]


def _connect_side(
    inputs: Mapping[str, Any], cancelled: Callable[[], bool], r: Result
) -> Iterator[TaskEvent]:
    deadline = time.monotonic() + int(inputs.get("seconds", 60))
    size = int(inputs.get("bytes", 64 << 20))
    peer = str(inputs["peer"]).strip("[]")
    r.peer = peer
    yield Progress(step=1, total_steps=5, phase="connecting")
    conn = _dial(peer, r.port, deadline, cancelled, r)
    if conn is None:
        return
    with conn:
        conn.settimeout(max(deadline - time.monotonic(), 30))
        try:
            conn.sendall(MAGIC + str(inputs["session"]).encode() + b"\n")
            if _recv_line(conn, 16) != b"OK":
                raise _ClosedError
            r.connected = True
            r.local_ip = _plain(conn.getsockname()[0])
            net = network_for(r.local_ip)
            r.interface, r.wifi = net.interface, net.wifi
            yield Progress(step=2, total_steps=5, phase="latency")
            samples: list[tuple[int, float]] = []
            for _ in range(ROUNDS):
                t1, m1 = time.time_ns(), time.perf_counter_ns()
                conn.sendall(struct.pack(">Q", t1))
                echoed, t2 = struct.unpack(">QQ", _recv_exact(conn, 16))
                m3, t3 = time.perf_counter_ns(), time.time_ns()
                if echoed != t1:
                    raise _ClosedError
                samples.append((m3 - m1, t2 - (t1 + t3) / 2))
            rtts = [s[0] / 1e6 for s in samples]
            r.rtt_ms = {"median": round(statistics.median(rtts), 3), "min": round(min(rtts), 3)}
            r.clock_offset_ms = round(min(samples)[1] / 1e6, 1)
            yield Progress(step=3, total_steps=5, phase="bandwidth")
            _send_bytes(conn, size)
            ns = _receive_bytes(conn, size)  # listener's send, timed here
            conn.sendall(struct.pack(">Q", ns))
            r.receive_mbps = _mbps(size, ns)
            yield Progress(step=4, total_steps=5, phase="ports")
            r.ports = _check_ports(conn, peer, set(inputs.get("ports", [])))
            r.peer_view = _read_summary(conn)
            r.send_mbps = r.peer_view.get("receive_mbps")
            conn.sendall(_summary(r))
            if inputs.get("nccl", False):
                _measure_nccl(conn, r, 1)
        except (OSError, _ClosedError, ValueError) as e:
            r.error, r.problem = (
                "closed",
                f"The connection dropped during the check: {e or 'closed'}.",
            )
    yield Progress(step=5, total_steps=5, phase="done")


def _run_check(ctx: TaskContext) -> Iterator[TaskEvent]:
    r = Result(role=str(ctx.inputs["role"]), port=int(ctx.inputs["port"]))
    side = _listen_side if r.role == "listen" else _connect_side
    try:
        yield from side(ctx.inputs, ctx.cancelled, r)
    except OSError as e:
        r.error = "port_in_use" if e.errno == errno.EADDRINUSE else "closed"
        r.problem = (
            f"Port {r.port} is already in use on this machine."
            if r.error == "port_in_use"
            else f"The check couldn't use the network: {e}."
        )
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        r.disk_free_bytes = shutil.disk_usage(ctx.output_dir).free
    if "microsoft" in _kernel_release().lower():
        r.wsl_mirrored = _run(["wslinfo", "--networking-mode"]).strip().lower() == "mirrored"
    (ctx.output_dir / REPORT).write_text(json.dumps(r.doc(), indent=2), encoding="utf-8")
    yield TaskOutput(REPORT, role="data", format="json")


LINK_CHECK = BuiltinTask(
    name="link_check",
    job_kind="LINK_CHECK",
    artifact_kind="other",
    validate=_validate,
    run=_run_check,
)
