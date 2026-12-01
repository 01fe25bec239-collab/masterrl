"""The link_check task: both sides on one machine, an impostor, a blocked port, Wi-Fi."""

import json
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from mrl_runtime.builtin import link_check
from mrl_runtime.builtin.link_check import FORMAT, LINK_CHECK, MAGIC, REPORT, Network, network_for
from mrl_runtime.builtin.tasks import TaskContext, TaskOutput

SESSION = "ab" * 16


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run(inputs: dict[str, Any], out: Path) -> dict[str, Any]:
    assert LINK_CHECK.validate(inputs, {}) == []
    events = list(LINK_CHECK.run(TaskContext(inputs, {}, out, lambda: False)))
    assert [e.path for e in events if isinstance(e, TaskOutput)] == [REPORT]
    doc: dict[str, Any] = json.loads((out / REPORT).read_text())
    assert doc["format"] == FORMAT
    return doc


def both(
    tmp_path: Path, port: int, ports: list[int], before: Any = None, *, nccl: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    common = {"session": SESSION, "port": port, "ports": ports, "seconds": 20, "bytes": 2 << 20}
    common["nccl"] = nccl
    got: dict[str, dict[str, Any]] = {}
    listener = threading.Thread(
        target=lambda: got.__setitem__("a", run({**common, "role": "listen"}, tmp_path / "a"))
    )
    listener.start()
    if before is not None:
        before()
    got["b"] = run({**common, "role": "connect", "peer": "127.0.0.1"}, tmp_path / "b")
    listener.join(30)
    return got["a"], got["b"]


def test_two_sides_measure_latency_bandwidth_clocks_and_ports(tmp_path: Path) -> None:
    port, extra = free_port(), free_port()
    a, b = both(tmp_path, port, [extra])
    for side in (a, b):
        assert side["connected"] is True, side
        assert side["error"] is None
        assert side["rtt_ms"]["median"] >= side["rtt_ms"]["min"] >= 0
        assert abs(side["clock_offset_ms"]) < 1000  # one clock
        assert side["send_mbps"] > 0
        assert side["receive_mbps"] > 0
        assert side["ports"][0]["port"] == extra
        assert side["ports"][0]["open"] is True
        assert side["disk_free_bytes"] > 0
        assert side["method"] == "tcp"
    assert a["role"] == "listen"
    assert b["role"] == "connect"
    assert a["peer"] == "127.0.0.1"
    # Each side's sending speed is what the other measured on receipt.
    assert a["send_mbps"] == b["receive_mbps"]
    assert b["send_mbps"] == a["receive_mbps"]
    if sys.platform.startswith("linux"):
        assert a["wifi"] is False
        assert a["interface"] == "lo"


def test_nvidia_check_records_both_ranks_and_keeps_tcp_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        assert kwargs["timeout"] == 25
        if args[4] == "1":
            raise subprocess.TimeoutExpired(args, 25)
        return subprocess.CompletedProcess(args, 0, stdout=b'{"mbps": 530.4}\n')

    original = subprocess.run

    def run_child(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if "mrl_runtime.builtin.link_nccl" in args:
            return child(args, **kwargs)
        return original(args, **kwargs)

    monkeypatch.setattr(link_check.subprocess, "run", run_child)
    monkeypatch.setattr(link_check.sys, "platform", "linux")
    a, b = both(tmp_path, free_port(), [], nccl=True)
    assert a["nccl_mbps"] == 530.4
    assert a["method"] == "nccl"
    assert b["nccl_mbps"] is None
    assert b["method"] == "tcp"
    assert b["receive_mbps"] > 0
    assert b["error"] is None


def test_an_impostor_is_turned_away_and_the_real_peer_still_gets_in(tmp_path: Path) -> None:
    port = free_port()

    def impostor() -> None:
        for _ in range(50):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1) as s:
                    s.sendall(MAGIC + b"cd" * 16 + b"\n")
                    s.settimeout(2)
                    assert s.recv(16) == b""  # closed without an answer
                    return
            except ConnectionRefusedError:
                threading.Event().wait(0.1)
        pytest.fail("the listener never started")

    a, b = both(tmp_path, port, [], before=impostor)
    assert a["connected"]
    assert b["connected"]


def test_a_blocked_port_is_a_result_not_a_crash(tmp_path: Path) -> None:
    port = free_port()  # nobody listens: what a firewall that rejects looks like
    b = run(
        {"role": "connect", "session": SESSION, "port": port, "peer": "127.0.0.1", "seconds": 5},
        tmp_path,
    )
    assert (b["connected"], b["error"]) == (False, "refused")
    assert f"port {port}" in b["problem"]


def test_a_listener_nobody_reaches_says_so(tmp_path: Path) -> None:
    a = run({"role": "listen", "session": SESSION, "port": free_port(), "seconds": 5}, tmp_path)
    assert (a["connected"], a["error"]) == (False, "no_peer")


def test_a_port_already_in_use_is_reported(tmp_path: Path) -> None:
    with socket.create_server(("", 0)) as busy:
        port = busy.getsockname()[1]
        a = run({"role": "listen", "session": SESSION, "port": port, "seconds": 5}, tmp_path)
    assert a["error"] == "port_in_use"
    assert f"Port {port}" in a["problem"]


def test_bad_inputs_are_refused() -> None:
    issues = LINK_CHECK.validate(
        {
            "role": "shout",
            "session": "xyz",
            "port": 80,
            "ports": [1] * 17,
            "seconds": 1,
            "bytes": 1,
        },
        {},
    )
    assert {i.path for i in issues} == {
        "/inputs/role",
        "/inputs/session",
        "/inputs/port",
        "/inputs/ports",
        "/inputs/seconds",
        "/inputs/bytes",
    }
    peer = LINK_CHECK.validate(
        {"role": "connect", "session": SESSION, "port": 29500, "peer": "a b;rm"}, {}
    )
    assert [i.path for i in peer] == ["/inputs/peer"]


def test_wifi_is_read_from_the_interface(tmp_path: Path) -> None:
    (tmp_path / "wlan0" / "wireless").mkdir(parents=True)
    (tmp_path / "eth0").mkdir()
    addrs = {"10.0.0.2": "wlan0", "10.0.0.3": "eth0"}

    def linux(ip: str, kernel: str = "6.8.0-generic") -> Network:
        return network_for(
            ip, platform="linux", sys_net=tmp_path, addresses=lambda: addrs, kernel=lambda: kernel
        )

    assert linux("10.0.0.2") == Network("wlan0", True)
    assert linux("10.0.0.3") == Network("eth0", False)
    assert linux("10.9.9.9") == Network(None, None)
    # WSL2 mirrors the Windows adapters: it can't tell, so it doesn't guess.
    assert linux("10.0.0.2", "5.15.167.4-microsoft-standard-WSL2") == Network("wlan0", None)
    mac = network_for(
        "192.168.1.5",
        platform="darwin",
        addresses=lambda: {"192.168.1.5": "en0"},
        mac_wifi=lambda: {"en0"},
    )
    assert (mac.interface, mac.wifi) == ("en0", True)
    assert network_for("1.2.3.4", platform="win32").wifi is None
