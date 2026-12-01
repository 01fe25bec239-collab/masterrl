"""Bounded two-rank NVIDIA collective using host CUDA and NCCL libraries."""

from __future__ import annotations

import ctypes as c
import json
import os
import socket
import sys
import time
from typing import Any

BYTES = 16 << 20
ROUNDS = 8


class UniqueId(c.Structure):
    """ncclUniqueId passed by value to ncclCommInitRank."""

    _fields_ = [("data", c.c_ubyte * 128)]


def _fn(lib: c.CDLL, name: str, *args: Any) -> Any:
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = c.c_int
    return f


def _check(code: int) -> None:
    if code != 0:
        raise RuntimeError(f"GPU collective returned status {code}")


def _exact(conn: socket.socket, size: int) -> bytes:
    result = bytearray()
    while len(result) < size:
        chunk = conn.recv(size - len(result))
        if not chunk:
            raise OSError("the peer did not complete the GPU check")
        result.extend(chunk)
    return bytes(result)


def _run(conn: socket.socket, rank: int) -> float:
    try:
        cuda = c.CDLL("libcuda.so.1")
        nccl = c.CDLL("libnccl.so.2")
        _check(_fn(cuda, "cuInit", c.c_uint)(0))
        device = c.c_int()
        context = c.c_void_p()
        _check(_fn(cuda, "cuDeviceGet", c.POINTER(c.c_int), c.c_int)(c.byref(device), 0))
        _check(
            _fn(cuda, "cuDevicePrimaryCtxRetain", c.POINTER(c.c_void_p), c.c_int)(
                c.byref(context), device
            )
        )
        _check(_fn(cuda, "cuCtxSetCurrent", c.c_void_p)(context))
    except (OSError, AttributeError, RuntimeError):
        conn.sendall(b"0")
        raise
    conn.sendall(b"1")
    if _exact(conn, 1) != b"1":
        raise RuntimeError("the other machine could not start a GPU check")
    token = UniqueId()
    if rank == 0:
        _check(_fn(nccl, "ncclGetUniqueId", c.POINTER(UniqueId))(c.byref(token)))
        conn.sendall(bytes(token.data))
    else:
        token = UniqueId.from_buffer_copy(_exact(conn, c.sizeof(token)))
    comm = c.c_void_p()
    _check(
        _fn(nccl, "ncclCommInitRank", c.POINTER(c.c_void_p), c.c_int, UniqueId, c.c_int)(
            c.byref(comm), 2, token, rank
        )
    )
    buf = c.c_uint64()
    _check(_fn(cuda, "cuMemAlloc_v2", c.POINTER(c.c_uint64), c.c_size_t)(c.byref(buf), BYTES))
    _check(_fn(cuda, "cuMemsetD8_v2", c.c_uint64, c.c_ubyte, c.c_size_t)(buf, rank, BYTES))
    all_reduce = _fn(
        nccl,
        "ncclAllReduce",
        c.c_uint64,
        c.c_uint64,
        c.c_size_t,
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
    )
    sync = _fn(cuda, "cuCtxSynchronize")
    # NCCL uint8 and sum. One warm-up keeps setup time out of the measurement.
    _check(all_reduce(buf, buf, BYTES, 1, 0, comm, None))
    _check(sync())
    start = time.perf_counter()
    for _ in range(ROUNDS):
        _check(all_reduce(buf, buf, BYTES, 1, 0, comm, None))
    _check(sync())
    seconds = time.perf_counter() - start
    _check(_fn(nccl, "ncclCommDestroy", c.c_void_p)(comm))
    _check(_fn(cuda, "cuMemFree_v2", c.c_uint64)(buf))
    return float(round(8 * BYTES * ROUNDS / seconds / 1e6, 1))


def main() -> None:
    """Measure using the already-authenticated TCP connection as NCCL rendezvous."""
    fd, rank = int(sys.argv[1]), int(sys.argv[2])
    os.environ["NCCL_SOCKET_IFNAME"] = "=" + sys.argv[3]
    os.environ["NCCL_SOCKET_FAMILY"] = "AF_INET6" if ":" in sys.argv[4] else "AF_INET"
    os.environ["NCCL_IB_DISABLE"] = "1"
    with socket.socket(fileno=fd) as conn:
        conn.settimeout(10)
        throughput = _run(conn, rank)
        print(json.dumps({"mbps": throughput}))


if __name__ == "__main__":
    main()
