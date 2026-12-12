"""Per-call admission over the attempt's loopback agent channel."""

from __future__ import annotations

import hashlib
import hmac
import os
import socket
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass

from mrl_runtime import providers


def _exact(conn: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        part = conn.recv(size - len(data))
        if not part:
            raise OSError
        data.extend(part)
    return bytes(data)


@dataclass
class Receipt:
    """Only provider-reported counts leave the worker, never the request or answer."""

    usage: tuple[int, int] | None = None


def _exchange(
    port: int, call: bytes, *, release: bool, usage: tuple[int, int] | None = None
) -> int:
    local = os.environ.get("MRL_ATTEMPT_TOKEN", "")
    key = os.environ.get("MRL_CREDENTIAL_PROVIDER_ADMISSION", "")
    if not local or len(key) != 64:
        raise providers.ProviderError(
            providers.UNREACHABLE, "This job has no provider admission grant."
        )
    challenge = os.urandom(32)
    started = time.monotonic()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(
                challenge + hashlib.sha256(b"worker" + challenge + local.encode()).digest()
            )
            proof = hashlib.sha256(b"agent" + challenge + local.encode()).digest()
            if not hmac.compare_digest(proof, _exact(conn, 32)):
                raise providers.ProviderError(
                    providers.UNREACHABLE, "The provider admission channel changed."
                )
            if usage is None:
                conn.sendall(bytes([release]) + call + key.encode())
            else:
                counts = b"".join(n.to_bytes(8, "big") for n in usage)
                conn.sendall(b"\x02" + call + key.encode() + counts)
            status = int.from_bytes(_exact(conn, 2), "big")
            return status if time.monotonic() - started < 5 else 503
    except OSError:
        return 503


@contextmanager
def permit(port: int | None, wait: float) -> Generator[Receipt]:
    """Admit one transport attempt. A disconnected worker's slot expires on the core."""
    receipt = Receipt()
    if port is None:
        yield receipt
        return
    deadline = time.monotonic() + wait
    while True:
        call = os.urandom(16).hex().encode()
        status = _exchange(port, call, release=False)
        if status == 204:
            break
        if status == 402:
            raise providers.ProviderError(
                providers.LIMIT, "This job reached its spending cap or has an unconfirmed charge."
            )
        if status == 429:
            if time.monotonic() >= deadline:
                raise providers.ProviderError(
                    providers.LIMIT, "The provider's request limit was reached."
                )
        elif status != 503 or time.monotonic() >= deadline:
            raise providers.ProviderError(
                providers.UNREACHABLE, "This attempt could not get provider admission."
            )
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    try:
        yield receipt
    finally:
        with suppress(providers.ProviderError):
            _exchange(port, call, release=True, usage=receipt.usage)
