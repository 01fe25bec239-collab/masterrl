"""The provider client against a local mock server: each kind's request and answer, keys only
in headers, limits under concurrency, caching, spending caps, retries and plain errors."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest

from mrl_runtime.providers import (
    LIMIT,
    UNREACHABLE,
    Answer,
    Limits,
    ProviderClient,
    ProviderError,
    ProviderSpec,
    admission,
    parse_answer,
    post_json,
)

KEY = "sk-canary-0f3c"


class _Mock(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []
    lock = threading.Lock()
    fail_next: ClassVar[list[int]] = []
    delay = 0.0
    chunk_delay = 0.0

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _send(self, status: int, body: object) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        if self.chunk_delay:
            with suppress(OSError):
                for byte in raw:
                    self.wfile.write(bytes([byte]))
                    time.sleep(self.chunk_delay)
        else:
            self.wfile.write(raw)

    def do_POST(self) -> None:
        n = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(n))
        with self.lock:
            self.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
            fail = self.fail_next.pop(0) if self.fail_next else 0
        if self.delay:
            time.sleep(self.delay)
        if fail:
            # Some servers repeat the key in their errors; the client never shows this body.
            self._send(fail, {"error": f"bad key {self.headers.get('authorization')}"})
            return
        if self.path.endswith("/v1/messages"):
            self._send(
                200,
                {
                    "content": [{"type": "text", "text": "A"}],
                    "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
                },
            )
        elif ":generateContent" in self.path:
            self._send(200, {"candidates": [{"content": {"parts": [{"text": "B"}]}}]})
        elif self.path.endswith("/chat/completions"):
            self._send(
                200,
                {
                    "choices": [
                        {"message": {"content": f"echo {body['messages'][-1]['content']}"}}
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                },
            )
        else:
            self._send(404, {})

    def do_GET(self) -> None:
        self.send_response(302)
        self.send_header("location", "http://169.254.169.254/latest")
        self.end_headers()


@pytest.fixture
def server() -> Iterator[str]:
    _Mock.seen.clear()
    _Mock.fail_next.clear()
    _Mock.delay = 0.0
    _Mock.chunk_delay = 0.0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def spec(base: str, kind: str = "openai_compatible", **limits: Any) -> ProviderSpec:
    return ProviderSpec.from_input(
        {
            "id": "prv_test",
            "kind": kind,
            "base_url": base,
            "model": "tiny",
            "limits": limits,
            "allow_private": True,
        }
    )


def test_each_kind_sends_its_shape_with_the_key_in_a_header_only(server: str) -> None:
    for kind, header, want in [
        ("openai_compatible", "authorization", "echo hi"),
        ("local", "authorization", "echo hi"),
        ("anthropic", "x-api-key", "A"),
        ("gemini", "x-goog-api-key", "B"),
    ]:
        base = f"{server}/v1" if kind in ("openai_compatible", "local") else server
        c = ProviderClient(spec(base, kind), key=KEY)
        assert c.complete("hi", system="be brief", max_tokens=4).text == want
        sent = _Mock.seen[-1]
        assert KEY in sent["headers"][header]
        assert KEY not in sent["path"]
        assert KEY not in json.dumps(sent["body"])
        assert KEY not in repr(c)
        assert KEY not in repr(c.spec)


def test_answers_are_read_from_each_shape_and_junk_is_none() -> None:
    assert parse_answer("gemini", {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}) == (
        Answer("x")
    )
    junks: list[object] = [None, [], {"choices": []}, {"choices": [{"message": {"content": 5}}]}]
    for junk in junks:
        assert parse_answer("openai_compatible", junk) is None


def test_errors_are_plain_and_never_repeat_the_key_or_the_body(
    server: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    _Mock.fail_next.extend([401])
    c = ProviderClient(spec(f"{server}/v1"), key=KEY)
    with pytest.raises(ProviderError) as e:
        c.complete("hi")
    assert e.value.code == UNREACHABLE
    assert "refused the key" in e.value.message
    assert KEY not in str(e.value)
    assert "bad key" not in str(e.value)
    assert KEY not in caplog.text


def test_busy_answers_are_retried_then_reported_as_limits(server: str) -> None:
    naps: list[float] = []
    _Mock.fail_next.extend([429, 503])
    c = ProviderClient(spec(f"{server}/v1"), key=KEY, sleep=naps.append)
    assert c.complete("again").text == "echo again"
    assert c.calls == 3
    assert naps == [1.0, 2.0]
    _Mock.fail_next.extend([429, 429, 429])
    with pytest.raises(ProviderError) as e:
        c.complete("refused")
    assert e.value.code == LIMIT


def test_private_addresses_need_permission_and_redirects_are_not_followed(server: str) -> None:
    closed = ProviderSpec.from_input(
        {"id": "p", "kind": "openai_compatible", "base_url": f"{server}/v1", "model": "m"}
    )
    with pytest.raises(ProviderError, match="private or local address"):
        ProviderClient(closed).complete("hi")
    for bad in ["file:///etc/passwd", "http://user:pw@example.com/v1", "ftp://x"]:
        with pytest.raises(ProviderError):
            ProviderSpec.from_input(
                {"id": "p", "kind": "openai_compatible", "base_url": bad, "model": "m"}
            )
    with pytest.raises(ProviderError):
        ProviderSpec.from_input(
            {"id": "p", "kind": "custom_command", "base_url": server, "model": "m"}
        )
    # A redirect is an error, never a request to the new address.
    with pytest.raises(ProviderError) as e:
        post_json(f"{server}/v1/models", {}, None, timeout=2, allow_private=True)
    assert e.value.detail == "http:302"


def test_timeouts_are_reported_plainly(server: str) -> None:
    _Mock.delay = 1.5
    c = ProviderClient(spec(f"{server}/v1", timeout_seconds=0.3))
    with pytest.raises(ProviderError, match="didn't answer within"):
        c.complete("slow")


def test_identical_concurrent_calls_make_one_request(server: str) -> None:
    _Mock.delay = 0.2
    c = ProviderClient(spec(f"{server}/v1"))
    out: list[Answer] = []
    lock = threading.Lock()

    def go() -> None:
        a = c.complete("same")
        with lock:
            out.append(a)

    threads = [threading.Thread(target=go) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(_Mock.seen) == 1
    assert c.calls == 1
    assert sum(a.cached for a in out) == 15
    assert {a.text for a in out} == {"echo same"}
    # Without the cache every call is sent.
    nocache = ProviderClient(spec(f"{server}/v1", cache=False))
    nocache.complete("same")
    nocache.complete("same")
    assert nocache.calls == 2


def test_failures_are_not_cached(server: str) -> None:
    _Mock.fail_next.extend([400])
    c = ProviderClient(spec(f"{server}/v1"))
    with pytest.raises(ProviderError):
        c.complete("x")
    assert c.complete("x").cached is False


def test_requests_at_once_and_per_minute_hold_under_concurrency(server: str) -> None:
    _Mock.delay = 0.05
    live = 0
    peak = 0
    lock = threading.Lock()

    def counting(*args: Any, **kw: Any) -> object:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        try:
            return post_json(*args, **kw)
        finally:
            with lock:
                live -= 1

    c = ProviderClient(spec(f"{server}/v1", max_concurrency=2, cache=False), transport=counting)
    threads = [threading.Thread(target=c.complete, args=(f"p{i}",)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak <= 2
    assert c.calls == 10

    # A fake clock: 3 a minute, the 4th waits for the first to leave the window.
    now = [0.0]
    naps: list[float] = []

    def nap(s: float) -> None:
        naps.append(s)
        now[0] += s

    slow = ProviderClient(
        spec(f"{server}/v1", requests_per_minute=3, cache=False),
        clock=lambda: now[0],
        sleep=nap,
    )
    for i in range(4):
        slow.complete(f"q{i}")
    assert naps == [60.0]
    hurried = ProviderClient(
        spec(f"{server}/v1", requests_per_minute=1, cache=False),
        clock=lambda: now[0],
        sleep=nap,
        wait_seconds=5,
    )
    hurried.complete("one")
    with pytest.raises(ProviderError) as e:
        hurried.complete("two")
    assert e.value.code == LIMIT


def test_spending_stops_at_the_cap(server: str) -> None:
    # The mock reports a million input tokens per Anthropic answer.
    c = ProviderClient(
        spec(server, "anthropic", max_spend_usd_per_job=2.0, price_in_per_mtok=1.0, cache=False),
        key=KEY,
    )
    c.complete("a")
    c.complete("b")
    assert c.spent_usd == pytest.approx(2.0)
    with pytest.raises(ProviderError, match="spending cap") as e:
        c.complete("c")
    assert e.value.code == LIMIT
    assert len(_Mock.seen) == 2


def test_limits_are_checked() -> None:
    assert Limits.from_input(None) == Limits()
    for bad in [{"requests_per_minute": 0}, {"max_concurrency": 65}, {"timeout_seconds": 0}]:
        with pytest.raises(ProviderError):
            Limits.from_input(bad)


def test_timeout_counts_elapsed_time_while_reply_is_arriving(server: str) -> None:
    _Mock.chunk_delay = 0.03
    with pytest.raises(ProviderError, match="didn't answer within"):
        post_json(
            f"{server}/no-such-model/chat/completions",
            {},
            {"messages": [{"content": "hi"}]},
            timeout=0.3,
            allow_private=True,
        )


def test_priced_calls_wait_for_the_previous_usage(server: str) -> None:
    _Mock.delay = 0.15
    c = ProviderClient(
        spec(server, "anthropic", max_spend_usd_per_job=1.0, price_in_per_mtok=1.0),
        key=KEY,
    )
    start = threading.Barrier(2)

    def complete(word: str) -> str:
        start.wait(timeout=2)
        try:
            c.complete(word)
        except ProviderError as exc:
            return exc.code
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as jobs:
        assert sorted(jobs.map(complete, ["first", "second"])) == [LIMIT, "ok"]
    assert c.spent_usd == pytest.approx(1.0)
    assert len(_Mock.seen) == 1


def test_non_object_usage_is_a_provider_error(server: str) -> None:
    c = ProviderClient(
        spec(server),
        transport=lambda *args, **kwargs: {
            "choices": [{"message": {"content": "answer"}}],
            "usage": [1],
        },
    )
    with pytest.raises(ProviderError):
        c.complete("hi")
    with pytest.raises(ProviderError, match="must be an object"):
        ProviderSpec.from_input(
            {"id": "p", "model": "m", "kind": "local", "base_url": server, "limits": [1]}
        )


def test_answer_repeating_the_credential_is_refused(server: str) -> None:
    client = ProviderClient(spec(f"{server}/v1"), key=KEY)
    with pytest.raises(ProviderError, match="repeated its credential") as error:
        client.complete(KEY)
    assert KEY not in str(error.value)


def test_invalid_credential_has_no_raw_exception_text(server: str) -> None:
    client = ProviderClient(spec(f"{server}/v1"), key=f"{KEY}\ninvalid")
    with pytest.raises(ProviderError, match="request header or URL is invalid") as error:
        client.complete("hi")
    assert KEY not in str(error.value)
    assert error.value.__suppress_context__
    assert not _Mock.seen


def test_deadline_includes_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    entered, finish = threading.Event(), threading.Event()

    def resolve(*_args: Any, **_kwargs: Any) -> Any:
        entered.set()
        finish.wait(timeout=2)
        raise socket.gaierror("test resolver")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    try:
        with pytest.raises(ProviderError, match="didn't answer within"):
            post_json("https://provider.test/v1", {}, {}, timeout=0.2, allow_private=False)
        assert entered.is_set()
    finally:
        finish.set()


def test_private_network_setting_must_be_boolean(server: str) -> None:
    raw = {"id": "p", "kind": "local", "model": "m", "base_url": server, "allow_private": "false"}
    with pytest.raises(ProviderError, match="must be true or false"):
        ProviderSpec.from_input(raw)


@pytest.mark.parametrize(
    ("kind", "reply"),
    [
        (
            "openai_compatible",
            {"choices": [{"message": {"content": ""}}], "usage": {"prompt_tokens": 1000000}},
        ),
        (
            "local",
            {"choices": [{"message": {"content": "\ud800"}}], "usage": {"prompt_tokens": 1000000}},
        ),
        ("anthropic", {"content": [None], "usage": {"input_tokens": 1000000}}),
        ("gemini", {"candidates": [], "usageMetadata": {"candidatesTokenCount": 1000000}}),
    ],
)
def test_unusable_answer_still_counts_toward_cap(kind: str, reply: dict[str, Any]) -> None:
    client = ProviderClient(
        spec(
            "https://example.test",
            kind,
            max_spend_usd_per_job=1.0,
            price_in_per_mtok=1.0,
            price_out_per_mtok=1.0,
        ),
        transport=lambda *args, **kwargs: reply,
    )
    with pytest.raises(ProviderError) as first:
        client.complete("one")
    assert first.value.code == UNREACHABLE
    assert client.spent_usd == 1.0
    with pytest.raises(ProviderError) as second:
        client.complete("two")
    assert second.value.code == LIMIT
    assert client.calls == 1


def test_shared_admission_covers_retries_but_not_cache_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issued: list[tuple[bytes, bool]] = []

    def exchange(
        port: int, call: bytes, *, release: bool, usage: tuple[int, int] | None = None
    ) -> int:
        assert usage is None
        assert port == 4321
        issued.append((call, release))
        return 204

    def send(*args: object, **kwargs: object) -> object:
        if len(issued) == 1:
            raise ProviderError(UNREACHABLE, "failed", detail="http:503")
        return {"choices": [{"message": {"content": "OK"}}]}

    monkeypatch.setattr(admission, "_exchange", exchange)
    raw = {
        "id": "p",
        "kind": "local",
        "base_url": "https://example.test",
        "model": "m",
        "shared_admission": True,
    }
    with pytest.raises(ProviderError):
        ProviderSpec.from_input(raw)
    client = ProviderClient(
        ProviderSpec.from_input({**raw, "relay_port": 4321}), transport=send, sleep=lambda _: None
    )
    assert client.complete("one").text == "OK"
    assert client.complete("one").cached
    assert [released for _, released in issued] == [False, True, False, True]
    assert issued[0][0] == issued[1][0] != issued[2][0] == issued[3][0]

    def deny(*args: object, **kwargs: object) -> int:
        return 403

    monkeypatch.setattr(admission, "_exchange", deny)
    with pytest.raises(ProviderError):
        client.complete("two")
    assert client.calls == 2


@pytest.mark.parametrize("capped", [False, True])
def test_agent_channel_uses_only_attempt_scoped_admission(
    monkeypatch: pytest.MonkeyPatch, *, capped: bool
) -> None:
    local = secrets.token_hex(16)
    grant = secrets.token_hex(32)
    monkeypatch.setenv("MRL_ATTEMPT_TOKEN", local)
    monkeypatch.setenv("MRL_CREDENTIAL_PROVIDER_ADMISSION", grant)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        port = listener.getsockname()[1]
        limits = Limits(
            max_spend_usd_per_job=1.0 if capped else None,
            price_in_per_mtok=1.0,
            price_out_per_mtok=2.0,
        )
        client = ProviderClient(
            ProviderSpec("p", "local", "https://example.test", "m", limits, relay_port=port),
            key=KEY,
            transport=lambda *args, **kwargs: {
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 1234, "completion_tokens": 17},
            },
            wait_seconds=0,
        )
        with ThreadPoolExecutor(max_workers=1) as jobs:
            result = jobs.submit(client.complete, "hello")
            calls: list[bytes] = []
            for op in [0, 2 if capped else 1]:
                with listener.accept()[0] as conn, conn.makefile("rb") as data:
                    conn.settimeout(5)
                    challenge = data.read(32)
                    expected = hashlib.sha256(b"worker" + challenge + local.encode()).digest()
                    assert hmac.compare_digest(data.read(32), expected)
                    conn.sendall(hashlib.sha256(b"agent" + challenge + local.encode()).digest())
                    assert data.read(1) == bytes([op])
                    calls.append(data.read(32))
                    assert hmac.compare_digest(data.read(64), grant.encode())
                    if op == 2:
                        assert int.from_bytes(data.read(8), "big") == 1234
                        assert int.from_bytes(data.read(8), "big") == 17
                    conn.sendall((204).to_bytes(2, "big"))
            assert calls[0] == calls[1]
            assert result.result().text == "OK"


@pytest.mark.parametrize("lost", [False, True])
def test_capped_restart_cannot_repeat_a_paid_or_uncertain_request(
    monkeypatch: pytest.MonkeyPatch, *, lost: bool
) -> None:
    permits: list[tuple[int, int] | None] = []
    sent = 0

    def exchange(
        port: int, call: bytes, *, release: bool, usage: tuple[int, int] | None = None
    ) -> int:
        if release:
            permits.append(usage)
            return 204
        return 402 if permits else 204

    def send(*args: object, **kwargs: object) -> object:
        nonlocal sent
        sent += 1
        if lost:
            raise ProviderError(UNREACHABLE, "The provider could not be reached.")
        # A billed but malformed response must settle before parsing fails.
        return {"usage": {"prompt_tokens": 500_000, "completion_tokens": 250_000}}

    monkeypatch.setattr(admission, "_exchange", exchange)
    limits = Limits(max_spend_usd_per_job=1, price_in_per_mtok=1, price_out_per_mtok=2)
    settings = ProviderSpec("p", "local", "https://example.test", "m", limits, relay_port=1234)
    for retry in [False, True]:
        client = ProviderClient(settings, transport=send, sleep=lambda _: None)
        with pytest.raises(ProviderError) as err:
            client.complete("one")
        assert err.value.code == (LIMIT if lost or retry else UNREACHABLE)
    assert sent == 1
    assert permits == [None if lost else (500_000, 250_000)]
