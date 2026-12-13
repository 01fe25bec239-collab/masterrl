"""AI provider client for jobs and reward components (P39, Doc 26 Part A).

The worker requests a permit from its agent, then calls the provider directly.
Prompts, provider keys and answers stay on the worker's connection to the provider.

    spec = ProviderSpec.from_input(job_inputs["provider"])      # what the core put in the job
    client = ProviderClient(spec, key=os.environ.get(spec.credential_env or ""))
    answer = client.complete("Which answer is better? …", max_tokens=16)
    answer.text, answer.tokens_in, answer.tokens_out, answer.cached

- **Kinds:** ``openai_compatible``, ``local`` (Ollama, LM Studio, vLLM, llama.cpp and MLX all
  speak the OpenAI chat API) and ``masterrl_model`` use ``chat/completions``; ``anthropic`` uses
  ``v1/messages``; ``gemini`` uses ``v1beta/models/{model}:generateContent``. Custom commands
  never run here: the core runs them in its sandbox.
- **Keys** travel only in request headers. They are never in addresses, errors, ``repr`` or
  logs, and a provider's error body is never repeated (some servers echo the key).
- **Addresses:** the host is resolved once and every address checked; private and local
  addresses are refused unless ``allow_private`` (a Solo core's own jobs). The connection is
  made to the checked address (no second lookup), and redirects are never followed.
- **Limits**: managed jobs share concurrency and rolling minute budgets across nodes.
  Each client also enforces a timeout, single-flight caching of identical calls (failures
  are discarded) and a spending cap per job when the provider reports token usage.
- **Retries:** 429 and 5xx answers and dropped connections are retried twice with backoff;
  then :class:`ProviderError` with ``MRL-QUOTA-390`` (limits) or ``MRL-LINK-390``.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import socket
import ssl
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, cast, override

from mrl_runtime.errors import MrlError
from mrl_runtime.providers import admission

__all__ = [
    "LIMIT",
    "UNREACHABLE",
    "Answer",
    "Limits",
    "Prompt",
    "ProviderClient",
    "ProviderError",
    "ProviderSpec",
    "ProviderTimeoutError",
]

# Codes (guidance/fragments/errors/p39.yaml).
UNREACHABLE = "MRL-LINK-390"
LIMIT = "MRL-QUOTA-390"
INVALID = "MRL-VAL-390"

API_KINDS = ("openai_compatible", "anthropic", "gemini", "local", "masterrl_model")
MAX_BODY = 4 << 20
_DNS_SLOTS = threading.BoundedSemaphore(8)
RETRIES = 2
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class ProviderError(MrlError):
    """A provider call that failed, in plain words (never with the key or the provider's body)."""


class ProviderTimeoutError(ProviderError, TimeoutError):
    """The DNS or HTTP deadline expired."""


@dataclass(frozen=True)
class Limits:
    """Request and spending limits (the core's ``ProviderLimits``)."""

    requests_per_minute: int = 60
    max_concurrency: int = 4
    timeout_seconds: float = 60.0
    cache: bool = True
    max_spend_usd_per_job: float | None = None
    price_in_per_mtok: float | None = None
    price_out_per_mtok: float | None = None

    @classmethod
    def from_input(cls, raw: object) -> Limits:
        """Limits from the job input; missing fields keep their defaults."""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ProviderError(INVALID, "The provider's limits must be an object.")
        fields = cast("Mapping[str, Any]", raw)
        known = {f: fields[f] for f in cls.__dataclass_fields__ if fields.get(f) is not None}
        limits = cls(**known)
        for value, maximum in (
            (limits.requests_per_minute, 10_000),
            (limits.max_concurrency, 64),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ProviderError(INVALID, "The provider's limits are out of range.")
        timeout = limits.timeout_seconds
        if type(timeout) not in (int, float) or not 0 < timeout <= 600:
            raise ProviderError(INVALID, "The provider's timeout must be 1 to 600 seconds.")
        if type(limits.cache) is not bool:
            raise ProviderError(INVALID, "The provider's cache setting must be true or false.")
        for amount in (
            limits.max_spend_usd_per_job,
            limits.price_in_per_mtok,
            limits.price_out_per_mtok,
        ):
            if amount is not None and (
                type(amount) not in (int, float) or not 0 <= amount <= 1_000_000
            ):
                raise ProviderError(INVALID, "The provider's spending limit or price is invalid.")
        return limits


@dataclass(frozen=True)
class ProviderSpec:
    """One provider as the core hands it to a job. Holds no key: ``credential_env`` names the
    environment variable that does."""

    id: str
    kind: str
    base_url: str
    model: str
    limits: Limits = field(default_factory=Limits)
    credential_env: str | None = None
    allow_private: bool = False
    open_weight: bool = False
    relay_port: int | None = None

    @classmethod
    def from_input(cls, raw: Mapping[str, Any]) -> ProviderSpec:
        """Reads ``{id, kind, base_url, model, limits?, credential_env?, allow_private?,
        open_weight?}``."""
        relay_port = raw.get("relay_port")
        if raw.get("shared_admission") is True and (
            type(relay_port) is not int or not 0 < relay_port <= 65535
        ):
            raise ProviderError(
                INVALID, "This machine cannot enforce the provider's shared limits."
            )
        allow_private = raw.get("allow_private", False)
        if not isinstance(allow_private, bool):
            raise ProviderError(INVALID, "The private-network setting must be true or false.")
        try:
            spec = cls(
                id=str(raw["id"]),
                kind=str(raw["kind"]),
                base_url=str(raw["base_url"]),
                model=str(raw["model"]),
                limits=Limits.from_input(raw.get("limits")),
                credential_env=(str(raw["credential_env"]) if raw.get("credential_env") else None),
                allow_private=allow_private,
                relay_port=relay_port if raw.get("shared_admission") is True else None,
                open_weight=bool(raw.get("open_weight", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(INVALID, "The job's provider settings are incomplete.") from exc
        if spec.kind not in API_KINDS:
            raise ProviderError(INVALID, f"Provider kind {spec.kind!r} can't be called from a job.")
        parts = urllib.parse.urlsplit(spec.base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            raise ProviderError(INVALID, "The provider's address must be a plain http(s) URL.")
        return spec


@dataclass(frozen=True)
class Answer:
    """One answer."""

    text: str
    tokens_in: int | None = None
    tokens_out: int | None = None
    cached: bool = False


@dataclass(frozen=True)
class Prompt:
    """One request's words and settings."""

    text: str
    system: str | None = None
    max_tokens: int = 512
    temperature: float = 0.0


def request(
    spec: ProviderSpec, key: str | None, p: Prompt
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """The URL, headers and JSON body for one prompt."""
    prompt, system, max_tokens, temperature = p.text, p.system, p.max_tokens, p.temperature
    base = spec.base_url.rstrip("/")
    if spec.kind == "anthropic":
        headers = {"anthropic-version": "2023-06-01"}
        if key:
            headers["x-api-key"] = key
        body: dict[str, Any] = {
            "model": spec.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        return f"{base}/v1/messages", headers, body
    if spec.kind == "gemini":
        headers = {"x-goog-api-key": key} if key else {}
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        model = urllib.parse.quote(spec.model, safe="-._")
        return f"{base}/v1beta/models/{model}:generateContent", headers, body
    headers = {"authorization": f"Bearer {key}"} if key else {}
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": spec.model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    return f"{base}/chat/completions", headers, body


def _count(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _usage(kind: str, v: object) -> tuple[int | None, int | None] | None:
    if not isinstance(v, dict):
        return None
    usage: object = cast("dict[str, Any]", v).get("usageMetadata" if kind == "gemini" else "usage")
    if usage is None:
        return None, None
    if not isinstance(usage, dict):
        return None
    counts = cast("dict[str, object]", usage)
    if kind == "anthropic":
        names = ("input_tokens", "output_tokens")
    elif kind == "gemini":
        names = ("promptTokenCount", "candidatesTokenCount")
    else:
        names = ("prompt_tokens", "completion_tokens")
    return _count(counts.get(names[0])), _count(counts.get(names[1]))


def parse_answer(kind: str, v: object) -> Answer | None:
    """The answer text and token counts in a provider's JSON, or ``None`` when it has none."""
    if not isinstance(v, dict):
        return None
    d = cast("dict[str, Any]", v)
    counts = _usage(kind, d)
    if counts is None:
        return None
    try:
        if kind == "anthropic":
            parts = [part for part in d["content"] if part["type"] == "text"]
        elif kind == "gemini":
            parts = [part for part in d["candidates"][0]["content"]["parts"] if "text" in part]
        else:
            parts = [{"text": d["choices"][0]["message"]["content"]}]
        text = "".join(part["text"] for part in parts)
        text.encode("utf-8")  # JSON can decode lone surrogates that cannot be written to JSONL.
    except (KeyError, IndexError, TypeError, UnicodeError):
        return None
    if not text.strip():
        return None
    return Answer(text, *counts)


def _status_message(status: int) -> str:
    if status in (401, 403):
        return f"The provider refused the key (HTTP {status}). Check the key in the secret."
    if status == 404:
        return "The provider has no such address or model (HTTP 404). Check both."
    if status == 429:
        return "The provider's rate limit was reached (HTTP 429). Lower the requests per minute."
    if status >= 500:
        return f"The provider failed on its side (HTTP {status}). Try again later."
    return f"The provider refused the request (HTTP {status})."


def _addresses(host: str, port: int, allow_private: bool) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ProviderError(UNREACHABLE, "The provider's host name could not be found.") from exc
    out: list[str] = []
    for info in infos:
        ip = str(info[4][0])
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
        if not allow_private and not addr.is_global:
            raise ProviderError(
                UNREACHABLE,
                f"The address points to {addr}, a private or local address, "
                "which this job may not call.",
            )
        if ip not in out:
            out.append(ip)
    if not out:
        raise ProviderError(UNREACHABLE, "The provider's host name could not be found.")
    return out


def _resolve(host: str, port: int, allow_private: bool, deadline: float) -> list[str]:
    # The system resolver cannot be cancelled. Keep overdue lookups bounded and let jobs exit.
    if not _DNS_SLOTS.acquire(timeout=_remaining(deadline)):
        raise TimeoutError
    result: Future[list[str]] = Future()

    def lookup() -> None:
        try:
            result.set_result(_addresses(host, port, allow_private))
        except Exception as exc:
            result.set_exception(exc)
        finally:
            _DNS_SLOTS.release()

    try:
        threading.Thread(target=lookup, daemon=True).start()
    except RuntimeError:
        _DNS_SLOTS.release()
        raise
    return result.result(timeout=_remaining(deadline))


def _resolve_for_request(
    host: str, port: int, allow_private: bool, deadline: float, timeout: float
) -> list[str]:
    try:
        return _resolve(host, port, allow_private, deadline)
    except TimeoutError as exc:
        raise ProviderTimeoutError(
            UNREACHABLE, f"The provider didn't answer within {timeout:g} seconds."
        ) from exc


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def _connect(ips: list[str], port: int, deadline: float) -> socket.socket:
    err: OSError = OSError("no address")
    for ip in ips:
        try:
            return socket.create_connection((ip, port), _remaining(deadline))
        except OSError as exc:
            err = exc
    raise err


class _Pinned(http.client.HTTPConnection):
    """Plain HTTP to the checked addresses."""

    def __init__(self, host: str, port: int, ips: list[str], deadline: float) -> None:
        super().__init__(host, port)
        self._ips = ips
        self._deadline = deadline

    @override
    def connect(self) -> None:
        self.sock = _connect(self._ips, self.port, self._deadline)


class _PinnedTLS(http.client.HTTPSConnection):
    """TLS to the checked addresses, verified against the original host name."""

    def __init__(self, host: str, port: int, ips: list[str], deadline: float) -> None:
        self._ctx = ssl.create_default_context()
        super().__init__(host, port, context=self._ctx)
        self._ips = ips
        self._deadline = deadline

    @override
    def connect(self) -> None:
        raw = _connect(self._ips, self.port, self._deadline)
        try:
            raw.settimeout(_remaining(self._deadline))
            self.sock = self._ctx.wrap_socket(raw, server_hostname=self.host)
        except OSError:
            raw.close()
            raise


def post_json(
    url: str,
    headers: Mapping[str, str],
    body: object,
    *,
    timeout: float,
    allow_private: bool,
) -> object:
    """POSTs ``body`` (or GETs when it is ``None``) and returns the JSON answer.

    Raises :class:`ProviderError` with a plain message; ``.detail`` holds ``http:<status>``
    for refused requests so callers can decide on retries.
    """
    deadline = time.monotonic() + timeout
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    tls = parts.scheme == "https"
    port = parts.port or (443 if tls else 80)
    ips = _resolve_for_request(host, port, allow_private, deadline, timeout)
    conn_type = _PinnedTLS if tls else _Pinned
    conn = conn_type(host, port, ips, deadline)
    path = parts.path or "/"
    data = None if body is None else json.dumps(body).encode()
    all_headers = {"accept": "application/json", "user-agent": "masterrl-provider/1", **headers}
    if data is not None:
        all_headers.setdefault("content-type", "application/json")

    def expire(sock: socket.socket) -> None:
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)

    timer = None
    try:
        conn.connect()
        sock = conn.sock
        if sock is None:
            raise OSError("No connection")
        timer = threading.Timer(_remaining(deadline), expire, args=(sock,))
        timer.daemon = True
        timer.start()
        conn.request("GET" if data is None else "POST", path, body=data, headers=all_headers)
        with conn.getresponse() as res:
            raw = res.read(MAX_BODY + 1) if 200 <= res.status < 300 else b""
        _remaining(deadline)
    except ValueError:
        # http.client can include a rejected header's value in its exception text.
        raise ProviderError(INVALID, "A provider request header or URL is invalid.") from None
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
            raise ProviderTimeoutError(
                UNREACHABLE, f"The provider didn't answer within {timeout:g} seconds."
            ) from exc
        raise ProviderError(
            UNREACHABLE, "The provider could not be reached. Check the address and the network."
        ) from exc
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()
    if not 200 <= res.status < 300:
        code = LIMIT if res.status == 429 else UNREACHABLE
        raise ProviderError(code, _status_message(res.status), detail=f"http:{res.status}")
    if len(raw) > MAX_BODY:
        raise ProviderError(UNREACHABLE, "The provider's answer was larger than 4 MiB.")
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ProviderError(
            UNREACHABLE,
            "The provider's answer isn't JSON. Check that the address is the API address.",
        ) from exc


class _Gate:
    """Requests per minute and at once, shared by every thread of the client."""

    def __init__(
        self,
        limits: Limits,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        self._per_minute = limits.requests_per_minute
        self._at_once = threading.BoundedSemaphore(limits.max_concurrency)
        self._sent: deque[float] = deque()
        self._lock = threading.Lock()
        self._clock = clock
        self._sleep = sleep

    def enter(self, wait: float, *, shared: bool = False) -> None:
        deadline = self._clock() + wait
        if not self._at_once.acquire(timeout=max(wait, 0.0)):
            raise ProviderError(LIMIT, "Too many requests are waiting for this provider.")
        if shared:
            # The core debits the minute budget at actual admission. The local semaphore
            # still protects the job's spending check and bounds the number of waiters.
            return
        try:
            while True:
                with self._lock:
                    now = self._clock()
                    while self._sent and now - self._sent[0] >= 60.0:
                        self._sent.popleft()
                    if len(self._sent) < self._per_minute:
                        self._sent.append(now)
                        return
                    pause = 60.0 - (now - self._sent[0])
                if now + pause > deadline:
                    raise ProviderError(
                        LIMIT,
                        f"The provider's limit of {self._per_minute} requests per minute "
                        "was reached.",
                    )
                self._sleep(pause)
        except BaseException:
            self._at_once.release()
            raise

    def leave(self) -> None:
        self._at_once.release()


class _Flight:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.answer: Answer | None = None


class ProviderClient:
    """Calls one provider within its limits. Safe to share between threads."""

    def __init__(  # noqa: PLR0913 - the clock, sleep and transport are for tests
        self,
        spec: ProviderSpec,
        *,
        key: str | None = None,
        wait_seconds: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        transport: Callable[..., object] = post_json,
    ) -> None:
        self.spec = spec
        self.__key = key or None
        self._wait = wait_seconds
        # Usage arrives with the response. A capped client admits one paid call at a time.
        limits = spec.limits
        if limits.max_spend_usd_per_job is not None:
            limits = replace(limits, max_concurrency=1)
        self._gate = _Gate(limits, clock, sleep)
        self._sleep = sleep
        self._transport = transport
        self._lock = threading.Lock()
        self._cache: dict[str, _Flight] = {}
        self._spent = 0.0
        self.calls = 0
        """Requests actually sent (cache hits not counted)."""

    @override
    def __repr__(self) -> str:
        return f"ProviderClient({self.spec.id!r}, {self.spec.kind!r}, model={self.spec.model!r})"

    @property
    def spent_usd(self) -> float:
        """US dollars spent so far (with the provider's prices and its token counts)."""
        with self._lock:
            return self._spent

    def cache_key(
        self, prompt: str, system: str | None, max_tokens: int, temperature: float
    ) -> str:
        """SHA-256 over the provider and the exact request."""
        h = hashlib.sha256()
        for part in (
            self.spec.id,
            self.spec.model,
            system or "",
            prompt,
            str(max_tokens),
            repr(float(temperature)),
        ):
            b = part.encode()
            h.update(len(b).to_bytes(8, "little"))
            h.update(b)
        return h.hexdigest()

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Answer:
        """One answer to ``prompt``. Identical concurrent calls share one request."""
        if not self.spec.limits.cache:
            return self._call(prompt, system, max_tokens, temperature)
        key = self.cache_key(prompt, system, max_tokens, temperature)
        with self._lock:
            flight = self._cache.get(key)
            owner = flight is None
            if flight is None:
                flight = _Flight()
                self._cache[key] = flight
        if not owner:
            flight.done.wait()
            if flight.answer is not None:
                return Answer(
                    flight.answer.text, flight.answer.tokens_in, flight.answer.tokens_out, True
                )
            # The first call failed: failures aren't kept, so this call tries on its own.
            return self.complete(
                prompt, system=system, max_tokens=max_tokens, temperature=temperature
            )
        try:
            flight.answer = self._call(prompt, system, max_tokens, temperature)
            return flight.answer
        except BaseException:
            with self._lock:
                self._cache.pop(key, None)
            raise
        finally:
            flight.done.set()

    def _check_spend(self) -> None:
        cap = self.spec.limits.max_spend_usd_per_job
        with self._lock:
            if cap is not None and self._spent >= cap:
                raise ProviderError(
                    LIMIT, f"This job reached the provider's spending cap of {cap:.2f} US dollars."
                )

    def _add_spend(self, counts: tuple[int | None, int | None]) -> tuple[int, int] | None:
        """Return the billable counts for the core, or leave uncertain charges reserved."""
        lim = self.spec.limits
        try:
            cost = sum(
                count * price / 1e6
                for count, price in zip(
                    counts, (lim.price_in_per_mtok, lim.price_out_per_mtok), strict=True
                )
                if count and price
            )
        except OverflowError:
            cost = float("inf")
        with self._lock:
            self._spent += cost
        if lim.max_spend_usd_per_job is None:
            return None
        tokens_in = 0 if lim.price_in_per_mtok == 0 else counts[0]
        tokens_out = 0 if lim.price_out_per_mtok == 0 else counts[1]
        if tokens_in is None or tokens_out is None or max(tokens_in, tokens_out) >= 2**64:
            return None
        return tokens_in, tokens_out

    def _call(self, prompt: str, system: str | None, max_tokens: int, temperature: float) -> Answer:
        url, headers, body = request(
            self.spec, self.__key, Prompt(prompt, system, max_tokens, temperature)
        )
        for attempt in range(RETRIES + 1):
            self._check_spend()
            self._gate.enter(self._wait, shared=self.spec.relay_port is not None)
            try:
                self._check_spend()
                with admission.permit(self.spec.relay_port, self._wait) as receipt:
                    with self._lock:
                        self.calls += 1
                    raw = self._transport(
                        url,
                        headers,
                        body,
                        timeout=self.spec.limits.timeout_seconds,
                        allow_private=self.spec.allow_private,
                    )
                    # Settle before releasing the permit, even for unusable text.
                    if counts := _usage(self.spec.kind, raw):
                        receipt.usage = self._add_spend(counts)
                answer = parse_answer(self.spec.kind, raw)
                if answer is None:
                    raise ProviderError(
                        UNREACHABLE,
                        "The provider's answer has no text where this kind of provider puts it.",
                    )
                if self.__key and self.__key in answer.text:
                    raise ProviderError(UNREACHABLE, "The provider repeated its credential.")
                return answer
            except ProviderError as exc:
                if attempt >= RETRIES or not _retryable(exc):
                    raise
            finally:
                self._gate.leave()
            self._sleep(min(2.0**attempt, 30.0))
        raise ProviderError(UNREACHABLE, "The provider could not be reached.")


def _retryable(exc: ProviderError) -> bool:
    if exc.detail.startswith("http:"):
        return int(exc.detail[5:]) in _RETRY_STATUSES
    # Dropped connections and timeouts; not refused addresses or unknown hosts.
    return exc.code == UNREACHABLE and "could not be reached" in exc.message
