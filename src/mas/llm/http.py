"""The HTTP layer under the real backends: a tiny transport interface and a shared base class.

Backends never talk to the network directly. They build a JSON payload and
hand it to a `Transport`, which returns status, headers and body. That gives
three things:

- tests swap in `FakeTransport` and replay recorded payloads with no network;
- `RecordingTransport` wraps a real transport on Colab and saves request and
  response pairs (with credentials stripped) to turn into new test fixtures;
- the default `UrllibTransport` uses only the standard library, so the package
  keeps pydantic as its single runtime dependency. It honours the usual
  ``HTTPS_PROXY`` / ``NO_PROXY`` variables through `urllib`.

`HttpChatModel` turns transport results into this package's error types:
connection failures, timeouts and transient statuses become
`TransientModelError` (with the server's Retry-After), context-window overflows
become `ContextWindowExceeded`, and everything else a plain `ModelError`.
Error messages carry the provider's error text but never request headers, so
an API key can't leak into a log or a trace.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mas.errors import ContextWindowExceeded, MASError, ModelError, TransientModelError
from mas.llm.base import ChatModel, Pricing
from mas.retry import error_from_status, parse_retry_after

logger = logging.getLogger(__name__)

# Phrases providers use for "your prompt is longer than the context window".
_CONTEXT_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "too many tokens",
)
_SECRET_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "cookie"})


class TransportError(MASError):
    """The request never produced an HTTP response: refused, reset, timed out."""

    def __init__(self, message: str, *, timeout: bool = False) -> None:
        self.timeout = timeout
        super().__init__(message)


@dataclass(frozen=True)
class HttpResponse:
    """Status, headers (lower-cased names) and raw body of one response."""

    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)

    def header(self, name: str) -> str | None:
        """A header value by case-insensitive name."""
        return self.headers.get(name.lower())


class Transport(Protocol):
    """Sends one POST. Raises `TransportError` when no response arrived."""

    def post(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse: ...


class UrllibTransport:
    """The default transport: `urllib.request`, no third-party HTTP client."""

    def post(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse:
        """POST `body` to `url`; non-2xx statuses are returned, not raised."""
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as resp:
                return HttpResponse(resp.status, resp.read(), _lower(resp.headers.items()))
        except urllib.error.HTTPError as err:
            with err:
                return HttpResponse(err.code, err.read(), _lower(err.headers.items()))
        except TimeoutError as err:
            raise TransportError(f"timed out after {timeout_s:g}s", timeout=True) from err
        except urllib.error.URLError as err:
            timed_out = isinstance(err.reason, TimeoutError)
            raise TransportError(f"connection failed: {err.reason}", timeout=timed_out) from err
        except (ConnectionError, http.client.HTTPException) as err:
            raise TransportError(f"connection failed: {type(err).__name__}: {err}") from err


FakeReply = HttpResponse | Exception | Callable[[dict[str, Any]], HttpResponse]


class FakeTransport:
    """Replays canned responses in order and records every request. For tests.

    Each reply is an `HttpResponse`, an exception to raise (e.g. a
    `TransportError`), or a function of the decoded request payload.
    """

    def __init__(self, replies: Sequence[FakeReply]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def post(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse:
        """Record the request and return (or raise) the next reply."""
        payload = json.loads(body)
        self.requests.append((url, dict(headers), payload))
        if not self.replies:
            raise AssertionError(f"FakeTransport: no reply left for request {len(self.requests)}")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(payload)
        return reply

    @staticmethod
    def json(status: int, data: Any, headers: Mapping[str, str] | None = None) -> HttpResponse:
        """An `HttpResponse` with a JSON body."""
        return HttpResponse(status, json.dumps(data).encode(), _lower((headers or {}).items()))


class RecordingTransport:
    """Wraps a transport and appends each exchange to a JSONL file, credentials removed.

    Used on Colab to capture real provider payloads (including malformed tool
    calls from small models) that then become offline test fixtures.
    """

    def __init__(self, inner: Transport, path: str | Path) -> None:
        self.inner = inner
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def post(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse:
        """Forward the request, then record it with its response or error."""
        record: dict[str, Any] = {
            "url": url,
            "request_headers": redact_headers(headers),
            "request": _maybe_json(body),
        }
        try:
            resp = self.inner.post(url, headers, body, timeout_s)
        except TransportError as err:
            record["error"] = str(err)
            self._write(record)
            raise
        record.update(
            status=resp.status, headers=dict(resp.headers), response=_maybe_json(resp.body)
        )
        self._write(record)
        return resp

    def _write(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Headers with credential values replaced, safe to log or save."""
    return {k: ("<redacted>" if k.lower() in _SECRET_HEADERS else v) for k, v in headers.items()}


class HttpChatModel(ChatModel):
    """Shared plumbing for JSON-over-HTTP chat backends.

    Subclasses build the payload and parse the response; this class sends it
    and maps failures to the error types the retry layer understands.
    """

    def __init__(
        self,
        *,
        name: str,
        url: str,
        headers: Mapping[str, str],
        pricing: Pricing | None = None,
        timeout_s: float = 120.0,
        transport: Transport | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.name = name
        self.url = url
        self.pricing = pricing or Pricing()
        self.timeout_s = timeout_s
        self._headers = {"Content-Type": "application/json", **headers}
        self._transport: Transport = transport or UrllibTransport()

    @property
    def cache_identity(self) -> str:
        """Model name plus endpoint: the same model name served elsewhere may differ."""
        return f"{self.name}@{self.url}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, url={self.url!r})"

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Send `payload`; return the decoded JSON body and the round-trip seconds."""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        start = time.perf_counter()
        try:
            resp = self._transport.post(self.url, self._headers, body, self.timeout_s)
        except TransportError as err:
            raise TransientModelError(f"{self.name}: {err}") from err
        elapsed = time.perf_counter() - start
        if resp.status >= 400:
            raise self._status_error(resp)
        try:
            data = json.loads(resp.body)
        except (json.JSONDecodeError, UnicodeDecodeError) as err:
            # A 2xx with a cut-off body is what a dropped connection looks like.
            raise TransientModelError(
                f"{self.name}: response body is not JSON ({len(resp.body)} bytes)"
            ) from err
        if not isinstance(data, dict):
            raise ModelError(f"{self.name}: expected a JSON object, got {type(data).__name__}")
        if data.get("error"):
            # Some proxies and local servers report errors with a 200 status.
            raise ModelError(f"{self.name}: {_error_text(data)}")
        return data, elapsed

    def _status_error(self, resp: HttpResponse) -> ModelError:
        text = _error_text(_maybe_json(resp.body))
        if resp.status in (400, 413) and any(m in text.lower() for m in _CONTEXT_MARKERS):
            return ContextWindowExceeded(f"{self.name}: HTTP {resp.status}: {text}")
        return error_from_status(
            resp.status,
            f"{self.name}: {text}",
            retry_after=parse_retry_after(resp.header("retry-after")),
        )


def api_key_from_env(env_var: str, explicit: str | None = None) -> str:
    """An API key passed in, or read from `env_var`. Raises `ModelError` naming the variable."""
    key = explicit if explicit is not None else os.environ.get(env_var, "")
    if not key.strip():
        raise ModelError(f"no API key: set the {env_var} environment variable")
    return key.strip()


def _error_text(data: Any, limit: int = 500) -> str:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            parts = [str(err.get(k)) for k in ("type", "code", "message") if err.get(k)]
            text = ": ".join(dict.fromkeys(parts)) or json.dumps(err)
        elif isinstance(err, str):
            text = err
        else:
            text = str(data.get("message") or data.get("detail") or json.dumps(data))
    else:
        text = str(data)
    return text if len(text) <= limit else text[:limit] + "..."


def _maybe_json(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body.decode("utf-8", errors="replace")


def _lower(items: Any) -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in items}
