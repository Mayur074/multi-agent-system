"""UrllibTransport against a real HTTP server on 127.0.0.1 (no external network)."""

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mas import Message
from mas.errors import TransientModelError
from mas.llm import OpenAIChatModel, TransportError, UrllibTransport


class Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []  # noqa: RUF012  (shared on purpose: the test reads it)

    def log_message(self, *args: object) -> None:  # keep pytest output clean
        pass

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        Handler.seen.append(
            {"path": self.path, "headers": dict(self.headers), "body": json.loads(body)}
        )
        if self.path.startswith("/ok"):
            self._send(
                200,
                {
                    "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                },
            )
        elif self.path.startswith("/limited"):
            self._send(429, {"error": {"message": "slow down"}}, {"Retry-After": "7"})
        elif self.path.startswith("/slow"):
            time.sleep(1.0)
            self._send(200, {})
        elif self.path.startswith("/drop"):
            # Promise a long body, send a little, hang up.
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b'{"choi')
            self.wfile.flush()
            self.connection.close()
        else:
            self._send(404, {"error": {"message": f"no route {self.path}"}})

    def _send(self, status: int, data: object, headers: dict | None = None) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture(autouse=True)
def _no_proxy_for_loopback(monkeypatch):
    # The sandbox sets HTTPS_PROXY; make sure loopback requests never go through a proxy.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)


def test_round_trip_through_a_real_socket(server):
    m = OpenAIChatModel.vllm("tiny", base_url=f"{server}/ok/v1")
    r = m.chat([Message.user("ping")])
    assert r.message.content == "pong" and r.usage.input_tokens == 3
    req = Handler.seen[-1]
    assert req["path"] == "/ok/v1/chat/completions"
    assert req["headers"]["Content-Type"] == "application/json"
    assert req["body"]["messages"] == [{"role": "user", "content": "ping"}]


def test_error_status_returned_with_lowercased_headers(server):
    resp = UrllibTransport().post(f"{server}/limited", {}, b"{}", 5.0)
    assert resp.status == 429 and resp.header("Retry-After") == "7"
    assert json.loads(resp.body)["error"]["message"] == "slow down"


def test_429_maps_to_transient_with_retry_after(server):
    m = OpenAIChatModel.vllm("tiny", base_url=f"{server}/limited/v1")
    with pytest.raises(TransientModelError) as info:
        m.chat([Message.user("ping")])
    assert info.value.retry_after == 7.0 and info.value.status == 429


def test_timeout(server):
    with pytest.raises(TransportError) as info:
        UrllibTransport().post(f"{server}/slow", {}, b"{}", 0.2)
    assert info.value.timeout


def test_connection_dropped_mid_body(server):
    with pytest.raises(TransportError, match="connection failed"):
        UrllibTransport().post(f"{server}/drop", {}, b"{}", 5.0)


def test_connection_refused():
    # Port 9 (discard) on loopback: nothing listens there in CI.
    with pytest.raises(TransportError, match="connection failed") as info:
        UrllibTransport().post("http://127.0.0.1:9/v1/chat/completions", {}, b"{}", 2.0)
    assert not info.value.timeout
