"""Message bus: delivery, cursors, routing rules, refusals, threads and tracing."""

import logging
import threading

import pytest

from mas import MessageBus, RoutingError
from mas.bus import BROADCAST, render_messages
from mas.tracing import Tracer
from mas.tracing.spans import MemorySink

ROUTES = {"boss": ["a", "b", BROADCAST], "a": ["boss", "b"], "b": ["boss"]}


def clock():
    t = [0.0]

    def tick() -> float:
        t[0] += 1.0
        return t[0]

    return tick


@pytest.fixture
def bus():
    return MessageBus(["boss", "a", "b"], routes=ROUTES, clock=clock())


def test_send_and_receive_with_cursor(bus):
    m1 = bus.send("boss", "a", "find X", kind="task")
    m2 = bus.send("b", "boss", "hello")
    assert (m1.seq, m1.id, m1.kind, m1.time) == (1, "m1", "task", 1.0)
    assert bus.unread("a") == 1
    assert bus.receive("a") == [m1]
    assert bus.receive("a") == []
    assert bus.unread("a") == 0
    assert bus.receive("boss") == [m2]
    assert bus.inbox("a") == (m1,)  # read messages stay in the inbox
    assert bus.history == (m1, m2)


def test_receive_only_returns_messages_since_last_receive(bus):
    bus.send("boss", "a", "one")
    bus.receive("a")
    bus.send("b", "boss", "unrelated")
    bus.send("boss", "a", "two")
    assert [m.content for m in bus.receive("a")] == ["two"]


def test_broadcast_reaches_everyone_but_the_sender(bus):
    m = bus.broadcast("boss", "stop", kind="control")
    assert m.recipient == BROADCAST
    assert bus.receive("a") == [m]
    assert bus.receive("b") == [m]
    assert bus.receive("boss") == []


def test_reply_threads(bus):
    q = bus.send("boss", "a", "what year?")
    r = bus.send("a", "boss", "1874", reply_to=q.seq)
    rr = bus.send("boss", "a", "source?", reply_to=r.seq)
    assert bus.thread(rr.seq) == [q, r, rr]
    assert bus.thread(q.seq) == [q]
    with pytest.raises(KeyError):
        bus.thread(99)


def test_replying_to_a_broadcast_is_allowed(bus):
    m = bus.broadcast("boss", "anyone?")
    r = bus.send("b", "boss", "me", reply_to=m.seq)
    assert r.reply_to == 1


@pytest.mark.parametrize(
    ("sender", "recipient", "content", "kwargs", "code"),
    [
        ("ghost", "a", "hi", {}, "unknown_sender"),
        ("boss", "ghost", "hi", {}, "unknown_recipient"),
        ("a", "a", "hi", {}, "self_message"),
        ("b", "a", "hi", {}, "route_not_allowed"),
        ("boss", "a", "", {}, "empty_content"),
        ("boss", "a", " \n\t", {}, "empty_content"),
        ("boss", "a", "x" * 101, {}, "message_too_long"),
        ("boss", "a", "hi", {"kind": "Bad Kind"}, "invalid_kind"),
        ("boss", "a", "hi", {"reply_to": 5}, "unknown_reply"),
        ("boss", BROADCAST, "hi", {}, "use_broadcast"),
    ],
)
def test_refused_sends(sender, recipient, content, kwargs, code):
    bus = MessageBus(["boss", "a", "b"], routes=ROUTES, max_content_chars=100)
    with pytest.raises(RoutingError) as exc:
        bus.send(sender, recipient, content, **kwargs)
    assert exc.value.code == code
    assert bus.history == ()
    assert all(bus.unread(p) == 0 for p in bus.participants)
    if code != "use_broadcast":
        [rej] = bus.rejections
        assert (rej.code, rej.sender, rej.chars) == (code, sender, len(content))


def test_content_at_exactly_the_limit_is_accepted():
    bus = MessageBus(["a", "b"], max_content_chars=100)
    assert bus.send("a", "b", "x" * 100).seq == 1


def test_broadcast_needs_a_route(bus):
    with pytest.raises(RoutingError) as exc:
        bus.broadcast("a", "hi all")
    assert exc.value.code == "route_not_allowed"
    assert "may not message everyone" in str(exc.value)


def test_cannot_reply_to_a_message_never_received(bus):
    m = bus.send("boss", "b", "private")
    with pytest.raises(RoutingError) as exc:
        bus.send("a", "boss", "re", reply_to=m.seq)
    assert exc.value.code == "reply_not_received"


def test_refusal_messages_say_who_may_be_messaged(bus):
    with pytest.raises(RoutingError, match=r"allowed: boss$"):
        bus.send("b", "a", "hi")
    with pytest.raises(RoutingError, match="may message: boss, b"):
        bus.send("a", "ghost", "hi")


def test_without_routes_everyone_may_message_everyone():
    bus = MessageBus(["x", "y", "z"])
    bus.send("z", "x", "hi")
    bus.broadcast("y", "all")
    assert bus.recipients_of("x") == ["y", "z"]
    assert bus.can_send("x", BROADCAST)
    assert not bus.can_send("x", "x")


def test_sender_missing_from_routes_may_send_nothing():
    bus = MessageBus(["a", "b"], routes={"a": ["b"]})
    assert bus.recipients_of("b") == []
    with pytest.raises(RoutingError, match=r"\(nobody\)"):
        bus.send("b", "a", "hi")


@pytest.mark.parametrize(
    ("participants", "routes", "match"),
    [
        (["a", "a"], None, "duplicate"),
        (["A"], None, "lowercase"),
        (["*"], None, "lowercase"),
        ([], None, "at least one"),
        (["a", "b"], {"a": ["c"]}, "unknown participants"),
        (["a", "b"], {"c": ["a"]}, "unknown participants"),
        (["a", "b"], {"a": ["a"]}, "itself"),
        (["a", "b"], {"*": ["a"]}, "unknown participants"),
    ],
)
def test_bad_bus_configs(participants, routes, match):
    with pytest.raises(ValueError, match=match):
        MessageBus(participants, routes=routes)


def test_reading_for_an_unknown_participant_raises(bus):
    for method in (bus.receive, bus.unread, bus.inbox):
        with pytest.raises(KeyError, match="not on the bus"):
            method("ghost")


def test_subscribers_and_failing_subscribers(bus, caplog):
    seen = []
    bus.subscribe(seen.append)
    bus.subscribe(lambda m: 1 / 0)
    with caplog.at_level(logging.ERROR, logger="mas.bus"):
        m = bus.send("boss", "a", "hi")
    assert seen == [m]
    assert "subscriber" in caplog.text


def test_concurrent_sends_are_all_delivered_once():
    senders = [f"s{i}" for i in range(6)]
    bus = MessageBus([*senders, "sink"])
    barrier = threading.Barrier(len(senders))

    def worker(name: str) -> None:
        barrier.wait()
        for j in range(100):
            bus.send(name, "sink", f"{name}:{j}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in senders]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    got = bus.receive("sink")
    assert [m.seq for m in got] == list(range(1, 601))
    assert len({m.content for m in got}) == 600


def test_render_messages():
    bus = MessageBus(["boss", "a"])
    q = bus.send("boss", "a", "what year?", kind="task")
    bus.send("a", "boss", "1874", reply_to=q.seq)
    b = bus.broadcast("boss", "thanks")
    assert render_messages([q]) == "[m1] boss -> a (task):\nwhat year?"
    assert render_messages(bus.inbox("boss")) == "[m2] a -> boss (note), reply to m1:\n1874"
    assert render_messages([b]).startswith("[m3] boss -> everyone (note)")
    assert render_messages([]) == "No new messages."


def test_messages_and_refusals_are_traced_on_the_current_span(bus):
    sink = MemorySink()
    tracer = Tracer([sink], max_content_chars=5)
    with tracer.span("run", "r"):
        bus.send("boss", "a", "a long instruction", kind="task")
        with pytest.raises(RoutingError):
            bus.send("b", "a", "nope")
    [span] = sink.spans
    sent, refused = span.events
    assert sent.name == "message"
    assert sent.attributes["content"].startswith("a lon... [")
    assert (sent.attributes["sender"], sent.attributes["kind"]) == ("boss", "task")
    assert refused.name == "message_rejected"
    assert refused.attributes["code"] == "route_not_allowed"


def test_message_content_not_traced_when_capture_is_off(bus):
    sink = MemorySink()
    with Tracer([sink], capture_content=False).span("run", "r"):
        bus.send("boss", "a", "secret")
    assert sink.spans[0].events[0].attributes["content"] is None
