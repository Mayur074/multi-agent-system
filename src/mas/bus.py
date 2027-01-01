"""Message passing between agents: addressed, routed, logged messages with per-agent inboxes.

The blackboard holds what the team knows; the bus carries who asks whom for
what. Keeping them apart means the state stays a clean record of evidence and
answers, while requests ("check passage p3", "the total looks off by 10") are
messages with a sender, a recipient and an optional `reply_to`.

Rules, checked on every send:
- sender and recipient must be registered participants, and different;
- if `routes` is given, a sender may only address the recipients listed for it
  (so the critic can be limited to replying to the orchestrator);
  `"*"` in a sender's list allows broadcasts;
- content must be non-empty and at most `max_content_chars` (a long message is
  refused, not cut, so nobody acts on half an instruction);
- `reply_to` must name a message that was delivered to the sender.

Refusals raise `RoutingError` with a snake_case code and are kept in
`rejections`. Every message gets a sequence number; each participant has a
read cursor, so `receive()` returns only what is new. Sends and refusals are
recorded as events on the current trace span.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, create_model

from mas.errors import RoutingError, ToolError
from mas.tools.base import Tool
from mas.tracing.spans import current_span

logger = logging.getLogger(__name__)

BROADCAST = "*"
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_KIND_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
DEFAULT_MAX_CONTENT_CHARS = 20_000


class Envelope(BaseModel):
    """One delivered message. `recipient` is a participant or `"*"` for a broadcast."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: PositiveInt
    sender: str
    recipient: str
    kind: str = "note"
    content: str
    reply_to: PositiveInt | None = None
    time: float

    @property
    def id(self) -> str:
        """Short id for prompts and logs, e.g. ``m3``."""
        return f"m{self.seq}"


class RejectedMessage(BaseModel):
    """A refused send, kept for failure analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sender: str
    recipient: str
    kind: str
    code: str
    message: str
    chars: NonNegativeInt
    time: float


class MessageBus:
    """Routes messages between named participants and keeps a read cursor for each."""

    def __init__(
        self,
        participants: Iterable[str],
        *,
        routes: Mapping[str, Iterable[str]] | None = None,
        max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        names = list(participants)
        bad = [n for n in names if not _NAME_RE.match(n)]
        if bad:
            raise ValueError(f"participant names must be lowercase identifiers, got {bad}")
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate participants: {dupes}")
        if not names:
            raise ValueError("a bus needs at least one participant")
        if max_content_chars < 1:
            raise ValueError("max_content_chars must be positive")
        self.participants: tuple[str, ...] = tuple(names)
        self.routes: dict[str, frozenset[str]] | None = None
        if routes is not None:
            self.routes = {}
            for sender, allowed in routes.items():
                allowed_set = frozenset(allowed)
                unknown = sorted((allowed_set | {sender}) - set(names) - {BROADCAST})
                if unknown or sender == BROADCAST:
                    raise ValueError(f"routes name unknown participants: {unknown or [sender]}")
                if sender in allowed_set:
                    raise ValueError(f"route lets {sender!r} message itself")
                self.routes[sender] = allowed_set
        self.max_content_chars = max_content_chars
        self._clock = clock
        self._lock = threading.RLock()
        self._log: list[Envelope] = []
        self._inboxes: dict[str, list[int]] = {n: [] for n in names}
        self._cursors: dict[str, int] = dict.fromkeys(names, 0)
        self._rejections: list[RejectedMessage] = []
        self._subscribers: list[Callable[[Envelope], None]] = []

    # ---- routing rules ----

    def can_send(self, sender: str, recipient: str) -> bool:
        """Whether `sender` may address `recipient` (a participant or `"*"`)."""
        if sender not in self._inboxes or sender == recipient:
            return False
        if recipient != BROADCAST and recipient not in self._inboxes:
            return False
        return self.routes is None or recipient in self.routes.get(sender, frozenset())

    def recipients_of(self, sender: str) -> list[str]:
        """Participants `sender` may address directly, in registration order."""
        return [p for p in self.participants if self.can_send(sender, p)]

    # ---- sending ----

    def send(
        self,
        sender: str,
        recipient: str,
        content: str,
        *,
        kind: str = "note",
        reply_to: int | None = None,
    ) -> Envelope:
        """Deliver a message to one participant. Raises `RoutingError` if refused."""
        if recipient == BROADCAST:
            raise RoutingError("use_broadcast", "use broadcast() to address everyone")
        return self._deliver(sender, recipient, content, kind, reply_to)

    def broadcast(self, sender: str, content: str, *, kind: str = "note") -> Envelope:
        """Deliver a message to every participant except the sender."""
        return self._deliver(sender, BROADCAST, content, kind, None)

    def subscribe(self, callback: Callable[[Envelope], None]) -> None:
        """Call `callback` after every delivered message. Failures are logged, not raised."""
        self._subscribers.append(callback)

    def _deliver(
        self, sender: str, recipient: str, content: str, kind: str, reply_to: int | None
    ) -> Envelope:
        with self._lock:
            try:
                self._check(sender, recipient, content, kind, reply_to)
            except RoutingError as exc:
                self._reject(sender, recipient, kind, len(content), exc)
                raise
            env = Envelope(
                seq=len(self._log) + 1,
                sender=sender,
                recipient=recipient,
                kind=kind,
                content=content,
                reply_to=reply_to,
                time=self._clock(),
            )
            self._log.append(env)
            targets = (
                [p for p in self.participants if p != sender]
                if recipient == BROADCAST
                else [recipient]
            )
            for t in targets:
                self._inboxes[t].append(env.seq)
        _trace_message(env)
        for cb in list(self._subscribers):
            try:
                cb(env)
            except Exception:
                logger.exception("bus subscriber %r failed on message %d", cb, env.seq)
        return env

    def _check(
        self, sender: str, recipient: str, content: str, kind: str, reply_to: int | None
    ) -> None:
        if sender not in self._inboxes:
            raise RoutingError("unknown_sender", f"{sender!r} is not on the bus")
        if recipient != BROADCAST and recipient not in self._inboxes:
            raise RoutingError(
                "unknown_recipient",
                f"no participant {recipient!r}; {sender!r} may message: "
                f"{', '.join(self.recipients_of(sender)) or '(nobody)'}",
            )
        if recipient == sender:
            raise RoutingError("self_message", f"{sender!r} can't message itself")
        if not self.can_send(sender, recipient):
            target = "everyone" if recipient == BROADCAST else repr(recipient)
            raise RoutingError(
                "route_not_allowed",
                f"{sender!r} may not message {target}; allowed: "
                f"{', '.join(self.recipients_of(sender)) or '(nobody)'}",
            )
        if not _KIND_RE.match(kind):
            raise RoutingError("invalid_kind", f"kind must be a lowercase identifier, got {kind!r}")
        if not content.strip():
            raise RoutingError("empty_content", "message content is empty")
        if len(content) > self.max_content_chars:
            raise RoutingError(
                "message_too_long",
                f"message has {len(content)} characters; the limit is {self.max_content_chars}. "
                "Put long material in the shared state and refer to it.",
            )
        if reply_to is not None:
            if not 1 <= reply_to <= len(self._log):
                raise RoutingError("unknown_reply", f"there is no message m{reply_to}")
            if reply_to not in self._inboxes[sender]:
                raise RoutingError(
                    "reply_not_received", f"{sender!r} never received m{reply_to}, so can't reply"
                )

    def _reject(
        self, sender: str, recipient: str, kind: str, chars: int, exc: RoutingError
    ) -> None:
        self._rejections.append(
            RejectedMessage(
                sender=sender,
                recipient=recipient,
                kind=kind,
                code=exc.code,
                message=str(exc),
                chars=chars,
                time=self._clock(),
            )
        )
        span = current_span()
        if span is not None:
            span.event(
                "message_rejected", sender=sender, recipient=recipient, kind=kind, code=exc.code
            )

    # ---- reading ----

    def receive(self, participant: str) -> list[Envelope]:
        """Messages delivered to `participant` since its last `receive`, oldest first."""
        with self._lock:
            self._known(participant)
            box = self._inboxes[participant]
            new = box[self._cursors[participant] :]
            self._cursors[participant] = len(box)
            return [self._log[i - 1] for i in new]

    def unread(self, participant: str) -> int:
        """How many messages `participant` hasn't received yet."""
        with self._lock:
            self._known(participant)
            return len(self._inboxes[participant]) - self._cursors[participant]

    def inbox(self, participant: str) -> tuple[Envelope, ...]:
        """Every message ever delivered to `participant`, read or not."""
        with self._lock:
            self._known(participant)
            return tuple(self._log[i - 1] for i in self._inboxes[participant])

    def thread(self, seq: int) -> list[Envelope]:
        """The chain of replies ending at message `seq`, oldest first."""
        with self._lock:
            if not 1 <= seq <= len(self._log):
                raise KeyError(f"there is no message m{seq}")
            chain = [self._log[seq - 1]]
            while chain[-1].reply_to is not None:
                chain.append(self._log[chain[-1].reply_to - 1])
            return chain[::-1]

    @property
    def history(self) -> tuple[Envelope, ...]:
        """Every delivered message, in order."""
        with self._lock:
            return tuple(self._log)

    @property
    def rejections(self) -> tuple[RejectedMessage, ...]:
        """Every refused send, in order."""
        with self._lock:
            return tuple(self._rejections)

    def _known(self, participant: str) -> None:
        if participant not in self._inboxes:
            raise KeyError(f"{participant!r} is not on the bus; participants: {self.participants}")


def render_messages(messages: Sequence[Envelope]) -> str:
    """Messages as prompt text, one block per message with its id, sender and kind."""
    if not messages:
        return "No new messages."
    blocks = []
    for m in messages:
        to = "everyone" if m.recipient == BROADCAST else m.recipient
        head = f"[{m.id}] {m.sender} -> {to} ({m.kind})"
        if m.reply_to is not None:
            head += f", reply to m{m.reply_to}"
        blocks.append(f"{head}:\n{m.content}")
    return "\n\n".join(blocks)


def bus_tools(bus: MessageBus, participant: str) -> list[Tool]:
    """Tools for one agent: `read_messages`, and `send_message` if it may address anyone.

    The `to` argument is an enum of the recipients this participant's routes
    allow, so the model can't even name a forbidden recipient in a valid call.
    """
    if participant not in bus.participants:
        raise ValueError(f"{participant!r} is not on the bus")

    def read_messages() -> str:
        return render_messages(bus.receive(participant))

    tools = [
        Tool(
            read_messages,
            create_model("ReadMessagesArgs", __config__=ConfigDict(extra="forbid")),
            name="read_messages",
            description="Read new messages sent to you by other agents.",
        )
    ]
    allowed = bus.recipients_of(participant)
    if allowed:

        def send_message(to: str, content: str, reply_to: int | None = None) -> str:
            try:
                env = bus.send(participant, to, content, reply_to=reply_to)
            except RoutingError as exc:
                raise ToolError(exc.code, str(exc)) from exc
            return f"sent {env.id} to {to}"

        to_type: Any = Literal[tuple(allowed)]
        args = create_model(
            "SendMessageArgs",
            __config__=ConfigDict(extra="forbid"),
            to=(
                to_type,
                Field(
                    description="Who to send the message to.",
                    json_schema_extra=lambda schema: _as_enum(schema, allowed),
                ),
            ),
            content=(str, Field(description="The message. Be specific; refer to state fields.")),
            reply_to=(
                PositiveInt | None,
                Field(None, description="Number of the message you are answering (m3 -> 3)."),
            ),
        )
        tools.append(
            Tool(
                send_message,
                args,
                name="send_message",
                description="Send a message to another agent on your team.",
            )
        )
    return tools


def _as_enum(schema: dict[str, Any], allowed: list[str]) -> None:
    # pydantic writes a one-value Literal as {"const": ...}; an enum is the form that
    # tool-calling servers (and their constrained decoders) handle most consistently.
    schema.pop("const", None)
    schema["enum"] = list(allowed)
    schema["type"] = "string"


def _trace_message(env: Envelope) -> None:
    span = current_span()
    if span is None:
        return
    attrs: dict[str, Any] = {
        "seq": env.seq,
        "sender": env.sender,
        "recipient": env.recipient,
        "kind": env.kind,
    }
    if env.reply_to is not None:
        attrs["reply_to"] = env.reply_to
    attrs["content"] = span.tracer.content(env.content)
    span.event("message", **attrs)
