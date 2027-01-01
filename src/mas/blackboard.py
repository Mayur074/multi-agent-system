"""Shared state for a team of agents: a typed blackboard with write rules and an event log.

The state is a frozen pydantic model chosen by the caller (`mas.team.TaskState`
for the benchmark team). Agents never mutate it directly. Every change is a
write through the board:

- `set(author, field, value)` replaces a field, `append(author, field, item)`
  adds one item to a tuple or list field;
- a `WritePolicy` says which authors may write which fields and how (set or
  append only, optionally write-once), so the critic can't overwrite evidence
  and the researcher can't mark its own answer as verified;
- the new value is validated by building the whole state model again, so field
  constraints and cross-field validators hold after every write, not only at
  the start;
- an accepted write becomes a `StateEvent` in an append-only log. Each event
  stores the SHA-256 of the previous one (the first, of the initial state), so
  `verify()` detects an edited, dropped or reordered event, and `replay()`
  rebuilds a board from its initial state and the log, re-checking every rule
  on the way. The chain catches accidents and bugs (a log from another
  question, a truncated file, an edited value); it is not a signature, since
  anyone who can rewrite the file can recompute every hash;
- a refused write raises `StateWriteError` with a snake_case code and is kept
  in `rejections`, because refused writes are a failure mode the experiments
  count.

Writes and refusals are recorded as events on the current trace span (if any),
and `trace_snapshot()` writes the full state as its own span, so a trace shows
what the team knew at each point of a run.

The board is thread-safe (one lock around writes and reads), so agents run in
parallel later can share it. `expected_version` gives optimistic concurrency:
a writer that read version 7 and passes `expected_version=7` is refused if
someone else wrote in between.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Annotated, Any, Generic, Literal, TypeVar, Union, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    TypeAdapter,
    ValidationError,
    create_model,
    model_validator,
)

from mas.errors import StateWriteError, ToolError
from mas.tools.base import Tool
from mas.tracing.spans import Tracer, current_span

logger = logging.getLogger(__name__)

WriteMode = Literal["set", "append"]
S = TypeVar("S", bound=BaseModel)

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


class FieldRule(BaseModel):
    """Who may write one field, and how.

    `mode="append"` fields only grow (the field must be a tuple or list);
    `once=True` means the field can be set a single time (e.g. the final answer).
    A field with no writers is fixed at creation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    writers: frozenset[str] = frozenset()
    mode: WriteMode = "set"
    once: bool = False

    @model_validator(mode="after")
    def _check(self) -> FieldRule:
        if self.once and self.mode != "set":
            raise ValueError("once=True only makes sense for mode='set'")
        bad = sorted(w for w in self.writers if not _NAME_RE.match(w))
        if bad:
            raise ValueError(f"writer names must be lowercase identifiers, got {bad}")
        return self


class WritePolicy(BaseModel):
    """Field name to `FieldRule`. Fields without a rule can't be written by anyone."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules: dict[str, FieldRule] = Field(default_factory=dict)

    def rule(self, field: str) -> FieldRule | None:
        """The rule for `field`, if there is one."""
        return self.rules.get(field)

    def writable_by(self, author: str) -> list[str]:
        """Fields `author` may write, in policy order."""
        return [f for f, r in self.rules.items() if author in r.writers]

    def authors(self) -> set[str]:
        """Everyone named as a writer of some field."""
        return {w for r in self.rules.values() for w in r.writers}


class StateEvent(BaseModel):
    """One accepted write. `version` after the write equals `seq`.

    `value` is the JSON form of what was written: the new field value for a
    set, the added item for an append.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: PositiveInt
    author: str
    field: str
    op: WriteMode
    value: Any
    reason: str | None = None
    time: float
    prev_hash: str
    hash: str

    def expected_hash(self) -> str:
        """The hash this event should have, given its contents and `prev_hash`."""
        return _event_hash(
            self.prev_hash,
            seq=self.seq,
            author=self.author,
            field=self.field,
            op=self.op,
            value=self.value,
            reason=self.reason,
            time=self.time,
        )


class RejectedWrite(BaseModel):
    """A refused write, kept for failure analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    author: str
    field: str
    op: WriteMode
    code: str
    message: str
    version: NonNegativeInt = Field(description="board version when the write was refused")
    time: float


class StateSnapshot(BaseModel):
    """The state at one version, in JSON form, with the hash of the last event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: NonNegativeInt
    head: str
    state: dict[str, Any]


class Blackboard(Generic[S]):
    """A typed shared state that agents change only through checked, logged writes."""

    def __init__(
        self,
        state_model: type[S],
        policy: WritePolicy,
        initial: S | Mapping[str, Any],
        *,
        tracer: Tracer | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not (isinstance(state_model, type) and issubclass(state_model, BaseModel)):
            raise TypeError(f"state_model must be a pydantic model class, got {state_model!r}")
        unknown = sorted(set(policy.rules) - set(state_model.model_fields))
        if unknown:
            raise ValueError(f"policy names fields {state_model.__name__} doesn't have: {unknown}")
        self._item_types: dict[str, Any] = {}
        self._item_adapters: dict[str, TypeAdapter[Any]] = {}
        for field, rule in policy.rules.items():
            if rule.mode == "append":
                item = _sequence_item_type(state_model.model_fields[field].annotation)
                if item is None:
                    raise ValueError(
                        f"field {field!r} is append-only, so it must be a tuple[X, ...] or "
                        f"list[X], got {state_model.model_fields[field].annotation!r}"
                    )
                self._item_types[field] = item
                self._item_adapters[field] = TypeAdapter(item)
        self.state_model = state_model
        self.policy = policy
        self.tracer = tracer
        self._clock = clock
        self._lock = threading.RLock()
        self._initial = (
            initial if isinstance(initial, state_model) else state_model.model_validate(initial)
        )
        self._state: S = self._initial
        self._genesis = _genesis_hash(self._initial)
        self._events: list[StateEvent] = []
        self._rejections: list[RejectedWrite] = []
        self._set_counts: dict[str, int] = {}
        self._subscribers: list[Callable[[StateEvent], None]] = []

    # ---- reading ----

    @property
    def state(self) -> S:
        """The current state (frozen models can be shared freely)."""
        with self._lock:
            return self._state

    @property
    def initial(self) -> S:
        """The state the board was created with."""
        return self._initial

    @property
    def version(self) -> int:
        """Number of accepted writes so far."""
        with self._lock:
            return len(self._events)

    @property
    def head(self) -> str:
        """Hash of the last event, or of the initial state before the first write."""
        with self._lock:
            return self._events[-1].hash if self._events else self._genesis

    @property
    def events(self) -> tuple[StateEvent, ...]:
        """The accepted writes, oldest first."""
        with self._lock:
            return tuple(self._events)

    @property
    def rejections(self) -> tuple[RejectedWrite, ...]:
        """The refused writes, oldest first."""
        with self._lock:
            return tuple(self._rejections)

    def item_type(self, field: str) -> Any:
        """The element type of an append-only field."""
        return self._item_types[field]

    def snapshot(self) -> StateSnapshot:
        """The current state in JSON form, with its version and head hash."""
        with self._lock:
            return StateSnapshot(
                version=len(self._events),
                head=self.head,
                state=self._state.model_dump(mode="json"),
            )

    def state_at(self, version: int) -> S:
        """The state right after write number `version` (0 is the initial state)."""
        with self._lock:
            if not 0 <= version <= len(self._events):
                raise ValueError(f"version must be in [0, {len(self._events)}], got {version}")
            events = self._events[:version]
        state = self._initial
        for ev in events:
            state = self._apply(state, ev.field, ev.op, ev.value)
        return state

    def render(self, fields: Iterable[str] | None = None) -> str:
        """The state (or some fields of it) as indented JSON, for an agent's prompt."""
        data = self.snapshot()
        names = list(data.state) if fields is None else list(fields)
        unknown = [f for f in names if f not in data.state]
        if unknown:
            raise KeyError(f"unknown fields {unknown}; the state has {list(data.state)}")
        body = json.dumps({f: data.state[f] for f in names}, indent=2, ensure_ascii=False)
        return f"version {data.version}\n{body}"

    # ---- writing ----

    def set(
        self,
        author: str,
        field: str,
        value: Any,
        *,
        reason: str | None = None,
        expected_version: int | None = None,
    ) -> StateEvent:
        """Replace `field` with `value`. Raises `StateWriteError` if refused."""
        return self._write(author, field, "set", value, reason, expected_version)

    def append(
        self,
        author: str,
        field: str,
        item: Any,
        *,
        reason: str | None = None,
        expected_version: int | None = None,
    ) -> StateEvent:
        """Add `item` to the end of an append-only field. Raises `StateWriteError` if refused."""
        return self._write(author, field, "append", item, reason, expected_version)

    def subscribe(self, callback: Callable[[StateEvent], None]) -> None:
        """Call `callback` after every accepted write. A failing callback is logged, not raised."""
        self._subscribers.append(callback)

    def _write(
        self,
        author: str,
        field: str,
        op: WriteMode,
        value: Any,
        reason: str | None,
        expected_version: int | None,
    ) -> StateEvent:
        with self._lock:
            try:
                self._check(author, field, op, expected_version)
                new_state = self._apply(self._state, field, op, value)
            except StateWriteError as exc:
                self._reject(author, field, op, exc)
                raise
            # Dump only what was written. Dumping the whole list to keep its last
            # item costs a full serialisation of the list on every append.
            if op == "append":
                json_value = self._item_adapters[field].dump_python(
                    getattr(new_state, field)[-1], mode="json"
                )
            else:
                json_value = new_state.model_dump(mode="json", include={field})[field]
            seq = len(self._events) + 1
            now = self._clock()
            prev = self.head
            event = StateEvent(
                seq=seq,
                author=author,
                field=field,
                op=op,
                value=json_value,
                reason=reason,
                time=now,
                prev_hash=prev,
                hash=_event_hash(
                    prev,
                    seq=seq,
                    author=author,
                    field=field,
                    op=op,
                    value=json_value,
                    reason=reason,
                    time=now,
                ),
            )
            self._events.append(event)
            self._state = new_state
            if op == "set":
                self._set_counts[field] = self._set_counts.get(field, 0) + 1
        self._trace_write(event)
        for cb in list(self._subscribers):
            try:
                cb(event)
            except Exception:
                logger.exception("blackboard subscriber %r failed on event %d", cb, event.seq)
        return event

    def _check(self, author: str, field: str, op: WriteMode, expected: int | None) -> None:
        if field not in self.state_model.model_fields:
            raise StateWriteError(
                "unknown_field",
                f"there is no field {field!r}; fields: {list(self.state_model.model_fields)}",
            )
        rule = self.policy.rule(field)
        if rule is None or author not in rule.writers:
            mine = self.policy.writable_by(author) or ["(none)"]
            raise StateWriteError(
                "permission_denied",
                f"{author!r} may not write {field!r}; {author!r} may write: {', '.join(mine)}",
            )
        if op != rule.mode:
            raise StateWriteError(
                "wrong_mode",
                f"{field!r} is {'append-only' if rule.mode == 'append' else 'set, not appended'}"
                f"; use {rule.mode}",
            )
        if expected is not None and expected != len(self._events):
            raise StateWriteError(
                "stale_version",
                f"expected version {expected} but the state is at version {len(self._events)}; "
                "read it again before writing",
            )
        if rule.once and self._set_counts.get(field, 0) > 0:
            raise StateWriteError("write_once", f"{field!r} can only be set once and already is")

    def _apply(self, state: S, field: str, op: WriteMode, value: Any) -> S:
        data = {name: getattr(state, name) for name in self.state_model.model_fields}
        data[field] = (*data[field], value) if op == "append" else value
        try:
            return self.state_model.model_validate(data)
        except ValidationError as exc:
            raise StateWriteError("invalid_value", _validation_message(exc, field)) from exc

    def _reject(self, author: str, field: str, op: WriteMode, exc: StateWriteError) -> None:
        rejected = RejectedWrite(
            author=author,
            field=field,
            op=op,
            code=exc.code,
            message=str(exc),
            version=len(self._events),
            time=self._clock(),
        )
        self._rejections.append(rejected)
        span = current_span()
        if span is not None:
            span.event("state_write_rejected", author=author, field=field, op=op, code=exc.code)

    def _trace_write(self, event: StateEvent) -> None:
        span = current_span()
        if span is not None:
            span.event(
                "state_write",
                seq=event.seq,
                author=event.author,
                field=event.field,
                op=event.op,
                value=span.tracer.content(event.value),
            )

    # ---- tracing, integrity and replay ----

    def trace_snapshot(self, label: str = "snapshot") -> StateSnapshot:
        """Write the full state as a `custom` span named `state:<label>` and return it.

        Uses the board's tracer, or the tracer of the current span. With
        neither, or with content capture off, only the version and head are
        recorded (or nothing at all when there is no tracer).
        """
        snap = self.snapshot()
        span = current_span()
        tracer = self.tracer or (span.tracer if span is not None else None)
        if tracer is None:
            return snap
        with tracer.span(
            "custom",
            f"state:{label}",
            version=snap.version,
            head=snap.head,
            state=tracer.content(snap.state),
            rejections=len(self._rejections),
        ):
            pass
        return snap

    def verify(self) -> None:
        """Check the event log's hash chain. Raises `StateWriteError('log_integrity')`."""
        _verify_chain(self.events, self._genesis)

    @classmethod
    def replay(
        cls,
        state_model: type[S],
        policy: WritePolicy,
        initial: S | Mapping[str, Any],
        events: Sequence[StateEvent],
        *,
        tracer: Tracer | None = None,
        clock: Callable[[], float] = time.time,
    ) -> Blackboard[S]:
        """Rebuild a board from its initial state and event log.

        The hash chain is verified first; then every event is applied through
        the normal checks (permissions, modes, write-once, validation) and must
        reproduce the same value and hash. Anything else raises
        `StateWriteError` with code `log_integrity` or the refused write's code.
        Events keep their recorded times; `clock` is used for writes made after
        the replay.
        """
        init = initial if isinstance(initial, state_model) else state_model.model_validate(initial)
        _verify_chain(events, _genesis_hash(init))
        times = iter([ev.time for ev in events])
        board = cls(state_model, policy, initial, tracer=tracer, clock=lambda: next(times))
        for ev in events:
            new = board._write(ev.author, ev.field, ev.op, ev.value, ev.reason, None)
            if new.hash != ev.hash:
                raise StateWriteError(
                    "log_integrity",
                    f"event {ev.seq} does not reproduce: stored value {ev.value!r}, "
                    f"replayed {new.value!r}",
                )
        board._clock = clock  # later writes get real times
        return board


# ---- tools ----


def blackboard_tools(
    board: Blackboard[Any], author: str, *, readable: Iterable[str] | None = None
) -> list[Tool]:
    """Tools for one agent: `read_state`, plus `set_<field>` or `add_<field>` per writable field.

    Each write tool's argument schema is the field's own type (with its
    constraints and description), so the model is told exactly what a valid
    value looks like. Refused writes come back as tool errors with the board's
    code (`permission_denied`, `invalid_value`, ...). `readable` limits which
    fields `read_state` shows; by default all of them.
    """
    model = board.state_model
    visible = list(model.model_fields) if readable is None else list(readable)
    unknown = [f for f in visible if f not in model.model_fields]
    if unknown:
        raise ValueError(f"readable names unknown fields: {unknown}")

    def read_state(fields: list[str] | None = None) -> str:
        wanted = fields or visible
        hidden = [f for f in wanted if f not in visible]
        if hidden:
            raise ToolError(
                "unknown_field", f"can't read {hidden}; readable fields: {', '.join(visible)}"
            )
        return board.render(wanted)

    read_args = create_model(
        "ReadStateArgs",
        __config__=ConfigDict(extra="forbid"),
        fields=(
            list[str] | None,
            Field(None, description=f"Fields to show (default: all). Choices: {visible}"),
        ),
    )
    tools = [
        Tool(
            read_state,
            read_args,
            name="read_state",
            description="Read the team's shared state (question, plan, evidence, drafts, "
            "verdicts). Returns the version number and the fields as JSON.",
        )
    ]
    for field in board.policy.writable_by(author):
        tools.append(_write_tool(board, author, field))
    return tools


def _write_tool(board: Blackboard[Any], author: str, field: str) -> Tool:
    info = board.state_model.model_fields[field]
    rule = board.policy.rules[field]
    about = info.description or field.replace("_", " ")
    if rule.mode == "append":
        annotation: Any = board.item_type(field)
        arg_desc = f"One item to add to {field}."
        name, verb = f"add_{field}", f"Add one item to the shared {field!r} list ({about})."
    else:
        # A tool never offers null: clearing a draft by accident is a worse failure than
        # not being able to clear it. Code can still set None through `Blackboard.set`.
        base = _strip_none(info.annotation)
        annotation = Annotated[(base, *info.metadata)] if info.metadata else base
        arg_desc = f"New value for {field}."
        name, verb = f"set_{field}", f"Set the shared {field!r} field ({about})."
        if rule.once:
            verb += " It can be set only once."

    def write(value: Any) -> str:
        try:
            if rule.mode == "append":
                event = board.append(author, field, value)
            else:
                event = board.set(author, field, value)
        except StateWriteError as exc:
            raise ToolError(exc.code, str(exc)) from exc
        return f"ok: {field} updated (state version {event.seq})"

    args = create_model(
        f"{''.join(p.capitalize() for p in name.split('_'))}Args",
        __config__=ConfigDict(extra="forbid"),
        value=(annotation, Field(description=arg_desc)),
    )
    return Tool(write, args, name=name, description=verb)


# ---- helpers ----


def _event_hash(prev: str, **body: Any) -> str:
    payload = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256((prev + payload).encode("utf-8")).hexdigest()


def _genesis_hash(initial: BaseModel) -> str:
    # The chain starts from the initial state, so a log replayed against a
    # different starting state (another question) fails at event 1.
    return _event_hash("", initial=initial.model_dump(mode="json"))


def _verify_chain(events: Sequence[StateEvent], genesis: str) -> None:
    prev = genesis
    for i, ev in enumerate(events, start=1):
        if ev.seq != i:
            raise StateWriteError("log_integrity", f"event {i} has seq {ev.seq}")
        if ev.prev_hash != prev:
            what = "the initial state" if i == 1 else f"event {i - 1}"
            raise StateWriteError("log_integrity", f"event {i} does not follow {what}")
        if ev.hash != ev.expected_hash():
            raise StateWriteError("log_integrity", f"event {i} was modified after it was written")
        prev = ev.hash


def _sequence_item_type(annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return args[0]
    if origin is list and len(args) == 1:
        return args[0]
    return None


def _strip_none(annotation: Any) -> Any:
    args = get_args(annotation)
    if get_origin(annotation) in (Union, types.UnionType) and type(None) in args:
        rest = tuple(a for a in args if a is not type(None))
        return rest[0] if len(rest) == 1 else Union[rest]  # noqa: UP007
    return annotation


def _validation_message(exc: ValidationError, field: str) -> str:
    parts = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "state"
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}")
    return f"invalid value for {field!r}: " + "; ".join(parts)
