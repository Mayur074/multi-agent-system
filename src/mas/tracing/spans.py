"""Spans: timed, nested records of runs, agent turns, model calls and tool calls.

The model is a cut-down OpenTelemetry: a span has a trace id, its own id, its
parent's id, a kind, a name, a start time, a duration, a status, free-form
attributes, optional token usage and a list of timestamped events (retries are
events on their model call). Parents are found through a context variable, so
code that opens a span doesn't need to be handed its parent, and nesting works
across agents that call other agents.

A span is written to the sinks when it *ends*, so children are written before
their parents. A crash leaves the children of unfinished spans in the file with
a parent id that never appears; the summary reports those as orphans rather
than dropping them, because a run that died is exactly the one worth reading.

Tracing must never break a run: a sink that raises is logged and counted in
`Tracer.dropped`, and the run carries on.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar, Token
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat

from mas.errors import AgentStop
from mas.messages import Usage

logger = logging.getLogger(__name__)

SpanKind = Literal["run", "agent", "model_call", "tool_call", "custom"]
SpanStatus = Literal["ok", "error", "stopped"]


class SpanEvent(BaseModel):
    """Something that happened inside a span, e.g. a retried attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    offset_s: NonNegativeFloat = Field(description="seconds after the span started")
    attributes: dict[str, Any] = Field(default_factory=dict)


class Span(BaseModel):
    """One finished span, as written to a trace file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str
    span_id: str
    parent_id: str | None = None
    kind: SpanKind
    name: str
    start_time: float = Field(description="Unix time the span started")
    duration_s: NonNegativeFloat
    status: SpanStatus = "ok"
    error: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    usage: Usage | None = None
    events: tuple[SpanEvent, ...] = ()

    def to_json(self) -> str:
        """One JSON line, without NaN or Infinity (which JSON doesn't allow)."""
        return json.dumps(self.model_dump(mode="json"), allow_nan=False, separators=(",", ":"))


class SpanSink(Protocol):
    """Where finished spans go."""

    def write(self, span: Span) -> None: ...

    def close(self) -> None: ...


class MemorySink:
    """Keeps spans in a list. For tests and for summarising a run in-process."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def write(self, span: Span) -> None:
        """Append the span."""
        self.spans.append(span)

    def close(self) -> None:
        """Nothing to release."""


class JsonlSink:
    """Appends one JSON line per span and flushes, so a crash loses at most one line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, span: Span) -> None:
        """Write and flush one line."""
        line = span.to_json() + "\n"
        with self._lock:
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        """Close the file. Safe to call twice."""
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


_current: ContextVar[ActiveSpan | None] = ContextVar("mas_current_span", default=None)


def current_span() -> ActiveSpan | None:
    """The innermost open span in this context, if any."""
    return _current.get()


class ActiveSpan:
    """A span that is still open. Code inside it adds attributes, usage and events."""

    def __init__(
        self,
        tracer: Tracer,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str | None,
        kind: SpanKind,
        name: str,
        attributes: dict[str, Any],
    ) -> None:
        self.tracer = tracer
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_id = parent_id
        self.kind = kind
        self.name = name
        self.attributes = attributes
        self.usage: Usage | None = None
        self.events: list[SpanEvent] = []
        self.status: SpanStatus = "ok"
        self.error: str | None = None
        self._status_set = False
        self.start_time = tracer._wall()
        self._t0 = tracer._perf()

    def set(self, **attributes: Any) -> None:
        """Add or overwrite attributes."""
        self.attributes.update(attributes)

    def add_usage(self, usage: Usage) -> None:
        """Add tokens and cost spent inside this span."""
        self.usage = usage if self.usage is None else self.usage + usage

    def event(self, name: str, **attributes: Any) -> None:
        """Record a timestamped event."""
        offset = max(0.0, self.tracer._perf() - self._t0)
        self.events.append(SpanEvent(name=name, offset_s=offset, attributes=attributes))

    def set_status(self, status: SpanStatus, error: str | None = None) -> None:
        """Set the outcome explicitly, e.g. when an error was handled inside the span.

        An exception escaping the span still overrides this.
        """
        self.status = status
        self.error = error
        self._status_set = True

    def _finish(self, exc: BaseException | None) -> Span:
        if exc is not None:
            self.status = "stopped" if isinstance(exc, AgentStop) else "error"
            self.error = f"{type(exc).__name__}: {exc}"
        return Span(
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_id=self.parent_id,
            kind=self.kind,
            name=self.name,
            start_time=self.start_time,
            duration_s=max(0.0, self.tracer._perf() - self._t0),
            status=self.status,
            error=self.error,
            attributes=_jsonable(self.attributes),
            usage=self.usage,
            events=tuple(
                e.model_copy(update={"attributes": _jsonable(e.attributes)}) for e in self.events
            ),
        )


class _SpanContext:
    def __init__(
        self, tracer: Tracer, kind: SpanKind, name: str, attributes: dict[str, Any]
    ) -> None:
        self._tracer = tracer
        self._kind = kind
        self._name = name
        self._attributes = attributes
        self._span: ActiveSpan | None = None
        self._token: Token[ActiveSpan | None] | None = None

    def __enter__(self) -> ActiveSpan:
        parent = _current.get()
        t = self._tracer
        self._span = ActiveSpan(
            t,
            trace_id=parent.trace_id if parent is not None else t._new_id(),
            span_id=t._new_id(),
            parent_id=parent.span_id if parent is not None else None,
            kind=self._kind,
            name=self._name,
            attributes=dict(self._attributes),
        )
        self._token = _current.set(self._span)
        return self._span

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._span is None or self._token is None:
            raise RuntimeError("span exited without being entered")
        _current.reset(self._token)
        self._tracer._emit(self._span._finish(exc))


class Tracer:
    """Opens spans and sends finished ones to its sinks.

    `capture_content` controls whether prompts, outputs and tool arguments are
    recorded (turn it off for sensitive data); `max_content_chars` truncates
    what is recorded. Clocks and the id factory are injectable so tests get
    deterministic traces.
    """

    def __init__(
        self,
        sinks: Sequence[SpanSink] = (),
        *,
        capture_content: bool = True,
        max_content_chars: int = 2000,
        wall_clock: Callable[[], float] = time.time,
        perf_clock: Callable[[], float] = time.perf_counter,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        if max_content_chars < 1:
            raise ValueError("max_content_chars must be positive")
        self.sinks = list(sinks)
        self.capture_content = capture_content
        self.max_content_chars = max_content_chars
        self.dropped = 0
        self._wall = wall_clock
        self._perf = perf_clock
        self._new_id = id_factory or (lambda: uuid.uuid4().hex[:16])

    def span(self, kind: SpanKind, name: str, **attributes: Any) -> _SpanContext:
        """Context manager for a new span, child of the current one if there is one."""
        return _SpanContext(self, kind, name, attributes)

    def content(self, value: Any) -> Any:
        """`value` for recording: None when content capture is off, long strings truncated."""
        if not self.capture_content:
            return None
        if isinstance(value, str) and len(value) > self.max_content_chars:
            cut = len(value) - self.max_content_chars
            return value[: self.max_content_chars] + f"... [{cut} chars truncated]"
        return value

    def close(self) -> None:
        """Close every sink."""
        for sink in self.sinks:
            try:
                sink.close()
            except Exception:
                logger.exception("closing trace sink %r failed", sink)

    def __enter__(self) -> Tracer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _emit(self, span: Span) -> None:
        for sink in self.sinks:
            try:
                sink.write(span)
            except Exception:
                self.dropped += 1
                logger.exception("trace sink %r failed; span %s dropped", sink, span.span_id)


def counter_ids(prefix: str = "s") -> Callable[[], str]:
    """Deterministic ids `s1`, `s2`, ... for tests and golden files."""
    counter = itertools.count(1)
    return lambda: f"{prefix}{next(counter)}"


def _jsonable(value: Any) -> Any:
    """Make attributes safe to write as strict JSON.

    Pydantic models are dumped, tuples and sets become lists, NaN and infinities
    become strings, anything else unknown becomes its `str()`.
    """
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [_jsonable(v) for v in items]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
