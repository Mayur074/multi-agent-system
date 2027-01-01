"""Reading trace files and turning spans into totals, per-agent and per-tool tables, and a tree."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mas.errors import MASError
from mas.tracing.spans import Span

logger = logging.getLogger(__name__)


class TraceFormatError(MASError):
    """A trace file has a line that isn't a valid span."""


def read_trace(path: str | Path) -> list[Span]:
    """Load every span from a JSONL trace file.

    Blank lines are skipped. An invalid *last* line is skipped with a warning,
    because that is what a process killed mid-write leaves behind; an invalid
    line anywhere else raises `TraceFormatError` with its line number.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    spans: list[Span] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            spans.append(Span.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            if i == last:
                logger.warning("%s:%d: skipping incomplete last line", path, i + 1)
                continue
            raise TraceFormatError(f"{path}:{i + 1}: not a valid span: {exc}") from exc
    return spans


class ToolStats(BaseModel):
    """Calls, failures and latency of one tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    calls: int
    errors: int
    error_types: dict[str, int] = Field(default_factory=dict)
    mean_s: float
    p95_s: float


class AgentStats(BaseModel):
    """What one named agent did, summed over all its runs in the trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    runs: int
    model_calls: int
    tool_calls: int
    tool_errors: int
    retries: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    stop_reasons: dict[str, int] = Field(default_factory=dict)


class TraceSummary(BaseModel):
    """Totals over every span in one or more traces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    traces: int
    spans: int
    orphans: int = Field(description="spans whose parent never finished (a crash or a kill)")
    wall_s: float = Field(description="sum of root span durations")
    model_calls: int
    model_errors: int
    retries: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model_p50_s: float
    model_p95_s: float
    tool_calls: int
    tool_errors: int
    state_writes: int = Field(0, description="accepted blackboard writes")
    state_rejections: dict[str, int] = Field(
        default_factory=dict, description="refused blackboard writes by code"
    )
    messages: int = Field(0, description="messages delivered on the bus")
    message_rejections: dict[str, int] = Field(
        default_factory=dict, description="refused bus messages by code"
    )
    agents: tuple[AgentStats, ...]
    tools: tuple[ToolStats, ...]


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 100]); 0.0 for no values."""
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(spans: Iterable[Span]) -> TraceSummary:
    """Aggregate spans.

    Tokens and cost come from model-call spans only, so nothing is counted twice.
    """
    spans = list(spans)
    by_id = {s.span_id: s for s in spans}
    orphans = [s for s in spans if s.parent_id is not None and s.parent_id not in by_id]

    def owner(span: Span) -> str:
        """Name of the nearest enclosing agent span, or "(none)"."""
        seen: set[str] = set()
        cur: Span | None = span
        while cur is not None and cur.span_id not in seen:
            seen.add(cur.span_id)
            if cur.kind == "agent":
                return cur.name
            cur = by_id.get(cur.parent_id) if cur.parent_id else None
        return "(none)"

    agent_rows: dict[str, Counter[str]] = defaultdict(Counter)
    agent_cost: dict[str, float] = defaultdict(float)
    agent_stops: dict[str, Counter[str]] = defaultdict(Counter)
    tool_durations: dict[str, list[float]] = defaultdict(list)
    tool_errors: dict[str, Counter[str]] = defaultdict(Counter)
    model_durations: list[float] = []
    totals: Counter[str] = Counter()
    cost = 0.0

    refused: dict[str, Counter[str]] = {
        "state_write_rejected": Counter(),
        "message_rejected": Counter(),
    }
    for s in spans:
        for e in s.events:
            if e.name == "state_write":
                totals["state_writes"] += 1
            elif e.name == "message":
                totals["messages"] += 1
            elif e.name in refused:
                refused[e.name][str(e.attributes.get("code", "unknown"))] += 1
        if s.kind == "agent":
            agent_rows[s.name]["runs"] += 1
            agent_stops[s.name][str(s.attributes.get("stop_reason", s.status))] += 1
        elif s.kind == "model_call":
            who = owner(s)
            retries = sum(1 for e in s.events if e.name == "retry")
            model_durations.append(s.duration_s)
            totals["model_calls"] += 1
            totals["retries"] += retries
            agent_rows[who]["model_calls"] += 1
            agent_rows[who]["retries"] += retries
            if s.status != "ok":
                totals["model_errors"] += 1
            if s.usage is not None:
                totals["input_tokens"] += s.usage.input_tokens
                totals["output_tokens"] += s.usage.output_tokens
                agent_rows[who]["input_tokens"] += s.usage.input_tokens
                agent_rows[who]["output_tokens"] += s.usage.output_tokens
                agent_cost[who] += s.usage.cost_usd
                cost += s.usage.cost_usd
        elif s.kind == "tool_call":
            who = owner(s)
            tool_durations[s.name].append(s.duration_s)
            totals["tool_calls"] += 1
            agent_rows[who]["tool_calls"] += 1
            if s.status != "ok":
                kind = str(s.attributes.get("error_type") or s.status)
                tool_errors[s.name][kind] += 1
                totals["tool_errors"] += 1
                agent_rows[who]["tool_errors"] += 1

    agents = tuple(
        AgentStats(
            name=name,
            runs=row["runs"],
            model_calls=row["model_calls"],
            tool_calls=row["tool_calls"],
            tool_errors=row["tool_errors"],
            retries=row["retries"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cost_usd=agent_cost[name],
            stop_reasons=dict(sorted(agent_stops[name].items())),
        )
        for name, row in sorted(agent_rows.items())
    )
    tools = tuple(
        ToolStats(
            name=name,
            calls=len(durs),
            errors=sum(tool_errors[name].values()),
            error_types=dict(sorted(tool_errors[name].items())),
            mean_s=sum(durs) / len(durs),
            p95_s=percentile(durs, 95),
        )
        for name, durs in sorted(tool_durations.items())
    )
    roots = [s for s in spans if s.parent_id is None]
    return TraceSummary(
        traces=len({s.trace_id for s in spans}),
        spans=len(spans),
        orphans=len(orphans),
        wall_s=sum(s.duration_s for s in roots),
        model_calls=totals["model_calls"],
        model_errors=totals["model_errors"],
        retries=totals["retries"],
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        cost_usd=cost,
        model_p50_s=percentile(model_durations, 50),
        model_p95_s=percentile(model_durations, 95),
        tool_calls=totals["tool_calls"],
        tool_errors=totals["tool_errors"],
        state_writes=totals["state_writes"],
        state_rejections=dict(sorted(refused["state_write_rejected"].items())),
        messages=totals["messages"],
        message_rejections=dict(sorted(refused["message_rejected"].items())),
        agents=agents,
        tools=tools,
    )


def render_summary(summary: TraceSummary) -> str:
    """A plain-text report for the terminal."""
    s = summary
    out = [
        f"traces {s.traces}  spans {s.spans}  orphans {s.orphans}  wall {s.wall_s:.3f}s",
        f"model calls {s.model_calls}  errors {s.model_errors}  retries {s.retries}  "
        f"latency p50 {s.model_p50_s:.3f}s p95 {s.model_p95_s:.3f}s",
        f"tokens in {s.input_tokens}  out {s.output_tokens}  cost ${s.cost_usd:.6f}",
        f"tool calls {s.tool_calls}  errors {s.tool_errors}",
    ]
    if s.state_writes or s.state_rejections or s.messages or s.message_rejections:
        out.append(
            f"state writes {s.state_writes}  refused {_counts(s.state_rejections)}  "
            f"messages {s.messages}  refused {_counts(s.message_rejections)}"
        )
    if s.agents:
        out += ["", _table(
            ["agent", "runs", "model", "tools", "tool_err", "retries", "tok_in", "tok_out",
             "cost_usd", "stops"],
            [[a.name, a.runs, a.model_calls, a.tool_calls, a.tool_errors, a.retries,
              a.input_tokens, a.output_tokens, f"{a.cost_usd:.6f}",
              ",".join(f"{k}={v}" for k, v in a.stop_reasons.items()) or "-"]
             for a in s.agents],
        )]  # fmt: skip
    if s.tools:
        out += ["", _table(
            ["tool", "calls", "errors", "mean_s", "p95_s", "error_types"],
            [[t.name, t.calls, t.errors, f"{t.mean_s:.4f}", f"{t.p95_s:.4f}",
              ",".join(f"{k}={v}" for k, v in t.error_types.items()) or "-"]
             for t in s.tools],
        )]  # fmt: skip
    return "\n".join(out)


def render_tree(spans: Iterable[Span], trace_id: str | None = None) -> str:
    """Indented span tree per trace, children in start order. Orphans are shown as roots."""
    spans = [s for s in spans if trace_id is None or s.trace_id == trace_id]
    by_id = {s.span_id: s for s in spans}
    children: dict[str | None, list[Span]] = defaultdict(list)
    for s in spans:
        parent = s.parent_id if s.parent_id in by_id else None
        children[parent].append(s)
    for group in children.values():
        group.sort(key=lambda s: (s.start_time, s.span_id))

    lines: list[str] = []

    def walk(span: Span, depth: int, seen: set[str]) -> None:
        if span.span_id in seen:  # a corrupt file could contain a cycle
            return
        seen.add(span.span_id)
        bits = [f"{'  ' * depth}{span.kind} {span.name}", f"{span.duration_s * 1000:.1f}ms"]
        if span.usage is not None:
            bits.append(f"tok {span.usage.input_tokens}/{span.usage.output_tokens}")
        retries = sum(1 for e in span.events if e.name == "retry")
        if retries:
            bits.append(f"retries {retries}")
        if span.status != "ok":
            bits.append(f"[{span.status}: {span.error or span.attributes.get('error_type', '')}]")
        if span.parent_id is not None and span.parent_id not in by_id:
            bits.append("(orphan)")
        lines.append("  ".join(bits))
        for child in children.get(span.span_id, []):
            walk(child, depth + 1, seen)

    seen: set[str] = set()
    for root in children.get(None, []):
        walk(root, 0, seen)
    # Spans no root reaches (only possible with a parent cycle in a corrupt file)
    # are still printed, so nothing in the file is hidden.
    for span in sorted(spans, key=lambda s: (s.start_time, s.span_id)):
        if span.span_id not in seen:
            lines.append(f"(unreachable from any root: {span.span_id})")
            walk(span, 1, seen)
    return "\n".join(lines)


def _counts(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    if not total:
        return "0"
    return f"{total} (" + ", ".join(f"{k}={v}" for k, v in counts.items()) + ")"


def _table(header: list[str], rows: list[list[object]]) -> str:
    cells = [header, *[[str(c) for c in r] for r in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    lines = ("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells)
    return "\n".join(line.rstrip() for line in lines)
