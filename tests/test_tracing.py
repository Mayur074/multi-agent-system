import json
import logging
import math

import pytest
from pydantic import BaseModel

from mas.errors import BudgetExceeded
from mas.messages import Usage
from mas.tracing import (
    JsonlSink,
    MemorySink,
    Span,
    TraceFormatError,
    Tracer,
    counter_ids,
    current_span,
    percentile,
    read_trace,
    render_summary,
    render_tree,
    summarize,
)
from mas.tracing.cli import main as cli


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def tick(self, s: float) -> None:
        self.t += s


def make_tracer(*sinks, **kw) -> tuple[Tracer, Clock]:
    clock = Clock()
    return (
        Tracer(sinks, wall_clock=clock, perf_clock=clock, id_factory=counter_ids(), **kw),
        clock,
    )


def test_nested_spans_link_parents_and_share_the_trace_id():
    sink = MemorySink()
    tr, clock = make_tracer(sink)
    with tr.span("run", "r") as run:
        assert current_span() is run
        with tr.span("agent", "a") as agent:
            clock.tick(0.5)
            with tr.span("model_call", "m"):
                clock.tick(0.25)
        assert current_span() is run
    assert current_span() is None
    m, a, r = sink.spans  # written in end order: children first
    assert (m.name, a.name, r.name) == ("m", "a", "r")
    assert r.parent_id is None and a.parent_id == r.span_id and m.parent_id == a.span_id
    assert {s.trace_id for s in sink.spans} == {run.trace_id}
    assert agent.trace_id == run.trace_id
    assert (m.duration_s, a.duration_s) == (0.25, 0.75)


def test_sibling_roots_get_separate_traces():
    sink = MemorySink()
    tr, _ = make_tracer(sink)
    with tr.span("agent", "a"):
        pass
    with tr.span("agent", "b"):
        pass
    assert sink.spans[0].trace_id != sink.spans[1].trace_id


def test_exceptions_mark_error_and_budget_stops_mark_stopped():
    sink = MemorySink()
    tr, _ = make_tracer(sink)
    with pytest.raises(ValueError, match="boom"), tr.span("custom", "bad"):
        raise ValueError("boom")
    with pytest.raises(BudgetExceeded), tr.span("custom", "budget"):
        raise BudgetExceeded("tokens", 10, 12)
    bad, budget = sink.spans
    assert bad.status == "error" and bad.error == "ValueError: boom"
    assert budget.status == "stopped" and "tokens" in budget.error
    assert current_span() is None  # context restored even on error


def test_explicit_status_sticks_unless_an_exception_escapes():
    sink = MemorySink()
    tr, _ = make_tracer(sink)
    with tr.span("tool_call", "t") as s:
        s.set_status("error", "invalid_arguments")

    def late_failure() -> None:
        with tr.span("tool_call", "u") as span:
            span.set_status("ok")
            raise RuntimeError("late")

    with pytest.raises(RuntimeError, match="late"):
        late_failure()
    assert sink.spans[0].status == "error" and sink.spans[0].error == "invalid_arguments"
    assert sink.spans[1].status == "error" and "late" in sink.spans[1].error


def test_usage_accumulates_and_events_have_offsets():
    sink = MemorySink()
    tr, clock = make_tracer(sink)
    with tr.span("model_call", "m") as s:
        s.add_usage(Usage(input_tokens=10, output_tokens=2, cost_usd=0.01))
        clock.tick(1.5)
        s.event("retry", attempt=1)
        s.add_usage(Usage(input_tokens=5, output_tokens=1, cost_usd=0.02))
    span = sink.spans[0]
    assert span.usage.input_tokens == 15 and span.usage.output_tokens == 3
    assert math.isclose(span.usage.cost_usd, 0.03)
    assert span.events[0].name == "retry" and span.events[0].offset_s == 1.5


def test_attributes_are_made_json_safe():
    class Point(BaseModel):
        x: int

    sink = MemorySink()
    tr, _ = make_tracer(sink)
    with tr.span("custom", "x", p=Point(x=1), t=(1, 2), s={"b", "a"}, nan=float("nan"), obj=object):
        pass
    attrs = sink.spans[0].attributes
    assert attrs["p"] == {"x": 1} and attrs["t"] == [1, 2] and attrs["s"] == ["a", "b"]
    assert attrs["nan"] == "nan" and attrs["obj"].startswith("<class")
    json.loads(sink.spans[0].to_json())  # strict JSON, no NaN


def test_content_capture_truncates_or_drops():
    tr, _ = make_tracer(max_content_chars=5)
    assert tr.content("abcdefgh") == "abcde... [3 chars truncated]"
    assert tr.content("abc") == "abc"
    assert tr.content({"k": 1}) == {"k": 1}
    off, _ = make_tracer(capture_content=False)
    assert off.content("secret") is None
    with pytest.raises(ValueError, match="max_content_chars"):
        Tracer(max_content_chars=0)


def test_a_failing_sink_never_breaks_the_run(caplog):
    class Broken:
        def write(self, span: Span) -> None:
            raise OSError("disk full")

        def close(self) -> None:
            raise OSError("still full")

    good = MemorySink()
    tr, _ = make_tracer(Broken(), good)
    with caplog.at_level(logging.ERROR), tr.span("custom", "x"):
        pass
    assert tr.dropped == 1 and len(good.spans) == 1
    tr.close()  # also logged, not raised
    assert "disk full" in caplog.text


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "nested" / "run.jsonl"
    with Tracer([JsonlSink(path)], id_factory=counter_ids()) as tr, tr.span("agent", "a") as s:
        s.add_usage(Usage(input_tokens=3, output_tokens=4))
        with tr.span("tool_call", "t", arguments={"q": "x"}):
            pass
    spans = read_trace(path)
    assert [s.name for s in spans] == ["t", "a"]
    assert spans[0].attributes == {"arguments": {"q": "x"}}
    assert spans[1].usage.output_tokens == 4
    tr.close()  # closing twice is fine


def test_jsonl_sink_appends_across_runs(tmp_path):
    path = tmp_path / "t.jsonl"
    for name in ("first", "second"):
        with Tracer([JsonlSink(path)]) as tr, tr.span("agent", name):
            pass
    assert [s.name for s in read_trace(path)] == ["first", "second"]


def _span(span_id: str, parent: str | None = None, **kw) -> Span:
    base = {
        "trace_id": "t1",
        "span_id": span_id,
        "parent_id": parent,
        "kind": "custom",
        "name": span_id,
        "start_time": 0.0,
        "duration_s": 0.1,
    }
    return Span(**(base | kw))


def test_truncated_last_line_is_skipped_but_corruption_elsewhere_raises(tmp_path, caplog):
    good = _span("a").to_json()
    tail = tmp_path / "tail.jsonl"
    tail.write_text(good + "\n" + good[:20] + "\n\n")
    with caplog.at_level(logging.WARNING):
        assert len(read_trace(tail)) == 1
    assert "incomplete last line" in caplog.text
    middle = tmp_path / "middle.jsonl"
    middle.write_text(good + "\n{not json}\n" + good + "\n")
    with pytest.raises(TraceFormatError, match=r"middle.jsonl:2"):
        read_trace(middle)
    wrong_shape = tmp_path / "shape.jsonl"
    wrong_shape.write_text('{"kind": "nope"}\n' + good + "\n")
    with pytest.raises(TraceFormatError, match=":1"):
        read_trace(wrong_shape)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert read_trace(empty) == []


def test_percentile_nearest_rank():
    assert percentile([], 95) == 0.0
    assert percentile([3.0], 50) == 3.0
    vals = [float(i) for i in range(1, 101)]
    assert percentile(vals, 50) == 50.0 and percentile(vals, 95) == 95.0
    assert percentile(vals, 0) == 1.0 and percentile(vals, 100) == 100.0
    with pytest.raises(ValueError, match="q must be"):
        percentile(vals, 101)


def _demo_spans() -> list[Span]:
    u = Usage(input_tokens=100, output_tokens=10, cost_usd=0.5)
    retry = {"name": "retry", "offset_s": 0.1}
    return [
        _span("m1", "a1", kind="model_call", name="gpt", usage=u, events=[retry, retry]),
        _span("t1", "a1", kind="tool_call", name="search", duration_s=0.2),
        _span("t2", "a1", kind="tool_call", name="search", status="error",
              attributes={"error_type": "invalid_arguments"}),
        _span("m2", "a1", kind="model_call", name="gpt", usage=u, duration_s=0.3),
        _span("a1", "r", kind="agent", name="researcher",
              attributes={"stop_reason": "final_answer"}),
        _span("m3", "a2", kind="model_call", name="gpt", status="error", duration_s=0.5),
        _span("a2", "r", kind="agent", name="critic", status="error",
              attributes={"stop_reason": "error"}),
        _span("r", kind="run", name="q1", duration_s=2.0),
    ]  # fmt: skip


def test_summary_totals_and_per_agent_and_tool_rows():
    s = summarize(_demo_spans())
    assert (s.traces, s.spans, s.orphans, s.wall_s) == (1, 8, 0, 2.0)
    assert (s.model_calls, s.model_errors, s.retries) == (3, 1, 2)
    assert (s.input_tokens, s.output_tokens, s.cost_usd) == (200, 20, 1.0)
    assert (s.tool_calls, s.tool_errors) == (2, 1)
    assert s.model_p50_s == 0.3 and s.model_p95_s == 0.5
    agents = {a.name: a for a in s.agents}
    assert agents["researcher"].model_calls == 2 and agents["researcher"].retries == 2
    assert agents["researcher"].tool_errors == 1
    assert agents["researcher"].stop_reasons == {"final_answer": 1}
    assert agents["critic"].stop_reasons == {"error": 1} and agents["critic"].cost_usd == 0
    (search,) = s.tools
    assert search.calls == 2 and search.error_types == {"invalid_arguments": 1}
    assert math.isclose(search.mean_s, 0.15) and search.p95_s == 0.2
    text = render_summary(s)
    assert "retries 2" in text and "researcher" in text and "invalid_arguments=1" in text


def test_summary_of_nothing():
    s = summarize([])
    assert s.spans == 0 and s.model_p95_s == 0.0 and s.agents == ()
    assert "traces 0" in render_summary(s)


def test_crash_leaves_orphans_that_are_counted_and_shown():
    spans = [
        _span("m1", "a1", kind="model_call", name="gpt"),  # the agent span never ended
        _span("x", kind="custom", name="other"),
    ]
    s = summarize(spans)
    assert s.orphans == 1
    assert {a.name for a in s.agents} == {"(none)"}
    assert "(orphan)" in render_tree(spans)


def test_tree_is_indented_in_start_order_and_filters_by_trace():
    spans = [
        _span("b", "r", name="second", start_time=2.0),
        _span("a", "r", name="first", start_time=1.0, status="error", error="boom"),
        _span("r", kind="run", name="root"),
        _span("z", name="elsewhere", trace_id="t2"),
    ]
    lines = render_tree(spans, "t1").splitlines()
    assert lines[0].startswith("run root")
    assert lines[1].startswith("  custom first") and "[error: boom]" in lines[1]
    assert lines[2].startswith("  custom second")
    assert render_tree(spans, "missing") == ""


def test_tree_survives_a_parent_cycle():
    spans = [_span("a", "b"), _span("b", "a")]
    # Both have a parent present, so neither is a root. They are still printed, once.
    out = render_tree(spans)
    assert out.startswith("(unreachable from any root: a)")
    assert out.count("custom a") == 1 and out.count("custom b") == 1


def test_cli_summary_tree_and_errors(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    path.write_text("".join(s.to_json() + "\n" for s in _demo_spans()))
    assert cli(["summary", str(path)]) == 0
    assert "model calls 3" in capsys.readouterr().out
    assert cli(["summary", str(path), str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["spans"] == 16
    assert cli(["tree", str(path)]) == 0
    assert capsys.readouterr().out.startswith("run q1")
    assert cli(["tree", str(path), "--trace", "nope"]) == 2
    assert cli(["summary", str(tmp_path / "missing.jsonl")]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("garbage\n" + _span("a").to_json() + "\n")
    assert cli(["tree", str(bad)]) == 2
    assert "not a valid span" in capsys.readouterr().err
