"""The agent loop's spans, and retries inside it."""

import random

from mas import Budget, BudgetTracker, RetryPolicy, ToolAgent, TransientModelError
from mas.errors import ModelError
from mas.llm import ChatResponse, Pricing, ScriptedChatModel, call
from mas.messages import Message, Usage
from mas.tools import ToolRegistry, tool
from mas.tracing import MemorySink, Tracer, counter_ids, render_tree, summarize


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def agent(model, sink: MemorySink, **kw) -> ToolAgent:
    sleeps: list[float] = []
    a = ToolAgent(
        model,
        name=kw.pop("name", "solver"),
        tools=ToolRegistry([add]),
        tracer=Tracer([sink], id_factory=counter_ids(), **kw.pop("tracer_kw", {})),
        sleep=sleeps.append,
        rng=random.Random(0),
        **kw,
    )
    a.sleeps = sleeps  # type: ignore[attr-defined]
    return a


def by_kind(sink: MemorySink, kind: str):
    return [s for s in sink.spans if s.kind == kind]


def test_a_run_produces_agent_model_and_tool_spans():
    sink = MemorySink()
    model = ScriptedChatModel(
        [
            Message.assistant("", [call("add", "c1", a=2, b=3), call("add", "c2", a="x", b=1)]),
            "5",
        ],
        pricing=Pricing(input_per_mtok=1e6),  # $1 per input token, easy to check
    )
    res = agent(model, sink).run("2+3?")
    assert res.ok
    (ag,) = by_kind(sink, "agent")
    models, tools = by_kind(sink, "model_call"), by_kind(sink, "tool_call")
    assert len(models) == 2 and len(tools) == 2
    assert all(s.parent_id == ag.span_id for s in models + tools)
    assert ag.attributes["stop_reason"] == "final_answer" and ag.status == "ok"
    assert ag.attributes["task"] == "2+3?" and ag.attributes["tools"] == ["add"]
    assert models[0].attributes["tool_calls"][0] == {
        "id": "c1", "name": "add", "arguments": {"a": 2, "b": 3},
    }  # fmt: skip
    assert models[1].attributes["output"] == "5"
    ok, bad = tools
    assert ok.status == "ok" and ok.attributes["output"] == "5"
    assert bad.status == "error" and bad.attributes["error_type"] == "invalid_arguments"
    # Span usage and the result's usage are the same numbers.
    s = summarize(sink.spans)
    assert s.input_tokens == res.usage.input_tokens and s.output_tokens == res.usage.output_tokens
    assert s.cost_usd == res.usage.cost_usd > 0
    assert ag.attributes["usage"]["steps"] == 2


def test_transient_failures_are_retried_and_show_up_as_events():
    sink = MemorySink()
    model = ScriptedChatModel([TransientModelError("429", status=429, retry_after=2.0), "hi"])
    a = agent(model, sink)
    res = a.run("hello")
    assert res.ok and res.answer == "hi"
    assert res.usage.steps == 1 and res.usage.retries == 1
    assert a.sleeps == [2.0]  # Retry-After honoured
    (m,) = by_kind(sink, "model_call")
    assert m.status == "ok"
    assert [e.attributes["status"] for e in m.events] == [429]
    assert summarize(sink.spans).retries == 1


def test_retry_exhaustion_ends_the_run_as_an_error():
    sink = MemorySink()
    model = ScriptedChatModel([TransientModelError("503")] * 3)
    res = agent(model, sink, retry=RetryPolicy(max_attempts=3)).run("x")
    assert res.stop_reason == "error" and "RetryExhausted" in res.detail
    assert res.usage.retries == 2
    (m,) = by_kind(sink, "model_call")
    (ag,) = by_kind(sink, "agent")
    assert m.status == "error" and len(m.events) == 2
    assert ag.status == "error" and ag.attributes["stop_reason"] == "error"


def test_permanent_model_error_is_not_retried():
    sink = MemorySink()
    model = ScriptedChatModel([ModelError("400 bad request"), "never"])
    res = agent(model, sink).run("x")
    assert res.stop_reason == "error" and res.usage.retries == 0 and model.remaining == 1


def test_run_retry_cap_stops_the_run_as_a_budget_stop():
    sink = MemorySink()
    model = ScriptedChatModel([TransientModelError("429")] * 5)
    res = agent(model, sink, retry=RetryPolicy(max_attempts=10)).run(
        "x", Budget(max_steps=5, max_retries=2)
    )
    assert res.stop_reason == "budget" and res.detail == "retries"
    (ag,) = by_kind(sink, "agent")
    (m,) = by_kind(sink, "model_call")
    assert ag.status == "stopped" and m.status == "stopped"


def test_last_allowed_step_can_still_be_retried():
    sink = MemorySink()
    model = ScriptedChatModel([TransientModelError("429"), "done"])
    res = agent(model, sink).run("x", Budget(max_steps=1))
    assert res.ok and res.usage.steps == 1 and res.usage.retries == 1


def test_budget_stop_marks_the_agent_span_stopped():
    sink = MemorySink()
    loop = [Message.assistant("", [call("add", a=1, b=1)])] * 5
    res = agent(ScriptedChatModel(loop), sink).run("x", Budget(max_steps=2))
    assert res.stop_reason == "budget"
    (ag,) = by_kind(sink, "agent")
    assert ag.status == "stopped" and ag.error == "budget: steps"


def test_two_agents_under_one_parent_span_are_attributed_separately():
    sink = MemorySink()
    tracer = Tracer([sink], id_factory=counter_ids())
    root = BudgetTracker(Budget(max_steps=10))
    a = ToolAgent(ScriptedChatModel(["a1"]), name="planner", tracer=tracer)
    b = ToolAgent(ScriptedChatModel(["b1"]), name="critic", tracer=tracer)
    with tracer.span("run", "q1"):
        a.run("plan", root.child(Budget(max_steps=3)))
        b.run("check", root.child(Budget(max_steps=3)))
    s = summarize(sink.spans)
    assert s.traces == 1 and s.orphans == 0
    assert {x.name: x.model_calls for x in s.agents} == {"critic": 1, "planner": 1}
    tree = render_tree(sink.spans).splitlines()
    assert tree[0].startswith("run q1") and tree[1].startswith("  agent planner")
    assert tree[2].startswith("    model_call scripted")


def test_content_capture_off_keeps_structure_but_no_text():
    sink = MemorySink()
    model = ScriptedChatModel([Message.assistant("", [call("add", a=1, b=2)]), "secret 3"])
    agent(model, sink, tracer_kw={"capture_content": False}).run("private question")
    (ag,) = by_kind(sink, "agent")
    assert ag.attributes["task"] is None and ag.attributes["answer"] is None
    for s in sink.spans:
        for key in ("output", "arguments"):
            assert s.attributes.get(key) is None
    assert by_kind(sink, "tool_call")[0].attributes["ok"] is True


def test_default_agent_traces_nowhere_and_still_works():
    res = ToolAgent(ScriptedChatModel(["ok"])).run("x")
    assert res.ok


def test_usage_on_a_response_with_explicit_counts_is_traced():
    sink = MemorySink()
    resp = ChatResponse(
        message=Message.assistant("hi"),
        usage=Usage(input_tokens=1234, output_tokens=56, cost_usd=0.002),
        finish_reason="stop",
    )
    agent(ScriptedChatModel([resp]), sink).run("x")
    (m,) = by_kind(sink, "model_call")
    assert m.usage.input_tokens == 1234 and m.attributes["finish_reason"] == "stop"
