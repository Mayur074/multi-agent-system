"""Loop detection (alone and inside the agent loop) and role output contracts."""

import pytest
from pydantic import ValidationError

from mas import Budget, Message, ToolAgent
from mas.errors import GuardrailTripped
from mas.guardrails import REPEAT_NOTE, LoopDetector, LoopPolicy, missing_outputs
from mas.llm import ScriptedChatModel, call
from mas.messages import ToolCall
from mas.team import Evidence, new_board
from mas.tools import ToolRegistry, tool
from mas.tools.base import ToolResult
from mas.tracing import Tracer
from mas.tracing.spans import MemorySink


def result(content="3 hits", ok=True, call_id="c1", name="search"):
    return ToolResult(call_id=call_id, name=name, ok=ok, content=content)


def tc(name="search", call_id="c1", **arguments):
    return ToolCall(id=call_id, name=name, arguments=arguments)


# ---- policy and detector ----


def test_policy_validation():
    with pytest.raises(ValidationError):
        LoopPolicy(warn_after=4, stop_after=3)
    with pytest.raises(ValidationError):
        LoopPolicy(warn_after=1)
    LoopPolicy(warn_after=2, stop_after=2)


def test_warns_then_stops_on_the_same_outcome():
    d = LoopDetector()
    assert d.observe(tc(query="x"), result()).content == "3 hits"
    assert d.observe(tc(query="x"), result()).content == "3 hits" + REPEAT_NOTE
    with pytest.raises(GuardrailTripped) as exc:
        d.observe(tc(query="x"), result())
    assert exc.value.rule == "loop"
    assert "search called 3 times" in exc.value.detail


def test_a_new_result_is_not_a_repeat():
    # read_state after someone else wrote: same call, new information.
    d = LoopDetector()
    for version in range(5):
        r = d.observe(tc("read_state"), result(f"version {version}", name="read_state"))
        assert REPEAT_NOTE not in r.content
    assert d.max_repeats == 1


def test_argument_order_and_call_ids_do_not_matter_but_values_do():
    d = LoopDetector(LoopPolicy(warn_after=2, stop_after=2))
    d.observe(tc(call_id="a", query="x", k=3), result())
    d.observe(tc(call_id="b", query="y", k=3), result())
    d.observe(tc(call_id="c", query="x", k=4), result())
    with pytest.raises(GuardrailTripped):
        d.observe(tc(call_id="d", k=3, query="x"), result())


def test_failed_calls_and_unparseable_arguments_are_counted():
    d = LoopDetector(LoopPolicy(warn_after=2, stop_after=2))
    broken = ToolCall(id="c", name="search", arguments={}, arguments_error="Expecting value")
    err = result("Error: could not parse", ok=False)
    d.observe(broken, err)
    d.observe(tc(), err)  # parsed {} is not the same as a parse failure
    with pytest.raises(GuardrailTripped):
        d.observe(broken, err)


def test_ok_and_error_outcomes_with_the_same_text_differ():
    d = LoopDetector(LoopPolicy(warn_after=2, stop_after=2))
    d.observe(tc(), result("x", ok=True))
    d.observe(tc(), result("x", ok=False))
    assert d.max_repeats == 1


# ---- inside the agent ----


@tool
def search(query: str) -> str:
    """Search the passages.

    Args:
        query: words to look for
    """
    return "no passages match"


def looping_model(n=4):
    return ScriptedChatModel(
        [Message.assistant("", [call("search", query="who built it")]) for _ in range(n)]
        + ["gave up"]
    )


def test_agent_stops_with_guardrail_and_keeps_the_tripping_result():
    sink = MemorySink()
    agent = ToolAgent(
        looping_model(),
        tools=ToolRegistry([search]),
        loop_policy=LoopPolicy(),
        tracer=Tracer([sink]),
    )
    r = agent.run("Who built it?", Budget(max_steps=10))
    assert r.stop_reason == "guardrail"
    assert r.detail.startswith("loop: search called 3 times")
    assert r.answer is None
    assert len(r.tool_results) == 3
    assert REPEAT_NOTE in r.tool_results[1].content
    assert r.messages[-1].role == "tool"
    span = next(s for s in sink.spans if s.kind == "agent")
    assert (span.status, span.attributes["stop_reason"]) == ("stopped", "guardrail")


def test_agent_without_a_policy_keeps_looping_until_the_budget():
    agent = ToolAgent(looping_model(), tools=ToolRegistry([search]))
    r = agent.run("Who built it?", Budget(max_steps=3))
    assert (r.stop_reason, r.detail) == ("budget", "steps")
    assert all(REPEAT_NOTE not in t.content for t in r.tool_results)


def test_the_note_can_unstick_the_model():
    model = ScriptedChatModel(
        [
            Message.assistant("", [call("search", query="q")]),
            Message.assistant("", [call("search", query="q")]),
            lambda messages, tools: "noted" if REPEAT_NOTE in messages[-1].content else "??",
        ]
    )
    r = ToolAgent(model, tools=ToolRegistry([search]), loop_policy=LoopPolicy()).run("q")
    assert (r.stop_reason, r.answer) == ("final_answer", "noted")


# ---- output contracts ----


def test_missing_outputs_reads_the_event_log():
    board = new_board("Q?")
    ev = Evidence(source="p1", quote="It was built in 1874.")
    assert missing_outputs("researcher", ("evidence", "draft_answer"), board.events) == [
        "evidence",
        "draft_answer",
    ]
    board.append("researcher", "evidence", ev)
    assert missing_outputs("researcher", ("evidence", "draft_answer"), board.events) == []
    # only writes after `since` count, and only the author's own
    assert missing_outputs("researcher", ("evidence",), board.events, since=1) == ["evidence"]
    board.append("coder", "evidence", ev)
    assert missing_outputs("researcher", ("evidence",), board.events, since=1) == ["evidence"]
    assert missing_outputs("coder", ("evidence",), board.events, since=1) == []


def test_no_contract_means_nothing_is_missing():
    assert missing_outputs("planner", (), new_board("Q?").events) == []
