import pytest

from mas import Budget, BudgetTracker, ToolAgent
from mas.errors import BudgetExceeded, ModelError
from mas.llm import ChatParams, ChatResponse, ScriptedChatModel, call
from mas.messages import Message, Usage
from mas.tools import ToolRegistry, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def lookup(key: str) -> str:
    """Look up a fact by key."""
    return {"capital_fr": "Paris"}.get(key, "not found")


def tools() -> ToolRegistry:
    return ToolRegistry([add, lookup])


def test_answers_directly_without_tools():
    model = ScriptedChatModel(["42"])
    res = ToolAgent(model, name="solo", tools=tools()).run("what is 6*7?")
    assert res.ok and res.answer == "42" and res.stop_reason == "final_answer"
    assert res.usage.steps == 1 and res.usage.tool_calls == 0
    assert [m.role for m in res.messages] == ["system", "user", "assistant"]
    assert res.messages[-1].name == "solo"
    # The model was offered both tools.
    assert [s.name for s in model.calls[0][1]] == ["add", "lookup"]


def test_tool_result_is_fed_back_before_the_next_turn():
    def final(messages, specs):
        last = messages[-1]
        assert last.role == "tool" and last.tool_call_id == "c1" and last.content == "5"
        return f"The sum is {last.content}"

    model = ScriptedChatModel([Message.assistant("", [call("add", "c1", a=2, b=3)]), final])
    res = ToolAgent(model, tools=tools()).run("add 2 and 3")
    assert res.answer == "The sum is 5"
    assert res.usage.steps == 2 and res.usage.tool_calls == 1
    assert [r.content for r in res.tool_results] == ["5"]


def test_parallel_tool_calls_run_in_order_with_matching_ids():
    model = ScriptedChatModel(
        [
            Message.assistant(
                "", [call("add", "a", a=1, b=1), call("lookup", "b", key="capital_fr")]
            ),
            "done",
        ]
    )
    res = ToolAgent(model, tools=tools()).run("two things")
    tool_msgs = [m for m in res.messages if m.role == "tool"]
    assert [(m.tool_call_id, m.content) for m in tool_msgs] == [("a", "2"), ("b", "Paris")]


def test_model_recovers_from_invalid_arguments():
    def retry(messages, specs):
        err = messages[-1].content
        assert "b: Field required" in err
        return Message.assistant("", [call("add", "c2", a=1, b=2)])

    model = ScriptedChatModel([Message.assistant("", [call("add", "c1", a=1)]), retry, "3"])
    res = ToolAgent(model, tools=tools()).run("1+2")
    assert res.answer == "3"
    assert [r.ok for r in res.tool_results] == [False, True]
    assert res.tool_results[0].error_type == "invalid_arguments"


def test_unknown_tool_is_reported_to_the_model():
    model = ScriptedChatModel([Message.assistant("", [call("multiply", a=2, b=2)]), "4"])
    res = ToolAgent(model, tools=tools()).run("2*2")
    assert res.answer == "4" and res.tool_results[0].error_type == "unknown_tool"


def test_step_budget_stops_a_tool_loop():
    looping = [Message.assistant("", [call("add", a=1, b=1)]) for _ in range(10)]
    model = ScriptedChatModel(looping)
    res = ToolAgent(model, tools=tools()).run("loop", Budget(max_steps=3))
    assert res.stop_reason == "budget" and res.detail == "steps" and res.answer is None
    assert res.usage.steps == 3
    # The third step's tool call is refused: no step is left to read its result.
    assert res.usage.tool_calls == 2
    assert model.remaining == 7  # no model call past the cap
    assert not res.ok


def test_tool_call_budget_stops_before_running_the_tool():
    ran = []

    @tool
    def side_effect() -> str:
        """Record that it ran."""
        ran.append(1)
        return "ok"

    model = ScriptedChatModel([Message.assistant("", [call("side_effect"), call("side_effect")])])
    res = ToolAgent(model, tools=ToolRegistry([side_effect])).run("x", Budget(max_tool_calls=1))
    assert res.stop_reason == "budget" and res.detail == "tool_calls"
    assert ran == [1]


def test_token_budget_caps_max_tokens_of_each_call():
    first = ChatResponse(
        message=Message.assistant("", [call("add", a=1, b=1)]),
        usage=Usage(input_tokens=60, output_tokens=10),
    )
    model = ScriptedChatModel([first, "2"])
    agent = ToolAgent(model, tools=tools(), params=ChatParams(max_tokens=500))
    res = agent.run("x", Budget(max_tokens=100))
    assert res.answer == "2"
    assert model.calls[0][2].max_tokens == 100  # capped to the whole budget
    assert model.calls[1][2].max_tokens == 30  # 100 - 70 already spent


def test_token_budget_exhausted_stops_the_next_step():
    big = ChatResponse(
        message=Message.assistant("", [call("add", a=1, b=1)]),
        usage=Usage(input_tokens=100, output_tokens=5),
    )
    model = ScriptedChatModel([big, "never reached"])
    res = ToolAgent(model, tools=tools()).run("x", Budget(max_tokens=100))
    assert res.stop_reason == "budget" and res.detail == "tokens"
    assert model.remaining == 1


def test_tool_that_raises_budget_exceeded_stops_the_run():
    @tool
    def costly() -> str:
        """A tool with its own metered cost."""
        raise BudgetExceeded("cost_usd", 0.1, 0.2)

    model = ScriptedChatModel([Message.assistant("", [call("costly")]), "unreachable"])
    res = ToolAgent(model, tools=ToolRegistry([costly])).run("x")
    assert res.stop_reason == "budget" and res.detail == "cost_usd"


def test_model_error_ends_run_with_error():
    model = ScriptedChatModel(
        [Message.assistant("", [call("add", a=1, b=2)]), ModelError("400 bad request")]
    )
    res = ToolAgent(model, tools=tools()).run("x")
    assert res.stop_reason == "error" and res.detail == "ModelError: 400 bad request"
    assert res.usage.steps == 2 and len(res.tool_results) == 1


def test_script_exhaustion_is_a_model_error():
    model = ScriptedChatModel([Message.assistant("", [call("add", a=1, b=2)])])
    res = ToolAgent(model, tools=tools()).run("x")
    assert res.stop_reason == "error" and "ScriptExhausted" in (res.detail or "")


def test_non_model_exceptions_propagate():
    model = ScriptedChatModel([RuntimeError("bug in a backend")])
    with pytest.raises(RuntimeError, match="bug in a backend"):
        ToolAgent(model).run("x")


def test_truncated_final_answer_is_flagged():
    resp = ChatResponse(message=Message.assistant("The answer is"), finish_reason="length")
    res = ToolAgent(ScriptedChatModel([resp])).run("x")
    assert res.ok and res.truncated


def test_tool_choice_none_hides_tools():
    model = ScriptedChatModel(["plain"])
    ToolAgent(model, tools=tools(), params=ChatParams(tool_choice="none")).run("x")
    assert model.calls[0][1] == []


def test_agents_sharing_a_tracker_share_the_budget():
    team = BudgetTracker(Budget(max_steps=3))
    a = ToolAgent(
        ScriptedChatModel([Message.assistant("", [call("add", a=1, b=1)]), "2"]), tools=tools()
    )
    b = ToolAgent(
        ScriptedChatModel([Message.assistant("", [call("add", a=1, b=1)]), "2"]), tools=tools()
    )
    assert a.run("x", team.child(Budget(max_steps=5))).ok
    res_b = b.run("x", team.child(Budget(max_steps=5)))
    assert res_b.stop_reason == "budget" and res_b.usage.steps == 1
    assert team.steps == 3


def test_default_budget_caps_steps():
    looping = [Message.assistant("", [call("add", a=1, b=1)]) for _ in range(20)]
    res = ToolAgent(ScriptedChatModel(looping), tools=tools()).run("x")
    assert res.stop_reason == "budget" and res.usage.steps == 10


def test_result_serializes():
    res = ToolAgent(ScriptedChatModel(["ok"])).run("x")
    assert '"stop_reason":"final_answer"' in res.model_dump_json()
