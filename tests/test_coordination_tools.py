"""Blackboard and bus tools: schemas, error codes, and use inside a real agent loop."""

import json

import pytest

from mas import Budget, Message, ToolAgent, blackboard_tools, bus_tools
from mas.bus import MessageBus
from mas.llm import ScriptedChatModel, call
from mas.messages import ToolCall
from mas.plan import Plan
from mas.team import default_team, new_board
from mas.tools import ToolRegistry
from mas.tracing import Tracer, summarize
from mas.tracing.spans import MemorySink

Q = "When was the Kettle Bay lighthouse built?"


def run_tool(tools, name, **arguments):
    registry = ToolRegistry(tools)
    return registry.execute(ToolCall(id="c1", name=name, arguments=arguments))


# ---- blackboard tools ----


@pytest.mark.parametrize(
    ("author", "names"),
    [
        ("planner", ["read_state", "set_plan"]),
        ("researcher", ["read_state", "add_evidence", "set_draft_answer"]),
        ("coder", ["read_state", "add_evidence", "set_draft_answer"]),
        ("critic", ["read_state", "set_critique", "set_verdict"]),
        ("orchestrator", ["read_state", "set_final_answer"]),
        ("stranger", ["read_state"]),
    ],
)
def test_each_author_gets_write_tools_only_for_its_fields(author, names):
    assert [t.name for t in blackboard_tools(new_board(Q), author)] == names


def test_write_tool_schemas_use_the_field_types_and_never_offer_null():
    tools = {t.name: t for t in blackboard_tools(new_board(Q), "critic")}
    verdict = tools["set_verdict"].spec.parameters["properties"]["value"]
    assert verdict["enum"] == ["accept", "revise", "reject"]
    assert "anyOf" not in verdict
    critique = tools["set_critique"].spec.parameters["properties"]["value"]
    assert (critique["type"], critique["minLength"], critique["maxLength"]) == ("string", 1, 2000)
    assert "null" not in json.dumps(tools["set_critique"].spec.parameters)


def test_add_evidence_schema_is_the_evidence_model():
    [_, add, _] = blackboard_tools(new_board(Q), "researcher")
    schema = add.spec.parameters
    item = schema["$defs"]["Evidence"]
    assert item["required"] == ["source", "quote"]
    assert item["additionalProperties"] is False
    assert "passage id" in item["properties"]["source"]["description"]


def test_write_once_is_stated_in_the_tool_description():
    [_, final] = blackboard_tools(new_board(Q), "orchestrator")
    assert "only once" in final.description


def test_write_tool_success_message_and_state():
    board = new_board(Q)
    plan = {"steps": [{"id": "s1", "role": "researcher", "instruction": "a"}]}
    r = run_tool(blackboard_tools(board, "planner"), "set_plan", value=plan)
    assert (r.ok, r.content) == (True, "ok: plan updated (state version 1)")
    assert board.state.plan == Plan.model_validate(plan)


def test_schema_errors_are_caught_before_the_board():
    board = new_board(Q)
    r = run_tool(blackboard_tools(board, "researcher"), "add_evidence", value={"source": "p1"})
    assert r.error_type == "invalid_arguments"
    assert "quote" in r.content
    assert board.rejections == ()  # the board never saw it


def test_state_rules_come_back_as_tool_errors_with_the_board_code():
    board = new_board(Q)
    tools = blackboard_tools(board, "critic")
    r = run_tool(tools, "set_verdict", value="accept")
    assert (r.ok, r.error_type) == (False, "invalid_value")
    assert "needs a draft answer" in r.content
    [rej] = board.rejections
    assert rej.code == "invalid_value"


def test_write_once_via_tool():
    board = new_board(Q)
    tools = blackboard_tools(board, "orchestrator")
    assert run_tool(tools, "set_final_answer", value="1874").ok
    r = run_tool(tools, "set_final_answer", value="1875")
    assert r.error_type == "write_once"


def test_read_state_all_and_some_fields():
    board = new_board(Q)
    board.set("planner", "plan", Plan.chain(("researcher", "a")))
    tools = blackboard_tools(board, "researcher")
    everything = run_tool(tools, "read_state").content
    assert everything.startswith("version 1")
    assert Q in everything
    some = run_tool(tools, "read_state", fields=["plan"]).content
    assert Q not in some
    assert '"a"' in some


def test_read_state_limited_to_readable_fields():
    board = new_board(Q)
    tools = blackboard_tools(board, "critic", readable=["question", "draft_answer"])
    assert "plan" not in run_tool(tools, "read_state").content
    r = run_tool(tools, "read_state", fields=["plan"])
    assert r.error_type == "unknown_field"
    with pytest.raises(ValueError, match="unknown fields"):
        blackboard_tools(board, "critic", readable=["nope"])


# ---- bus tools ----


def test_send_message_enum_lists_only_allowed_recipients():
    bus = default_team().bus()
    tools = {t.name: t for t in bus_tools(bus, "critic")}
    assert tools["send_message"].spec.parameters["properties"]["to"]["enum"] == ["orchestrator"]
    tools = {t.name: t for t in bus_tools(bus, "researcher")}
    assert tools["send_message"].spec.parameters["properties"]["to"]["enum"] == [
        "orchestrator",
        "coder",
    ]


def test_forbidden_recipient_is_refused_by_the_schema():
    bus = default_team().bus()
    r = run_tool(bus_tools(bus, "critic"), "send_message", to="researcher", content="hi")
    assert r.error_type == "invalid_arguments"
    assert bus.history == ()


def test_no_send_tool_for_a_participant_with_no_routes():
    bus = MessageBus(["a", "b"], routes={"a": ["b"]})
    assert [t.name for t in bus_tools(bus, "b")] == ["read_messages"]
    with pytest.raises(ValueError, match="not on the bus"):
        bus_tools(bus, "c")


def test_send_and_read_through_tools():
    bus = default_team().bus()
    r = run_tool(bus_tools(bus, "researcher"), "send_message", to="coder", content="subtract")
    assert (r.ok, r.content) == (True, "sent m1 to coder")
    coder = bus_tools(bus, "coder")
    first = run_tool(coder, "read_messages").content
    assert first == "[m1] researcher -> coder (note):\nsubtract"
    assert run_tool(coder, "read_messages").content == "No new messages."
    reply = run_tool(coder, "send_message", to="researcher", content="47", reply_to=1)
    assert reply.ok
    assert bus.thread(2)[0].content == "subtract"


def test_bus_refusals_come_back_as_tool_errors():
    bus = default_team().bus()
    r = run_tool(bus_tools(bus, "coder"), "send_message", to="researcher", content="x", reply_to=9)
    assert r.error_type == "unknown_reply"
    r = run_tool(bus_tools(bus, "coder"), "send_message", to="researcher", content="   ")
    assert r.error_type == "empty_content"


# ---- inside an agent loop ----


def test_researcher_agent_writes_state_and_recovers_from_a_refused_write():
    board = new_board(Q)
    bus = default_team().bus()
    sink = MemorySink()
    tracer = Tracer([sink])
    model = ScriptedChatModel(
        [
            Message.assistant("", [call("read_state", fields=["question"])]),
            Message.assistant(
                "",
                [
                    call("add_evidence", value={"source": "Kettle Bay", "quote": "Built 1874."}),
                    call("set_verdict", value="accept"),  # not its tool
                    call("set_draft_answer", value=""),  # refused by the field constraint
                ],
            ),
            Message.assistant("", [call("set_draft_answer", value="1874")]),
            Message.assistant("", [call("send_message", to="orchestrator", content="done")]),
            "done",
        ]
    )
    agent = ToolAgent(
        model,
        name="researcher",
        tools=ToolRegistry([*blackboard_tools(board, "researcher"), *bus_tools(bus, "researcher")]),
        tracer=tracer,
    )
    result = agent.run(Q, Budget(max_steps=8))
    assert result.stop_reason == "final_answer"
    assert [(r.name, r.error_type) for r in result.tool_results] == [
        ("read_state", None),
        ("add_evidence", None),
        ("set_verdict", "unknown_tool"),
        ("set_draft_answer", "invalid_arguments"),
        ("set_draft_answer", None),
        ("send_message", None),
    ]
    assert board.state.draft_answer == "1874"
    assert board.state.verdict is None
    assert [e.author for e in board.events] == ["researcher", "researcher"]
    assert [m.content for m in bus.inbox("orchestrator")] == ["done"]
    s = summarize(sink.spans)
    assert (s.state_writes, s.messages, s.tool_errors) == (2, 1, 2)
    # Writes are recorded on the tool-call span that made them.
    writes = [sp for sp in sink.spans if any(e.name == "state_write" for e in sp.events)]
    assert {sp.name for sp in writes} == {"add_evidence", "set_draft_answer"}
    assert all(sp.kind == "tool_call" for sp in writes)
