import pytest
from pydantic import ValidationError

from mas.messages import Message, ToolCall, Usage


def test_constructors_set_roles():
    assert Message.system("s").role == "system"
    assert Message.user("u", name="planner").name == "planner"
    m = Message.assistant("", [ToolCall(id="c1", name="add", arguments={"a": 1})])
    assert m.tool_calls[0].arguments == {"a": 1}
    t = Message.tool("c1", "add", "3")
    assert (t.role, t.tool_call_id, t.name) == ("tool", "c1", "add")


@pytest.mark.parametrize("role", ["user", "system", "tool"])
def test_only_assistant_carries_tool_calls(role):
    with pytest.raises(ValidationError, match="only assistant"):
        Message(role=role, content="x", tool_calls=(ToolCall(id="c", name="f"),), tool_call_id="c")


def test_tool_message_needs_call_id():
    with pytest.raises(ValidationError, match="tool_call_id"):
        Message(role="tool", content="3")


def test_call_id_only_on_tool_messages():
    with pytest.raises(ValidationError, match="only valid on tool"):
        Message(role="assistant", content="x", tool_call_id="c1")


@pytest.mark.parametrize("role", ["system", "user"])
def test_system_and_user_need_content(role):
    with pytest.raises(ValidationError, match="need content"):
        Message(role=role, content="")


def test_assistant_may_be_empty():
    # Some providers return an empty assistant turn; that's a valid (if useless) answer.
    assert Message.assistant().content == ""


def test_duplicate_call_ids_rejected():
    calls = [ToolCall(id="c", name="f"), ToolCall(id="c", name="g")]
    with pytest.raises(ValidationError, match="duplicate"):
        Message.assistant("", calls)


def test_messages_are_frozen():
    m = Message.user("hi")
    with pytest.raises(ValidationError):
        m.content = "changed"  # type: ignore[misc]


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        Message(role="user", content="x", foo=1)  # type: ignore[call-arg]


def test_usage_adds():
    a = Usage(input_tokens=10, output_tokens=2, cost_usd=0.5)
    b = Usage(input_tokens=1, output_tokens=3, cost_usd=0.25)
    s = a + b
    assert (s.input_tokens, s.output_tokens, s.cost_usd, s.total_tokens) == (11, 5, 0.75, 16)


def test_usage_rejects_negative_and_non_usage():
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1)
    with pytest.raises(TypeError):
        Usage() + 3  # type: ignore[operator]


def test_round_trip_json():
    m = Message.assistant("ok", [ToolCall(id="c1", name="f", arguments={"x": [1, 2]})])
    assert Message.model_validate_json(m.model_dump_json()) == m
