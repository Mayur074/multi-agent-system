import pytest
from pydantic import ValidationError

from mas.errors import ModelError, ScriptExhausted
from mas.llm import ChatParams, ChatResponse, Pricing, ScriptedChatModel, call
from mas.messages import Message, Usage
from mas.tools import tool


@tool
def echo(text: str) -> str:
    """Echo the text back."""
    return text


def test_string_step_is_final_answer_with_word_counts():
    m = ScriptedChatModel(["the answer is 4"])
    r = m.chat([Message.user("what is two plus two")])
    assert r.message.content == "the answer is 4" and r.finish_reason == "stop"
    assert (r.usage.input_tokens, r.usage.output_tokens) == (5, 4)
    assert m.remaining == 0


def test_tool_specs_count_toward_input_tokens():
    m = ScriptedChatModel(["a", "a"])
    without = m.chat([Message.user("hi")]).usage.input_tokens
    with_tools = m.chat([Message.user("hi")], [echo.spec]).usage.input_tokens
    assert with_tools > without


def test_message_step_with_tool_calls():
    m = ScriptedChatModel([Message.assistant("", [call("echo", "c9", text="x")])])
    r = m.chat([Message.user("go")])
    assert r.finish_reason == "tool_calls"
    assert r.message.tool_calls[0].id == "c9"


def test_chat_response_step_passes_through():
    resp = ChatResponse(
        message=Message.assistant("x"), usage=Usage(input_tokens=7), finish_reason="length"
    )
    assert ScriptedChatModel([resp]).chat([Message.user("q")]) is resp


def test_callable_step_sees_conversation():
    def reply(messages, tools):
        return f"saw {len(messages)} messages and {len(tools)} tools"

    m = ScriptedChatModel([reply])
    assert m.chat([Message.user("a"), Message.user("b")], [echo.spec]).message.content == (
        "saw 2 messages and 1 tools"
    )


def test_exception_step_is_raised():
    m = ScriptedChatModel([ModelError("rate limited for good")])
    with pytest.raises(ModelError, match="rate limited"):
        m.chat([Message.user("q")])


def test_exhaustion_raises_and_records_the_call():
    m = ScriptedChatModel(["one"], name="s")
    m.chat([Message.user("q")])
    with pytest.raises(ScriptExhausted, match="called 2 times but the script has 1"):
        m.chat([Message.user("q")])
    assert len(m.calls) == 2


def test_unsupported_step_type():
    m = ScriptedChatModel([lambda msgs, tools: 42])  # type: ignore[list-item]
    with pytest.raises(ModelError, match="unsupported"):
        m.chat([Message.user("q")])


def test_calls_record_params():
    m = ScriptedChatModel(["x"])
    m.chat([Message.user("q")], params=ChatParams(max_tokens=7))
    assert m.calls[0][2].max_tokens == 7


def test_pricing():
    p = Pricing(input_per_mtok=2.0, output_per_mtok=8.0)
    assert p.cost(1_000_000, 0) == pytest.approx(2.0)
    assert p.cost(500, 250) == pytest.approx(0.003)
    m = ScriptedChatModel(["a b"], pricing=p)
    r = m.chat([Message.user("x y z")])
    assert r.usage.cost_usd == pytest.approx((3 * 2 + 2 * 8) / 1e6)


def test_response_must_be_assistant():
    with pytest.raises(ValidationError, match="assistant"):
        ChatResponse(message=Message.user("hi"))


def test_params_validation():
    with pytest.raises(ValidationError):
        ChatParams(temperature=3)
    with pytest.raises(ValidationError):
        ChatParams(max_tokens=0)


def test_call_helper_makes_unique_ids():
    a, b = call("f", x=1), call("f", x=1)
    assert a.id != b.id and a.arguments == {"x": 1}
