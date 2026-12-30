"""OpenAI-compatible and Anthropic backends, tested on fixture payloads through a fake transport."""

import json
import random
from pathlib import Path

import pytest

from mas import Budget, Message, ToolAgent
from mas.errors import ContextWindowExceeded, ModelError, RetryExhausted, TransientModelError
from mas.llm import (
    AnthropicChatModel,
    ChatParams,
    FakeTransport,
    HttpResponse,
    OpenAIChatModel,
    Pricing,
    RecordingTransport,
    TransportError,
)
from mas.messages import ToolCall
from mas.retry import RetryPolicy
from mas.tools import ToolRegistry, tool

FIXTURES = Path(__file__).parent / "fixtures" / "payloads"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def ok(name: str) -> HttpResponse:
    return FakeTransport.json(200, fixture(name))


@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First addend.
        b: Second addend.
    """
    return a + b


def openai(replies, **kw) -> tuple[OpenAIChatModel, FakeTransport]:
    t = FakeTransport(replies)
    kw.setdefault("api_key", "sk-test-not-a-real-key")
    return OpenAIChatModel("gpt-4o-mini", transport=t, **kw), t


def anthropic(replies, **kw) -> tuple[AnthropicChatModel, FakeTransport]:
    t = FakeTransport(replies)
    return AnthropicChatModel("claude-test", api_key="ak-test", transport=t, **kw), t


HISTORY = [
    Message.system("be brief"),
    Message.user("2+3 and 7+8?"),
    Message.assistant("adding", [ToolCall(id="c1", name="add", arguments={"a": 2, "b": 3})]),
    Message.tool("c1", "add", "5"),
]


# ---------- OpenAI-compatible: requests ----------


def test_openai_request_wire_format():
    m, t = openai([ok("openai_text.json")])
    m.chat(HISTORY, [add.spec], ChatParams(max_tokens=50, seed=7, parallel_tool_calls=False))
    url, headers, body = t.requests[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test-not-a-real-key"
    assert body["model"] == "gpt-4o-mini" and body["max_tokens"] == 50 and body["seed"] == 7
    assert body["tools"] == [add.spec.to_openai()] and body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is False
    assert body["messages"][2] == {
        "role": "assistant",
        "content": "adding",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
            }
        ],
    }
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "5"}


def test_openai_drops_speaker_names_and_omits_unused_fields():
    m, t = openai([ok("openai_text.json")])
    m.chat([Message.user("hi", name="planner agent!")])
    body = t.requests[0][2]
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert not {"tools", "tool_choice", "seed", "parallel_tool_calls"} & body.keys()


def test_tool_choice_none_hides_tools():
    m, t = openai([ok("openai_text.json")])
    m.chat([Message.user("hi")], [add.spec], ChatParams(tool_choice="none"))
    assert "tools" not in t.requests[0][2]


def test_max_completion_tokens_field_and_extra_body():
    m, t = openai(
        [ok("openai_text.json")],
        max_tokens_field="max_completion_tokens",
        extra_body={"top_p": 1.0},
    )
    m.chat([Message.user("hi")], params=ChatParams(max_tokens=9))
    body = t.requests[0][2]
    assert body["max_completion_tokens"] == 9 and "max_tokens" not in body and body["top_p"] == 1.0


def test_vllm_and_ollama_send_no_key(monkeypatch):
    monkeypatch.delenv("MAS_VLLM_BASE_URL", raising=False)
    t = FakeTransport([ok("openai_text.json")])
    m = OpenAIChatModel.vllm("Qwen/Qwen2.5-7B-Instruct", transport=t)
    m.chat([Message.user("hi")])
    assert "Authorization" not in t.requests[0][1]
    assert t.requests[0][0] == "http://localhost:8000/v1/chat/completions"
    assert m.name == "vllm:Qwen/Qwen2.5-7B-Instruct"
    assert (
        m.cache_identity
        == "vllm:Qwen/Qwen2.5-7B-Instruct@http://localhost:8000/v1/chat/completions"
    )


def test_base_url_from_env(monkeypatch):
    monkeypatch.setenv("MAS_OLLAMA_BASE_URL", "http://10.0.0.5:11434/v1/")
    m = OpenAIChatModel.ollama("qwen2.5:7b", transport=FakeTransport([]))
    assert m.url == "http://10.0.0.5:11434/v1/chat/completions"


def test_missing_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelError, match="OPENAI_API_KEY"):
        OpenAIChatModel("gpt-4o-mini")


def test_key_read_from_env_and_not_in_repr(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "  sk-env-key \n")
    t = FakeTransport([ok("openai_text.json")])
    m = OpenAIChatModel("gpt-4o-mini", transport=t)
    m.chat([Message.user("hi")])
    assert t.requests[0][1]["Authorization"] == "Bearer sk-env-key"
    assert "sk-env-key" not in repr(m)


# ---------- OpenAI-compatible: responses ----------


def test_openai_parallel_tool_calls_and_cost():
    m, _ = openai(
        [ok("openai_tool_calls.json")], pricing=Pricing(input_per_mtok=1, output_per_mtok=2)
    )
    r = m.chat([Message.user("2+3 and 10-4")], [add.spec])
    assert r.finish_reason == "tool_calls" and r.message.content == ""
    assert [(c.id, c.arguments) for c in r.message.tool_calls] == [
        ("call_abc123", {"a": 2, "b": 3}),
        ("call_def456", {"a": 10, "b": -4}),
    ]
    assert (r.usage.input_tokens, r.usage.output_tokens) == (82, 41)
    assert r.usage.cost_usd == pytest.approx((82 + 82) / 1e6)
    assert r.model == "gpt-4o-mini-2024-07-18"


def test_vllm_malformed_arguments_repaired_or_reported():
    m, _ = openai([ok("vllm_malformed_arguments.json")])
    r = m.chat([Message.user("q")], [add.spec])
    fenced, literals, cut = r.message.tool_calls
    assert fenced.arguments == {"query": "Eiffel Tower height", "k": 3}
    assert fenced.repairs == ("code_fence", "trailing_comma")
    assert literals.arguments == {"exact": True, "page": None}
    assert literals.repairs == ("python_literals",)
    assert cut.arguments == {} and "cut off" in cut.arguments_error
    # vLLM said "stop", but there are tool calls.
    assert r.finish_reason == "tool_calls"


def test_missing_and_empty_ids_get_stable_unique_ids():
    m1, _ = openai([ok("vllm_missing_ids.json")])
    m2, _ = openai([ok("vllm_missing_ids.json")])
    ids1 = [c.id for c in m1.chat([Message.user("q")], [add.spec]).message.tool_calls]
    ids2 = [c.id for c in m2.chat([Message.user("q")], [add.spec]).message.tool_calls]
    assert len(set(ids1)) == 2 and ids1 == ids2 and all(i.startswith("call_") for i in ids1)


def test_duplicate_ids_from_server_are_made_unique():
    data = fixture("openai_tool_calls.json")
    for c in data["choices"][0]["message"]["tool_calls"]:
        c["id"] = "call_0"
    m, _ = openai([FakeTransport.json(200, data)])
    ids = [c.id for c in m.chat([Message.user("q")], [add.spec]).message.tool_calls]
    assert ids[0] == "call_0" and ids[1] != "call_0"


def test_text_tool_calls_parsed_for_ollama():
    t = FakeTransport([ok("ollama_text_tool_call.json")])
    m = OpenAIChatModel.ollama("qwen2.5:7b", transport=t)
    r = m.chat([Message.user("19+23")], [add.spec])
    assert r.message.content == "I'll compute this."
    assert [(c.name, c.arguments) for c in r.message.tool_calls] == [("add", {"a": 19, "b": 23})]
    assert r.finish_reason == "tool_calls"


def test_text_tool_calls_left_alone_when_not_enabled_or_no_tools():
    m, _ = openai([ok("ollama_text_tool_call.json"), ok("ollama_text_tool_call.json")])
    assert m.chat([Message.user("q")], [add.spec]).message.tool_calls == ()
    m.parse_text_tool_calls = True
    assert m.chat([Message.user("q")]).message.tool_calls == ()  # no tools offered


def test_content_parts_and_missing_usage(caplog):
    data = {
        "choices": [
            {
                "message": {
                    "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
                },
                "finish_reason": "stop",
            }
        ]
    }
    m, _ = openai([FakeTransport.json(200, data)])
    r = m.chat([Message.user("q")])
    assert r.message.content == "ab" and r.usage.total_tokens == 0
    assert "no usage" in caplog.text


def test_finish_reason_tool_calls_without_calls_becomes_stop():
    data = {
        "choices": [{"message": {"content": "done"}, "finish_reason": "tool_calls"}],
        "usage": {},
    }
    m, _ = openai([FakeTransport.json(200, data)])
    assert m.chat([Message.user("q")]).finish_reason == "stop"


def test_length_finish_kept_even_with_tool_calls():
    data = fixture("openai_tool_calls.json")
    data["choices"][0]["finish_reason"] = "length"
    m, _ = openai([FakeTransport.json(200, data)])
    assert m.chat([Message.user("q")], [add.spec]).finish_reason == "length"


@pytest.mark.parametrize(
    "data",
    [
        {"choices": []},
        {"choices": [{"message": {"tool_calls": [{"function": {"arguments": "{}"}}]}}]},
        {"choices": [{"message": {"tool_calls": ["oops"]}}]},
    ],
)
def test_unusable_responses_are_model_errors(data):
    m, _ = openai([FakeTransport.json(200, data)])
    with pytest.raises(ModelError):
        m.chat([Message.user("q")], [add.spec])


# ---------- error mapping ----------


def test_429_is_transient_with_retry_after():
    m, _ = openai([FakeTransport.json(429, fixture("openai_error_429.json"), {"Retry-After": "2"})])
    with pytest.raises(TransientModelError) as info:
        m.chat([Message.user("q")])
    assert info.value.status == 429 and info.value.retry_after == 2.0
    assert "rate_limit_exceeded" in str(info.value)


def test_context_overflow_is_its_own_non_retryable_error():
    m, _ = openai([FakeTransport.json(400, fixture("openai_error_context.json"))])
    with pytest.raises(ContextWindowExceeded, match="maximum context length"):
        m.chat([Message.user("q")])


def test_vllm_style_context_error_detected():
    body = {
        "object": "error",
        "message": "This model's maximum context length is 32768 tokens.",
        "code": 400,
    }
    m, _ = openai([FakeTransport.json(400, body)])
    with pytest.raises(ContextWindowExceeded):
        m.chat([Message.user("q")])


def test_401_is_permanent_and_never_echoes_the_key():
    m, _ = openai([FakeTransport.json(401, {"error": {"message": "Incorrect API key provided"}})])
    with pytest.raises(ModelError) as info:
        m.chat([Message.user("q")])
    assert not isinstance(info.value, TransientModelError)
    assert "sk-test-not-a-real-key" not in str(info.value)


def test_transport_failure_is_transient():
    m, _ = openai([TransportError("connection failed: refused")])
    with pytest.raises(TransientModelError, match="refused"):
        m.chat([Message.user("q")])


def test_non_json_2xx_body_is_transient():
    m, _ = openai([HttpResponse(200, b'{"choices": [{"mess')])
    with pytest.raises(TransientModelError, match="not JSON"):
        m.chat([Message.user("q")])


def test_error_in_a_200_body_is_a_model_error():
    m, _ = openai([FakeTransport.json(200, {"error": "model 'qwen' not found"})])
    with pytest.raises(ModelError, match="not found"):
        m.chat([Message.user("q")])


def test_non_object_body_is_a_model_error():
    m, _ = openai([FakeTransport.json(200, [1, 2])])
    with pytest.raises(ModelError, match="JSON object"):
        m.chat([Message.user("q")])


def test_html_error_page_is_truncated_in_the_message():
    m, _ = openai([HttpResponse(502, b"<html>" + b"x" * 5000 + b"</html>")])
    with pytest.raises(TransientModelError) as info:
        m.chat([Message.user("q")])
    assert len(str(info.value)) < 700


# ---------- Anthropic ----------


def test_anthropic_request_wire_format():
    m, t = anthropic([ok("anthropic_tool_use.json")])
    history = [
        Message.system("be brief"),
        Message.system("use tools"),
        Message.user("2+3 and 7+8?"),
        Message.assistant(
            "",
            [
                ToolCall(id="t1", name="add", arguments={"a": 2, "b": 3}),
                ToolCall(id="t2", name="add", arguments={"a": 7, "b": 8}),
            ],
        ),
        Message.tool("t1", "add", "5"),
        Message.tool("t2", "add", "15"),
        Message.user("and now?"),
        Message.system("wrap up"),
    ]
    m.chat(
        history,
        [add.spec],
        ChatParams(max_tokens=64, tool_choice="required", parallel_tool_calls=False, seed=3),
    )
    url, headers, body = t.requests[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "ak-test" and headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == "be brief\n\nuse tools"
    assert body["max_tokens"] == 64 and "seed" not in body
    assert body["tools"] == [add.spec.to_anthropic()]
    assert body["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    assert [turn["role"] for turn in body["messages"]] == ["user", "assistant", "user"]
    # The empty text block is dropped; tool uses follow.
    assert body["messages"][1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "add", "input": {"a": 2, "b": 3}},
        {"type": "tool_use", "id": "t2", "name": "add", "input": {"a": 7, "b": 8}},
    ]
    # Both tool results, the follow-up user text and the late system note share one user turn.
    assert body["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "5"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "15"},
        {"type": "text", "text": "and now?"},
        {"type": "text", "text": "[system] wrap up"},
    ]


def test_anthropic_temperature_capped(caplog):
    m, t = anthropic([ok("anthropic_tool_use.json")])
    m.chat([Message.user("q")], params=ChatParams(temperature=1.5))
    assert t.requests[0][2]["temperature"] == 1.0 and "capped" in caplog.text


def test_anthropic_needs_a_non_system_message():
    m, _ = anthropic([])
    with pytest.raises(ModelError, match="no user or assistant"):
        m.chat([Message.system("only a system prompt")])


def test_anthropic_tool_use_response():
    m, _ = anthropic([ok("anthropic_tool_use.json")])
    r = m.chat([Message.user("q")], [add.spec])
    assert r.message.content == "I'll add those two numbers."
    assert [(c.id, c.arguments) for c in r.message.tool_calls] == [
        ("toolu_01A", {"a": 2, "b": 3}),
        ("toolu_01B", {"a": 7, "b": 8}),
    ]
    assert r.finish_reason == "tool_calls"
    # Cache reads count as input tokens.
    assert (r.usage.input_tokens, r.usage.output_tokens) == (412, 77)


def test_anthropic_max_tokens_skips_thinking():
    m, _ = anthropic([ok("anthropic_max_tokens.json")])
    r = m.chat([Message.user("q")])
    assert r.message.content == "The tower was completed in 18" and r.finish_reason == "length"


def test_anthropic_non_dict_input_becomes_argument_error():
    data = {
        "content": [{"type": "tool_use", "id": "t", "name": "add", "input": "a=1"}],
        "stop_reason": "tool_use",
    }
    m, _ = anthropic([FakeTransport.json(200, data)])
    c = m.chat([Message.user("q")], [add.spec]).message.tool_calls[0]
    assert c.arguments == {} and c.arguments_error


def test_anthropic_tool_use_without_id_is_an_error():
    data = {"content": [{"type": "tool_use", "name": "add", "input": {}}]}
    m, _ = anthropic([FakeTransport.json(200, data)])
    with pytest.raises(ModelError, match="without id"):
        m.chat([Message.user("q")])


def test_anthropic_529_overloaded_is_transient():
    m, _ = anthropic([FakeTransport.json(529, fixture("anthropic_error_529.json"))])
    with pytest.raises(TransientModelError, match="overloaded_error") as info:
        m.chat([Message.user("q")])
    assert info.value.status == 529


def test_anthropic_prompt_too_long():
    body = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "prompt is too long: 210000 tokens > 200000 maximum",
        },
    }
    m, _ = anthropic([FakeTransport.json(400, body)])
    with pytest.raises(ContextWindowExceeded):
        m.chat([Message.user("q")])


# ---------- through the agent loop ----------


def test_agent_recovers_from_malformed_arguments_over_http():
    """A cut-off argument string goes back to the model as an error; it resends; the run ends."""
    bad = {
        "id": "r1",
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {"id": "x1", "function": {"name": "add", "arguments": '{"a": 2, "b": '}}
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    good = {
        "id": "r2",
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "x2",
                            "function": {
                                "name": "add",
                                "arguments": '```json\n{"a": 2, "b": 3,}\n```',
                            },
                        }
                    ]
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
    }
    final = {
        "id": "r3",
        "choices": [{"message": {"content": "5"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 1},
    }
    m, t = openai([FakeTransport.json(200, d) for d in (bad, good, final)])
    result = ToolAgent(m, tools=ToolRegistry([add])).run("2+3?", Budget(max_steps=5))
    assert result.ok and result.answer == "5"
    first, second = result.tool_results
    assert (first.ok, first.error_type) == (False, "malformed_arguments")
    assert "cut off" in first.content and second.ok and second.content == "5"
    # What went back on the wire for the failed call: empty arguments, plus the error text.
    sent = t.requests[1][2]["messages"]
    assert sent[2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert sent[3]["role"] == "tool" and sent[3]["content"].startswith("Error:")
    assert result.usage.input_tokens == 60


def test_agent_retries_a_429_then_succeeds():
    m, t = openai(
        [
            FakeTransport.json(429, fixture("openai_error_429.json"), {"Retry-After": "0.5"}),
            ok("openai_text.json"),
        ]
    )
    waits: list[float] = []
    agent = ToolAgent(
        m, retry=RetryPolicy(max_attempts=3), sleep=waits.append, rng=random.Random(0)
    )
    result = agent.run("2+3?", Budget(max_steps=2, max_retries=1))
    assert result.ok and waits == [0.5] and len(t.requests) == 2 and result.usage.retries == 1


def test_agent_gives_up_on_repeated_connection_errors():
    m, _ = openai([TransportError("refused")] * 2)
    agent = ToolAgent(m, retry=RetryPolicy(max_attempts=2), sleep=lambda s: None)
    result = agent.run("q")
    assert result.stop_reason == "error" and RetryExhausted.__name__ in result.detail


# ---------- recording ----------


def test_recording_transport_strips_credentials(tmp_path):
    inner = FakeTransport([ok("openai_text.json"), TransportError("reset")])
    path = tmp_path / "rec" / "calls.jsonl"
    m = OpenAIChatModel(
        "gpt-4o-mini", api_key="sk-secret", transport=RecordingTransport(inner, path)
    )
    m.chat([Message.user("hi")])
    with pytest.raises(TransientModelError):
        m.chat([Message.user("hi again")])
    text = path.read_text()
    assert "sk-secret" not in text
    first, second = (json.loads(line) for line in text.splitlines())
    assert first["request_headers"]["Authorization"] == "<redacted>"
    assert first["status"] == 200 and first["response"]["id"] == "chatcmpl-fixture-002"
    assert first["request"]["messages"] == [{"role": "user", "content": "hi"}]
    assert second["error"] == "reset"
