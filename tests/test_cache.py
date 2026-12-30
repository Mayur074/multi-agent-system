import json

import pytest

from mas import Budget, Message, ToolAgent
from mas.errors import TransientModelError
from mas.llm import (
    AnthropicChatModel,
    CachedChatModel,
    CacheMiss,
    ChatParams,
    ChatResponse,
    FakeTransport,
    OpenAIChatModel,
    ScriptedChatModel,
    call,
    make_model,
)
from mas.messages import Usage
from mas.tools import ToolRegistry, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First addend.
        b: Second addend.
    """
    return a + b


def resp(text: str, n_in: int = 10, n_out: int = 2) -> ChatResponse:
    return ChatResponse(
        message=Message.assistant(text),
        usage=Usage(input_tokens=n_in, output_tokens=n_out, cost_usd=0.01),
        finish_reason="stop",
        model="m",
    )


Q = [Message.user("what is 2+3?")]


def test_miss_then_hit_returns_the_same_response_with_its_usage(tmp_path):
    inner = ScriptedChatModel([resp("5")])
    m = CachedChatModel(inner, tmp_path)
    first = m.chat(Q)
    second = m.chat(Q)
    assert not first.cached and second.cached
    assert second.message == first.message and second.usage == first.usage
    assert inner.remaining == 0 and len(inner.calls) == 1
    assert (m.stats.hits, m.stats.misses, m.stats.writes) == (1, 1, 1)


def test_cache_survives_a_new_process(tmp_path):
    CachedChatModel(ScriptedChatModel([resp("5")]), tmp_path).chat(Q)
    fresh = CachedChatModel(ScriptedChatModel([]), tmp_path)  # would raise if called
    assert fresh.chat(Q).message.content == "5"


@pytest.mark.parametrize(
    "other",
    [
        {"messages": [Message.user("what is 2+4?")]},
        {"tools": [add.spec]},
        {"params": ChatParams(max_tokens=99)},
        {"params": ChatParams(seed=1)},
        {"params": ChatParams(tool_choice="required")},
    ],
)
def test_anything_that_can_change_the_answer_changes_the_key(tmp_path, other):
    m = CachedChatModel(ScriptedChatModel([]), tmp_path)
    base = m.key(Q, [], ChatParams())
    kw = {"messages": Q, "tools": [], "params": ChatParams(), **other}
    assert m.key(kw["messages"], kw["tools"], kw["params"]) != base


def test_same_model_name_on_another_endpoint_is_a_different_key(tmp_path):
    a = OpenAIChatModel.vllm("qwen", base_url="http://a:8000/v1", transport=FakeTransport([]))
    b = OpenAIChatModel.vllm("qwen", base_url="http://b:8000/v1", transport=FakeTransport([]))
    assert a.name == b.name
    ka = CachedChatModel(a, tmp_path).key(Q, [], ChatParams())
    kb = CachedChatModel(b, tmp_path).key(Q, [], ChatParams())
    assert ka != kb


def test_key_is_stable_across_runs(tmp_path):
    # Guards against accidentally keying on something unstable (ids, dict order, object reprs).
    m = CachedChatModel(ScriptedChatModel([], name="fixed"), tmp_path)
    k1 = m.key(Q, [add.spec], ChatParams(seed=3))
    k2 = CachedChatModel(ScriptedChatModel([], name="fixed"), tmp_path).key(
        list(Q), [add.spec], ChatParams(seed=3)
    )
    assert k1 == k2 and len(k1) == 64


def test_sampled_requests_are_not_cached(tmp_path):
    inner = ScriptedChatModel([resp("a"), resp("b")])
    m = CachedChatModel(inner, tmp_path)
    p = ChatParams(temperature=0.7)
    assert [m.chat(Q, params=p).message.content for _ in range(2)] == ["a", "b"]
    assert m.stats.skipped == 2 and not any(tmp_path.iterdir())


def test_sampled_requests_cached_when_asked(tmp_path):
    m = CachedChatModel(ScriptedChatModel([resp("a")]), tmp_path, deterministic_only=False)
    p = ChatParams(temperature=0.7)
    assert m.chat(Q, params=p).message.content == m.chat(Q, params=p).message.content == "a"


def test_errors_are_not_cached(tmp_path):
    inner = ScriptedChatModel([TransientModelError("429"), resp("5")])
    m = CachedChatModel(inner, tmp_path)
    with pytest.raises(TransientModelError):
        m.chat(Q)
    assert m.chat(Q).message.content == "5" and m.stats.writes == 1


def test_read_only_raises_on_miss(tmp_path):
    m = CachedChatModel(ScriptedChatModel([resp("5")]), tmp_path, mode="read_only")
    with pytest.raises(CacheMiss):
        m.chat(Q)


def test_write_only_refreshes(tmp_path):
    CachedChatModel(ScriptedChatModel([resp("old")]), tmp_path).chat(Q)
    w = CachedChatModel(ScriptedChatModel([resp("new")]), tmp_path, mode="write_only")
    assert w.chat(Q).message.content == "new"
    assert CachedChatModel(ScriptedChatModel([]), tmp_path).chat(Q).message.content == "new"


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "{not json",
        '{"format": 999, "response": {}}',
        '{"format": 1, "response": {"x": 1}}',
        "[]",
    ],
)
def test_corrupt_entry_is_a_miss_and_gets_overwritten(tmp_path, garbage):
    m = CachedChatModel(ScriptedChatModel([resp("5")]), tmp_path)
    path = m.path_for(m.key(Q, [], ChatParams()))
    path.parent.mkdir(parents=True)
    path.write_text(garbage)
    assert m.chat(Q).message.content == "5"
    assert (
        m.stats.corrupt == 1
        and json.loads(path.read_text())["response"]["message"]["content"] == "5"
    )


def test_write_failure_still_returns_the_answer(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where the cache directory should be
    m = CachedChatModel(ScriptedChatModel([resp("5")]), blocker)
    assert m.chat(Q).message.content == "5"
    assert m.stats.writes == 0 and "can't write" in caplog.text


def test_no_temp_files_left_behind(tmp_path):
    m = CachedChatModel(ScriptedChatModel([resp("5")]), tmp_path)
    m.chat(Q)
    names = [p.name for p in tmp_path.rglob("*") if p.is_file()]
    assert len(names) == 1 and not names[0].startswith(".tmp-")


@pytest.mark.parametrize(("max_tokens", "stop"), [(150, "final_answer"), (60, "budget")])
def test_replayed_agent_run_is_identical_including_budget_stop(tmp_path, max_tokens, stop):
    """A replay from cache makes the same calls, gets the same answers, stops at the same point."""
    script = [
        Message.assistant("", [call("add", "c1", a=2, b=3)]),
        Message.assistant("", [call("add", "c2", a=5, b=5)]),
        "10",
    ]
    budget = Budget(max_tokens=max_tokens)
    live = ToolAgent(
        CachedChatModel(ScriptedChatModel(script), tmp_path), tools=ToolRegistry([add])
    )
    first = live.run("add things", budget)
    replay_model = CachedChatModel(ScriptedChatModel([]), tmp_path, mode="read_only")
    replay = ToolAgent(replay_model, tools=ToolRegistry([add])).run("add things", budget)
    assert first.stop_reason == replay.stop_reason == stop
    assert replay.answer == first.answer
    assert replay.usage.input_tokens == first.usage.input_tokens
    assert [m.content for m in replay.messages] == [m.content for m in first.messages]
    assert replay_model.stats.hits == first.usage.steps


def test_make_model_specs(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-x")
    assert make_model("openai:gpt-4o-mini").name == "openai:gpt-4o-mini"
    assert isinstance(make_model("anthropic:claude-x"), AnthropicChatModel)
    assert make_model("ollama:qwen2.5:7b").name == "ollama:qwen2.5:7b"
    assert make_model("vllm:Qwen/Qwen2.5-7B-Instruct").name == "vllm:Qwen/Qwen2.5-7B-Instruct"
    compat = make_model("openai-compat:llama", base_url="http://h:1/v1")
    assert compat.name == "openai-compat:llama" and compat.url == "http://h:1/v1/chat/completions"
    cached = make_model("ollama:qwen2.5:7b", cache_dir=tmp_path)
    assert isinstance(cached, CachedChatModel) and cached.name == "ollama:qwen2.5:7b"


@pytest.mark.parametrize("spec", ["gpt-4o", "openai:", "bard:x"])
def test_make_model_rejects_bad_specs(spec):
    with pytest.raises(ValueError, match=r"spec|provider"):
        make_model(spec)


def test_openai_compat_needs_base_url():
    with pytest.raises(ValueError, match="base_url"):
        make_model("openai-compat:x")


def test_make_model_forwards_a_transport():
    from mas.llm import HttpResponse

    t = FakeTransport([HttpResponse(200, b'{"choices": [{"message": {"content": "hi"}}]}')])
    m = make_model("ollama:qwen2.5:7b", transport=t)
    assert m.chat([Message.user("hi")]).message.content == "hi" and len(t.requests) == 1


def test_replay_under_a_different_token_budget_misses_rather_than_guessing(tmp_path):
    # The agent shrinks max_tokens to the tokens left, and max_tokens is in the key,
    # so a run cached under one budget is not silently reused under another.
    script = [Message.assistant("", [call("add", "c1", a=2, b=3)]), "5"]
    agent = ToolAgent(
        CachedChatModel(ScriptedChatModel(script), tmp_path), tools=ToolRegistry([add])
    )
    agent.run("q", Budget(max_tokens=150))
    replay = ToolAgent(
        CachedChatModel(ScriptedChatModel([]), tmp_path, mode="read_only"),
        tools=ToolRegistry([add]),
    )
    assert replay.run("q", Budget(max_tokens=150)).ok
    with pytest.raises(CacheMiss):
        replay.run("q", Budget(max_tokens=200))
