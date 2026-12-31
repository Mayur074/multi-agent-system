"""The benchmark tools inside a real agent loop, driven by a scripted model."""

import os

import pytest

from mas import Budget, Message, ToolAgent, ToolError
from mas.llm import ScriptedChatModel, call
from mas.messages import ToolCall
from mas.tools import (
    Corpus,
    Passage,
    PythonSandbox,
    SandboxLimits,
    ToolRegistry,
    calculator,
    corpus_tools,
    python_tool,
    tool,
)
from mas.tracing import Tracer
from mas.tracing.spans import MemorySink

# Synthetic two-hop item, written for this test.
PASSAGES = [
    Passage(
        id="p0",
        title="Ilse Marek",
        sentences=("Ilse Marek is a painter.", "She was born in Kettle Bay."),
    ),
    Passage(
        id="p1",
        title="Kettle Bay",
        sentences=("Kettle Bay is a town.", "Its lighthouse was built in 1874."),
    ),
    Passage(id="p2", title="Lighthouse", sentences=("A lighthouse guides ships.",)),
]


def test_researcher_style_run_search_read_answer():
    tools = ToolRegistry([*corpus_tools(Corpus(PASSAGES)), calculator])
    model = ScriptedChatModel(
        [
            Message.assistant("", [call("search", query="Ilse Marek born")]),
            Message.assistant("", [call("read", passage="Kettle Bey")]),  # typo: not found
            Message.assistant("", [call("read", passage="Kettle Bay")]),
            Message.assistant("", [call("calculator", expression="2024 - 1874")]),
            lambda messages, specs: f"1874 ({messages[-1].content} years before 2024)",
        ]
    )
    sink = MemorySink()
    result = ToolAgent(model, tools=tools, tracer=Tracer([sink])).run(
        "When was the lighthouse in Ilse Marek's birthplace built?", Budget(max_steps=6)
    )
    assert result.stop_reason == "final_answer"
    assert result.answer == "1874 (150 years before 2024)"
    kinds = [(r.name, r.error_type) for r in result.tool_results]
    assert kinds == [
        ("search", None),
        ("read", "not_found"),
        ("read", None),
        ("calculator", None),
    ]
    assert "Did you mean: 'Kettle Bay'" in result.tool_results[1].content
    # The tool error type reaches the trace, where failure analysis will count it.
    tool_spans = [s for s in sink.spans if s.kind == "tool_call"]
    assert [s.attributes.get("error_type") for s in tool_spans] == [None, "not_found", None, None]


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="POSIX only")
def test_coder_style_run_recovers_from_a_python_error():
    tools = ToolRegistry([python_tool(PythonSandbox(SandboxLimits(timeout_s=3)))])
    model = ScriptedChatModel(
        [
            Message.assistant("", [call("python", code="total = sum(range(1, 101)\nprint(total)")]),
            Message.assistant("", [call("python", code="total = sum(range(1, 101))\ntotal")]),
            lambda messages, specs: messages[-1].content.split("\n")[-1],
        ]
    )
    result = ToolAgent(model, tools=tools).run("Sum 1..100", Budget(max_steps=4))
    assert result.answer == "5050"
    assert [r.error_type for r in result.tool_results] == ["python_error", None]
    assert "SyntaxError" in result.tool_results[0].content


def test_tool_error_sets_the_error_type():
    @tool
    def lookup(key: str) -> str:
        """Look a key up.

        Args:
            key: The key.
        """
        raise ToolError("not_found", f"no entry for {key!r}")

    r = lookup.invoke(ToolCall(id="1", name="lookup", arguments={"key": "k"}))
    assert not r.ok
    assert r.error_type == "not_found"
    assert r.content == "Error: no entry for 'k'"


@pytest.mark.parametrize("bad", ["", "NotFound", "has space", "9lives", "x" * 65])
def test_tool_error_type_must_be_snake_case(bad):
    with pytest.raises(ValueError, match="snake_case"):
        ToolError(bad, "msg")
