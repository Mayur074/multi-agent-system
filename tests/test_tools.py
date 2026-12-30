import math
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from mas.errors import BudgetExceeded, ToolDefinitionError
from mas.messages import ToolCall
from mas.tools import Tool, ToolRegistry, render_output, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First addend.
        b: Second addend, which has a description
            that runs over two lines.

    Returns:
        The sum.
    """
    return a + b


def tc(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


def test_schema_from_signature_and_docstring():
    spec = add.spec
    assert spec.name == "add"
    assert spec.description == "Add two integers."
    p = spec.parameters
    assert p["type"] == "object"
    assert p["required"] == ["a", "b"]
    assert p["additionalProperties"] is False
    assert p["properties"]["a"] == {"type": "integer", "description": "First addend."}
    assert p["properties"]["b"]["description"] == (
        "Second addend, which has a description that runs over two lines."
    )
    assert "title" not in p and "title" not in p["properties"]["a"]


def test_annotated_constraints_defaults_and_literals():
    @tool(name="search-docs", description="Search.")
    def search(
        query: str,
        k: Annotated[int, Field(ge=1, le=5, description="hits")] = 3,
        mode: Literal["bm25", "exact"] = "bm25",
    ) -> list[str]:
        return [query] * k

    props = search.spec.parameters["properties"]
    assert props["k"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 5,
        "default": 3,
        "description": "hits",
    }
    assert props["mode"]["enum"] == ["bm25", "exact"]
    assert search.spec.parameters["required"] == ["query"]
    assert search.invoke(tc("search-docs", query="x", k=2)).content == '["x", "x"]'
    r = search.invoke(tc("search-docs", query="x", k=9))
    assert not r.ok and r.error_type == "invalid_arguments" and "k:" in r.content


def test_argument_named_title_is_kept_in_schema():
    @tool
    def make_note(title: str, body: str = "") -> str:
        """Make a note."""
        return title

    assert set(make_note.spec.parameters["properties"]) == {"title", "body"}


def test_openai_and_anthropic_shapes():
    o = add.spec.to_openai()
    assert o["type"] == "function" and o["function"]["name"] == "add"
    a = add.spec.to_anthropic()
    assert a["input_schema"] == add.spec.parameters and a["name"] == "add"


def test_invoke_success():
    r = add.invoke(tc("add", a=2, b=3))
    assert r.ok and r.content == "5" and r.call_id == "c1" and r.error_type is None
    assert r.to_message().role == "tool" and r.to_message().tool_call_id == "c1"


def test_lax_coercion_of_numeric_strings():
    # Small models often send "2" for 2. Pydantic's lax mode accepts it, which is what we want.
    assert add.invoke(tc("add", a="2", b=3)).content == "5"


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ({"a": 1}, "b: Field required"),
        ({"a": "two", "b": 1}, "a: Input should be a valid integer"),
        ({"a": 1, "b": 2, "c": 3}, "c: Extra inputs are not permitted"),
    ],
)
def test_invalid_arguments_become_error_results(args, fragment):
    r = add.invoke(tc("add", **args))
    assert not r.ok
    assert r.error_type == "invalid_arguments"
    assert fragment in r.content
    assert r.content.startswith("Error: invalid arguments:")


def test_tool_exception_is_returned_not_raised():
    @tool
    def divide(a: float, b: float) -> float:
        """Divide a by b."""
        return a / b

    r = divide.invoke(tc("divide", a=1, b=0))
    assert not r.ok and r.error_type == "tool_exception"
    assert r.content == "Error: ZeroDivisionError: float division by zero"


def test_agent_stop_escapes_tool_execution():
    @tool
    def expensive() -> str:
        """Spend the budget."""
        raise BudgetExceeded("cost_usd", 1.0, 1.5)

    with pytest.raises(BudgetExceeded):
        expensive.invoke(tc("expensive"))


def test_output_rendering():
    class Hit(BaseModel):
        doc: str
        score: float

    assert render_output(None) == "(no output)"
    assert render_output("raw") == "raw"
    assert render_output({"a": [1, 2]}) == '{"a": [1, 2]}'
    assert render_output(Hit(doc="d", score=0.5)) == '{"doc":"d","score":0.5}'
    assert render_output("é") == "é"


def test_unrenderable_output_is_an_error_result():
    @tool
    def bad() -> float:
        """Return NaN."""
        return math.nan

    @tool
    def opaque() -> object:
        """Return something JSON can't encode."""
        return object()

    for t in (bad, opaque):
        r = t.invoke(tc(t.name))
        assert not r.ok and r.error_type == "unrenderable_output"


def test_long_output_is_truncated_with_marker():
    @tool(max_output_chars=200)
    def dump(n: int) -> str:
        """Return n characters."""
        return "x" * n

    r = dump.invoke(tc("dump", n=1000))
    assert r.ok and r.truncated and len(r.content) == 200
    assert r.content.endswith("[truncated 800 of 1000 characters]")
    assert not dump.invoke(tc("dump", n=200)).truncated


def test_nested_model_argument_reaches_function_as_model():
    class Point(BaseModel):
        x: float
        y: float

    seen = []

    @tool
    def norm(p: Point) -> float:
        """Euclidean norm of a point."""
        seen.append(p)
        return math.hypot(p.x, p.y)

    assert norm.invoke(tc("norm", p={"x": 3, "y": 4})).content == "5.0"
    assert isinstance(seen[0], Point)


def test_direct_call_validates():
    assert add(a=1, b=2) == 3
    with pytest.raises(ValueError, match="valid integer"):
        add(a="x", b=2)


@pytest.mark.parametrize("name", ["has space", "", "x" * 65, "dot.name"])
def test_bad_names_rejected(name):
    with pytest.raises(ToolDefinitionError, match="must match"):
        tool(lambda: 1, name=name, description="d")


def test_missing_annotation_rejected():
    def f(a) -> int:
        """Doc."""
        return a

    with pytest.raises(ToolDefinitionError, match="needs a type annotation"):
        tool(f)


def test_var_args_rejected():
    def f(*items: int) -> int:
        """Doc."""
        return 0

    def g(**kw: int) -> int:
        """Doc."""
        return 0

    for fn in (f, g):
        with pytest.raises(ToolDefinitionError, match=r"\*args"):
            tool(fn)


def test_positional_only_rejected():
    def f(a: int, /) -> int:
        """Doc."""
        return a

    with pytest.raises(ToolDefinitionError, match="positional-only"):
        tool(f)


def test_missing_description_rejected():
    def nodoc(a: int) -> int:
        return a

    with pytest.raises(ToolDefinitionError, match="needs a description"):
        tool(nodoc)


def test_unresolvable_hint_rejected():
    def f(a: "NoSuchType") -> int:  # noqa: F821
        """Doc."""
        return 1

    with pytest.raises(ToolDefinitionError, match="type hints"):
        tool(f)


def test_explicit_args_model():
    class Args(BaseModel):
        text: str

    t = Tool(lambda text: text.upper(), Args, name="upper", description="Uppercase text.")
    assert t.invoke(tc("upper", text="hi")).content == "HI"


def test_registry():
    @tool
    def echo(text: str) -> str:
        """Echo text."""
        return text

    reg = ToolRegistry([add, echo])
    assert reg.names() == ["add", "echo"] and len(reg) == 2 and "add" in reg
    assert [s.name for s in reg.specs()] == ["add", "echo"]
    assert reg.execute(tc("echo", text="hi")).content == "hi"
    with pytest.raises(ToolDefinitionError, match="already registered"):
        reg.register(add)
    with pytest.raises(TypeError, match="@tool"):
        reg.register(lambda: 1)  # type: ignore[arg-type]

    sub = reg.subset(["echo"])
    assert sub.names() == ["echo"] and "add" not in sub
    with pytest.raises(KeyError, match="unknown tools"):
        reg.subset(["nope"])


def test_unknown_tool_lists_available_ones():
    r = ToolRegistry([add]).execute(tc("multiply", a=1, b=2))
    assert not r.ok and r.error_type == "unknown_tool"
    assert "Available tools: add" in r.content


def test_docstring_args_with_types_in_parens():
    @tool
    def scale(value: float, factor: float = 2.0) -> float:
        """Multiply a value.

        Args:
            value (float): The value to scale.
            factor (float, optional): Multiplier.
                Defaults to 2.

        Returns:
            float: The product.
        """
        return value * factor

    props = scale.spec.parameters["properties"]
    assert props["value"]["description"] == "The value to scale."
    assert props["factor"]["description"] == "Multiplier. Defaults to 2."
    assert scale.spec.description == "Multiply a value."


def test_empty_registry_says_so():
    r = ToolRegistry().execute(tc("anything"))
    assert r.content.endswith("Available tools: (none)")


def test_call_with_unparseable_arguments_is_reported_without_running_the_tool():
    from mas.messages import ToolCall

    ran = []

    @tool
    def noisy(x: int) -> int:
        """Record that it ran."""
        ran.append(x)
        return x

    r = noisy.invoke(ToolCall(id="c", name="noisy", arguments_error="the JSON object is cut off"))
    assert (r.ok, r.error_type) == (False, "malformed_arguments")
    assert "cut off" in r.content and "Send them again" in r.content and ran == []
