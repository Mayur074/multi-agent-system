"""Typed tools: built from a Python function, exposed to a model as a JSON schema.

A tool's arguments are a pydantic model generated from the function signature,
so the schema the model sees and the validation applied to what it sends back
come from the same source and can't drift apart.

Failures inside a tool are returned to the model as an error result rather than
raised: a small model that passes a string where an int is expected should get a
message it can act on ("x: Input should be a valid integer") and try again.
Only `AgentStop` (budget stops) escapes, since that is meant to end the run.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from mas.errors import AgentStop, ToolDefinitionError, ToolError
from mas.messages import Message, ToolCall

logger = logging.getLogger(__name__)

# OpenAI's limit; Anthropic's is the same pattern. Checked at definition time so a
# bad name fails in our tests, not as a 400 from a provider mid-run.
_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
DEFAULT_MAX_OUTPUT_CHARS = 8_000


class ToolSpec(BaseModel):
    """What a model is told about a tool: name, description, JSON schema of the arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        """The `tools` entry for OpenAI-compatible chat APIs (OpenAI, vLLM, Ollama)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic(self) -> dict[str, Any]:
        """The `tools` entry for the Anthropic Messages API."""
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}


class ToolResult(BaseModel):
    """The outcome of executing one tool call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    name: str
    ok: bool
    # What the model sees: the rendered output, or an error message it can act on.
    content: str
    # Machine-readable error class for traces and failure analysis, e.g. "invalid_arguments".
    error_type: str | None = None
    duration_s: float = 0.0
    truncated: bool = False

    def to_message(self) -> Message:
        """The tool message that goes back into the conversation."""
        return Message.tool(self.call_id, self.name, self.content)


class Tool:
    """A callable plus the pydantic model that validates its arguments.

    Usually built with the `@tool` decorator; construct directly when the
    arguments model already exists.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        args_model: type[BaseModel],
        *,
        name: str,
        description: str,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        if not _NAME_RE.match(name):
            raise ToolDefinitionError(
                f"tool name {name!r} must match {_NAME_RE.pattern} (letters, digits, _ and -)"
            )
        if not description.strip():
            raise ToolDefinitionError(f"tool {name!r} needs a description; the model reads it")
        if max_output_chars < 100:
            raise ToolDefinitionError(
                f"max_output_chars must be at least 100, got {max_output_chars}"
            )
        self.fn = fn
        self.args_model = args_model
        self.name = name
        self.description = description.strip()
        self.max_output_chars = max_output_chars
        self.spec = ToolSpec(
            name=name, description=self.description, parameters=_clean_schema(args_model)
        )

    def __call__(self, **kwargs: Any) -> Any:
        """Call the underlying function directly, with validation, outside any agent."""
        args = self.args_model.model_validate(kwargs)
        return self.fn(**_as_kwargs(args))

    def __repr__(self) -> str:
        return f"Tool(name={self.name!r})"

    def invoke(self, call: ToolCall) -> ToolResult:
        """Validate the call's arguments, run the tool and render the result.

        Never raises for tool-side problems; `AgentStop` is re-raised.
        """
        start = time.perf_counter()
        if call.arguments_error is not None:
            return self._error(
                call,
                "malformed_arguments",
                f"the arguments could not be parsed ({call.arguments_error}). "
                "Send them again as a single JSON object that matches the tool's schema.",
                start,
            )
        try:
            args = self.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            return self._error(call, "invalid_arguments", _format_validation_error(exc), start)
        try:
            output = self.fn(**_as_kwargs(args))
        except AgentStop:
            raise
        except ToolError as exc:  # the tool chose the error type itself
            return self._error(call, exc.error_type, str(exc), start)
        except Exception as exc:  # a tool bug or bad input: report it to the model
            logger.warning("tool %s raised %s: %s", self.name, type(exc).__name__, exc)
            return self._error(call, "tool_exception", f"{type(exc).__name__}: {exc}", start)
        try:
            text = render_output(output)
        except (TypeError, ValueError) as exc:
            return self._error(
                call, "unrenderable_output", f"could not render output: {exc}", start
            )
        text, truncated = _truncate(text, self.max_output_chars)
        return ToolResult(
            call_id=call.id,
            name=self.name,
            ok=True,
            content=text,
            duration_s=time.perf_counter() - start,
            truncated=truncated,
        )

    def _error(self, call: ToolCall, error_type: str, message: str, start: float) -> ToolResult:
        text, truncated = _truncate(f"Error: {message}", self.max_output_chars)
        return ToolResult(
            call_id=call.id,
            name=self.name,
            ok=False,
            content=text,
            error_type=error_type,
            duration_s=time.perf_counter() - start,
            truncated=truncated,
        )


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> Any:
    """Turn a typed function into a `Tool`. Works as `@tool` or `@tool(name=...)`.

    Every parameter needs a type annotation. Parameter descriptions come from an
    ``Args:`` section in the docstring (Google style) or from
    ``Annotated[int, Field(description=...)]``; the tool description is the
    docstring's text before its first section, unless `description` is given.
    """

    def build(f: Callable[..., Any]) -> Tool:
        args_model = _args_model_from_signature(f)
        doc = inspect.getdoc(f) or ""
        return Tool(
            f,
            args_model,
            name=name or f.__name__,
            description=description if description is not None else _summary(doc),
            max_output_chars=max_output_chars,
        )

    return build(fn) if fn is not None else build


class ToolRegistry:
    """A named set of tools: what one agent is allowed to call."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, t: Tool) -> Tool:
        """Add a tool. Names must be unique."""
        if not isinstance(t, Tool):
            raise TypeError(
                f"expected a Tool, got {type(t).__name__}; decorate the function with @tool"
            )
        if t.name in self._tools:
            raise ToolDefinitionError(f"a tool named {t.name!r} is already registered")
        self._tools[t.name] = t
        return t

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        """Tool names in registration order."""
        return list(self._tools)

    def get(self, name: str) -> Tool:
        """The tool with this name; KeyError if absent."""
        return self._tools[name]

    def specs(self) -> list[ToolSpec]:
        """Specs to send to the model, in registration order."""
        return [t.spec for t in self._tools.values()]

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """A registry with only the named tools, for giving each role a narrower tool set."""
        names = list(names)
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise KeyError(f"unknown tools: {missing}; registered: {self.names()}")
        return ToolRegistry(self._tools[n] for n in names)

    def execute(self, call: ToolCall) -> ToolResult:
        """Run one call. An unknown tool name is an error result, not an exception."""
        t = self._tools.get(call.name)
        if t is None:
            available = ", ".join(self.names()) or "(none)"
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                content=f"Error: unknown tool {call.name!r}. Available tools: {available}",
                error_type="unknown_tool",
            )
        return t.invoke(call)


def render_output(output: Any) -> str:
    """How a tool's return value is shown to the model.

    Strings pass through; pydantic models and JSON-compatible values become JSON;
    `None` becomes an explicit "(no output)" so the model doesn't read silence as failure.
    """
    if output is None:
        return "(no output)"
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    return json.dumps(output, ensure_ascii=False, allow_nan=False)


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    marker = f"\n... [truncated {len(text) - limit} of {len(text)} characters]"
    return text[: limit - len(marker)] + marker, True


def _format_validation_error(exc: ValidationError) -> str:
    # Compact, model-readable form: one line per problem, with the argument path.
    parts = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(arguments)"
        parts.append(f"{loc}: {err['msg']}")
    return "invalid arguments: " + "; ".join(parts)


def _as_kwargs(args: BaseModel) -> dict[str, Any]:
    # Attribute access, not model_dump, so nested pydantic arguments reach the function as models.
    return {field: getattr(args, field) for field in type(args).model_fields}


def _summary(doc: str) -> str:
    # Text before the first "Args:" / "Returns:" / "Raises:" style section.
    lines = []
    for line in doc.splitlines():
        if re.match(r"^\s*(Args|Arguments|Parameters|Returns|Raises|Examples?):\s*$", line):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _param_docs(doc: str) -> dict[str, str]:
    """Descriptions from a Google-style ``Args:`` section, continuation lines joined."""
    out: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for line in doc.splitlines():
        if re.match(r"^\s*(Args|Arguments|Parameters):\s*$", line):
            in_args, current = True, None
            continue
        if not in_args:
            continue
        if re.match(r"^\S.*:\s*$", line):  # next section header at column 0
            break
        m = re.match(r"^\s+(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", line)
        if m and not line.startswith(" " * 8):
            current = m.group(1).lstrip("*")
            out[current] = m.group(2).strip()
        elif current and line.strip():
            out[current] = f"{out[current]} {line.strip()}".strip()
    return out


def _args_model_from_signature(fn: Callable[..., Any]) -> type[BaseModel]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception as exc:
        raise ToolDefinitionError(f"could not resolve type hints of {fn.__name__}: {exc}") from exc
    docs = _param_docs(inspect.getdoc(fn) or "")
    fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ToolDefinitionError(
                f"{fn.__name__}: *args/**kwargs can't be described to a model; name each argument"
            )
        if param.kind is param.POSITIONAL_ONLY:
            raise ToolDefinitionError(f"{fn.__name__}: positional-only parameter {pname!r}")
        if pname not in hints:
            raise ToolDefinitionError(f"{fn.__name__}: parameter {pname!r} needs a type annotation")
        default = ... if param.default is inspect.Parameter.empty else param.default
        description = docs.get(pname)
        field = Field(default, description=description) if description else Field(default)
        fields[pname] = (hints[pname], field)
    model_name = "".join(part.capitalize() for part in fn.__name__.split("_")) + "Args"
    return create_model(  # type: ignore[call-overload, no-any-return]
        model_name, __config__=ConfigDict(extra="forbid"), **fields
    )


def _clean_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema without pydantic's auto-generated titles, which only cost prompt tokens."""
    schema = model.model_json_schema()
    return _strip_titles(schema)  # type: ignore[no-any-return]


def _strip_titles(node: Any, parent_key: str | None = None) -> Any:
    if isinstance(node, Mapping):
        return {
            k: _strip_titles(v, k)
            for k, v in node.items()
            # "title" as a key inside "properties" is a real argument name, keep it.
            if not (k == "title" and parent_key != "properties" and isinstance(v, str))
        }
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node
