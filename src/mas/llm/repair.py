"""Turning a model's tool-call argument text into a dict, fixing the mistakes small models make.

Providers return tool-call arguments as a JSON string (OpenAI-compatible APIs)
or an object (Anthropic). Large hosted models almost always send valid JSON;
small open models served through vLLM or Ollama often don't. The common
failures, each handled here and recorded by name in `ParsedArguments.repairs`:

- ``empty``: an empty string for a tool with no required arguments;
- ``double_encoded``: a JSON string whose content is the JSON object;
- ``code_fence``: the object wrapped in a Markdown code fence;
- ``surrounding_text``: prose before or after the object;
- ``trailing_comma``: a comma before a closing brace or bracket;
- ``python_literals``: ``True``, ``False``, ``None`` outside strings;
- ``python_dict``: a Python dict literal (single quotes), read with
  `ast.literal_eval`, which evaluates literals only and never runs code.

What is deliberately not repaired: an object that was cut off (unbalanced
braces, usually because the reply hit ``max_tokens``). Closing it would invent
the end of the arguments, and a tool run on half its input can do the wrong
thing quietly. That case, and anything else unparseable, comes back as an
`error` that the tool layer reports to the model so it can resend.

Repairs only change syntax, never values: every accepted result is a dict that
a strict JSON parser would produce from some valid encoding of the same data.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
# Hermes-style tool calls written into the reply text, as Qwen2.5 and other
# open models do when the server has no tool-call parser enabled.
_TEXT_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_PY_LITERALS = {"True": "true", "False": "false", "None": "null"}


class ParsedArguments(BaseModel):
    """The outcome of parsing one tool call's arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arguments: dict[str, Any] = Field(default_factory=dict)
    repairs: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when `arguments` holds what the model meant to send."""
        return self.error is None


def parse_arguments(raw: str | dict[str, Any] | None) -> ParsedArguments:
    """Parse tool-call arguments, applying the repairs listed in the module docstring."""
    if raw is None:
        return ParsedArguments(repairs=("empty",))
    if isinstance(raw, dict):
        return _accept(raw, ())
    if not isinstance(raw, str):
        return ParsedArguments(error=f"expected a JSON object, got {type(raw).__name__}")
    if not raw.strip():
        return ParsedArguments(repairs=("empty",))

    repairs: list[str] = []
    value, ok = _loads(raw)
    if ok and isinstance(value, str):
        # '"{\"a\": 1}"': the object was encoded twice.
        inner, inner_ok = _loads(value)
        if inner_ok and isinstance(inner, dict):
            return _accept(inner, ("double_encoded",))
    if ok:
        return _accept(value, ())

    text = raw
    fence = _FENCE_RE.match(text)
    if fence:
        text = fence.group(1)
        repairs.append("code_fence")
        value, ok = _loads(text)
        if ok:
            return _accept(value, tuple(repairs))

    span = _outer_object(text)
    if span is None:
        if "{" in text:
            return ParsedArguments(
                error="the JSON object is cut off (unbalanced braces); "
                "the reply may have hit max_tokens"
            )
        return ParsedArguments(error=f"no JSON object found in {_preview(raw)}")
    start, end = span
    if text[:start].strip() or text[end:].strip():
        repairs.append("surrounding_text")
    text = text[start:end]
    value, ok = _loads(text)
    if ok:
        return _accept(value, tuple(repairs))

    fixed, n_commas = _drop_trailing_commas(text)
    if n_commas:
        repairs.append("trailing_comma")
    fixed, n_literals = _json_literals(fixed)
    if n_literals:
        repairs.append("python_literals")
    if n_commas or n_literals:
        value, ok = _loads(fixed)
        if ok:
            return _accept(value, tuple(repairs))

    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    else:
        if isinstance(value, dict) and _json_compatible(value):
            # The JSON-level fixes above didn't apply, so drop their names.
            kept = [r for r in repairs if r not in ("trailing_comma", "python_literals")]
            return _accept(value, (*kept, "python_dict"))
    return ParsedArguments(error=f"not valid JSON: {_preview(raw)}")


def extract_text_tool_calls(content: str) -> tuple[str, list[tuple[str, ParsedArguments]]]:
    """Pull ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` blocks out of reply text.

    Returns the text with the blocks removed and one ``(name, arguments)`` pair
    per block, in order. A block whose name can't be read is left in the text,
    since there is nothing to call.
    """
    calls: list[tuple[str, ParsedArguments]] = []

    def take(match: re.Match[str]) -> str:
        body = parse_arguments(match.group(1))
        name = body.arguments.get("name") if body.ok else None
        if not isinstance(name, str) or not name:
            return match.group(0)
        args = body.arguments.get("arguments", body.arguments.get("parameters", {}))
        if isinstance(args, (str, dict)):
            parsed = parse_arguments(args)
        else:
            parsed = ParsedArguments(
                error=f"arguments must be an object, got {type(args).__name__}"
            )
        if body.repairs:
            parsed = parsed.model_copy(update={"repairs": (*body.repairs, *parsed.repairs)})
        calls.append((name, parsed))
        return ""

    remaining = _TEXT_CALL_RE.sub(take, content)
    return remaining.strip(), calls


def _accept(value: Any, repairs: tuple[str, ...]) -> ParsedArguments:
    if not isinstance(value, dict):
        return ParsedArguments(
            error=f"arguments must be a JSON object, got {_json_type(value)}",
            repairs=repairs,
        )
    return ParsedArguments(arguments=value, repairs=repairs)


def _loads(text: str) -> tuple[Any, bool]:
    try:
        # NaN and Infinity are not JSON; reject them like a strict provider would.
        return json.loads(text, parse_constant=_reject_constant), True
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None, False


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _outer_object(text: str) -> tuple[int, int] | None:
    """Start and end (exclusive) of the first balanced top-level {...}, string-aware."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    quote: str | None = None
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
    return None


def _scan_outside_strings(text: str) -> list[tuple[int, str]]:
    """(index, char) for every character outside double-quoted strings."""
    out: list[tuple[int, str]] = []
    in_str = False
    escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        out.append((i, ch))
    return out


def _drop_trailing_commas(text: str) -> tuple[str, int]:
    outside = _scan_outside_strings(text)
    drop: set[int] = set()
    for k, (i, ch) in enumerate(outside):
        if ch != ",":
            continue
        nxt = next((c for _, c in outside[k + 1 :] if not c.isspace()), None)
        if nxt in ("}", "]"):
            drop.add(i)
    if not drop:
        return text, 0
    return "".join(ch for i, ch in enumerate(text) if i not in drop), len(drop)


def _json_literals(text: str) -> tuple[str, int]:
    outside = {i for i, _ in _scan_outside_strings(text)}
    out: list[str] = []
    count = 0
    i = 0
    while i < len(text):
        replaced = False
        if i in outside and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            for py, js in _PY_LITERALS.items():
                end = i + len(py)
                if text.startswith(py, i) and (
                    end == len(text) or not (text[end].isalnum() or text[end] == "_")
                ):
                    out.append(js)
                    i = end
                    count += 1
                    replaced = True
                    break
        if not replaced:
            out.append(text[i])
            i += 1
    return "".join(out), count


def _json_compatible(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_json_compatible(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_compatible(v) for k, v in value.items())
    return False  # tuples, sets, bytes, complex: not something a JSON tool call can mean


def _json_type(value: Any) -> str:
    if isinstance(value, list):
        return "an array"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if value is None:
        return "null"
    return type(value).__name__


def _preview(text: str, limit: int = 80) -> str:
    return repr(text if len(text) <= limit else text[:limit] + "...")
