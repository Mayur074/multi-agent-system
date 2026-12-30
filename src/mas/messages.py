"""Chat messages, tool calls and token usage.

These are the provider-neutral types every agent, model backend and trace uses.
Backends translate them to and from OpenAI or Anthropic payloads; nothing above
the backend layer sees a provider's wire format.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, model_validator

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """One function call requested by the model.

    `id` is the provider's call id, echoed back on the tool result so the model
    can match results to calls when it asks for several at once.

    Backends parse the model's argument text into `arguments`. When that text
    needed fixing first (a code fence, a trailing comma), the fixes applied are
    listed in `repairs`. When it could not be parsed at all, `arguments` is
    empty and `arguments_error` says why; the tool layer then returns an error
    result to the model instead of running the tool.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    repairs: tuple[str, ...] = ()
    arguments_error: str | None = None


class Message(BaseModel):
    """One chat turn.

    Rules checked on construction, because a malformed history is rejected by
    providers with errors that are hard to trace back:
    - only assistant messages carry `tool_calls`;
    - tool messages must name the `tool_call_id` they answer;
    - system and user messages must have content.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    # For tool messages: the tool's name. For other roles: an optional speaker name,
    # used when several agents write into one transcript.
    name: str | None = None

    @model_validator(mode="after")
    def _check_role_fields(self) -> Message:
        if self.tool_calls and self.role != "assistant":
            raise ValueError(f"only assistant messages can have tool_calls, got role={self.role!r}")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages need tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError(f"tool_call_id is only valid on tool messages, got role={self.role!r}")
        if self.role in ("system", "user") and not self.content:
            raise ValueError(f"{self.role} messages need content")
        ids = [c.id for c in self.tool_calls]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate tool call ids in one message: {ids}")
        return self

    @classmethod
    def system(cls, content: str) -> Message:
        """A system prompt."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str, name: str | None = None) -> Message:
        """A user (or orchestrator) turn."""
        return cls(role="user", content=content, name=name)

    @classmethod
    def assistant(
        cls, content: str = "", tool_calls: tuple[ToolCall, ...] | list[ToolCall] = ()
    ) -> Message:
        """A model turn, optionally requesting tool calls."""
        return cls(role="assistant", content=content, tool_calls=tuple(tool_calls))

    @classmethod
    def tool(cls, tool_call_id: str, name: str, content: str) -> Message:
        """The result of one tool call, sent back to the model."""
        return cls(role="tool", tool_call_id=tool_call_id, name=name, content=content)


class Usage(BaseModel):
    """Tokens and money spent by one or more model calls. Adds with `+`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )
