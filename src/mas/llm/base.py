"""Chat model interface, and a scripted model so every agent runs offline in tests."""

from __future__ import annotations

import itertools
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat

from mas.errors import ModelError, ScriptExhausted
from mas.messages import Message, ToolCall, Usage
from mas.tools.base import ToolSpec

FinishReason = Literal["stop", "tool_calls", "length", "content_filter"]


class ChatParams(BaseModel):
    """Decoding settings for one call. Greedy by default, which is what experiments want."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, gt=0)
    seed: int | None = None
    # "required" forces a tool call (provider support varies); "none" hides the tools.
    tool_choice: Literal["auto", "none", "required"] = "auto"
    parallel_tool_calls: bool = True


class Pricing(BaseModel):
    """USD per million tokens. There is no built-in price table: prices change, configs don't."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_mtok: NonNegativeFloat = 0.0
    output_per_mtok: NonNegativeFloat = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Dollar cost of one call."""
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


class ChatResponse(BaseModel):
    """One model turn: the assistant message plus what it cost."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message: Message
    usage: Usage = Usage()
    finish_reason: FinishReason | None = None
    model: str = ""
    # True when the response came from a `CachedChatModel` instead of the backend.
    cached: bool = False

    def model_post_init(self, __context: Any) -> None:
        if self.message.role != "assistant":
            raise ValueError(
                f"a chat response must hold an assistant message, got {self.message.role!r}"
            )


class ChatModel(ABC):
    """Anything that answers a conversation, optionally with tool calls.

    `name` identifies the model in traces and results, e.g. "openai:gpt-4o-mini".
    Implementations raise `ModelError` for failures that should not be retried.
    """

    name: str = "model"

    @property
    def cache_identity(self) -> str:
        """What a response cache keys this model by. HTTP backends add their endpoint."""
        return self.name

    @abstractmethod
    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        params: ChatParams | None = None,
    ) -> ChatResponse: ...

    def close(self) -> None:  # noqa: B027  (optional hook)
        """Release network or model resources. No-op by default."""


ScriptStep = (
    str
    | Message
    | ChatResponse
    | Exception
    | Callable[[Sequence[Message], Sequence[ToolSpec]], "str | Message | ChatResponse"]
)


class ScriptedChatModel(ChatModel):
    """Replays a fixed list of turns, for deterministic tests of agent logic.

    Each step is one of:
    - a string: a final answer with no tool calls;
    - a `Message` (assistant) or `ChatResponse`: returned as is;
    - an exception instance: raised, to test failure handling;
    - a callable `(messages, tools) -> str | Message | ChatResponse`, for turns
      that depend on what the agent sent (e.g. echoing a tool result).

    Token counts, unless the step is a `ChatResponse` with its own usage, are
    whitespace word counts of the request and the reply: crude but stable, so
    budget tests don't depend on a tokenizer. Every request is kept in `calls`.
    """

    def __init__(
        self,
        steps: Sequence[ScriptStep],
        *,
        name: str = "scripted",
        pricing: Pricing | None = None,
    ) -> None:
        self.steps = list(steps)
        self.name = name
        self.pricing = pricing or Pricing()
        self.calls: list[tuple[list[Message], list[ToolSpec], ChatParams]] = []
        self._next = 0

    @property
    def remaining(self) -> int:
        """Steps not yet used."""
        return len(self.steps) - self._next

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        params: ChatParams | None = None,
    ) -> ChatResponse:
        params = params or ChatParams()
        self.calls.append((list(messages), list(tools), params))
        if self._next >= len(self.steps):
            raise ScriptExhausted(
                f"{self.name}: called {self._next + 1} times "
                f"but the script has {len(self.steps)} steps"
            )
        step = self.steps[self._next]
        self._next += 1
        if isinstance(step, Exception):
            raise step
        if callable(step) and not isinstance(step, (Message, ChatResponse)):
            step = step(messages, tools)
        if isinstance(step, ChatResponse):
            return step
        if isinstance(step, str):
            step = Message.assistant(step)
        if not isinstance(step, Message):
            raise ModelError(f"{self.name}: unsupported script step type {type(step).__name__}")
        n_in = sum(_words(m) for m in messages) + sum(_spec_words(t) for t in tools)
        n_out = _words(step)
        return ChatResponse(
            message=step,
            usage=Usage(
                input_tokens=n_in, output_tokens=n_out, cost_usd=self.pricing.cost(n_in, n_out)
            ),
            finish_reason="tool_calls" if step.tool_calls else "stop",
            model=self.name,
        )


_call_ids = itertools.count(1)


def call(name: str, call_id: str | None = None, /, **arguments: Any) -> ToolCall:
    """Shorthand for scripts: `call("add", a=1, b=2)` is a ToolCall with a fresh id."""
    return ToolCall(id=call_id or f"call_{next(_call_ids)}", name=name, arguments=arguments)


def _words(m: Message) -> int:
    n = len(m.content.split())
    for c in m.tool_calls:
        n += 1 + len(json.dumps(c.arguments).split())
    return n


def _spec_words(t: ToolSpec) -> int:
    return len(t.description.split()) + len(json.dumps(t.parameters).split())
