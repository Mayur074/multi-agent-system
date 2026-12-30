"""Chat Completions backend for OpenAI and for servers that copy its API (vLLM, Ollama).

One class covers all three because they share the wire format; they differ in
details this backend smooths over:

- tool-call ``arguments`` arrive as a JSON string, which small models sometimes
  get wrong; it goes through `parse_arguments` and the fixes are recorded on
  the `ToolCall`;
- some servers return tool calls with an empty or missing ``id``; a stable id
  is made up so tool results can still be matched to calls;
- vLLM can report ``finish_reason="stop"`` on a turn that has tool calls; the
  presence of tool calls wins;
- without a server-side tool parser, Qwen-family models write
  ``<tool_call>{...}</tool_call>`` into the reply text. With
  ``parse_text_tool_calls=True`` those blocks become real tool calls.

Speaker names on messages are not sent: OpenAI restricts the ``name`` field to
``[a-zA-Z0-9_-]`` and some compatible servers reject it, and the model doesn't
need it to follow the conversation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from mas.errors import ModelError
from mas.llm.base import ChatParams, ChatResponse, FinishReason, Pricing
from mas.llm.http import HttpChatModel, Transport, api_key_from_env
from mas.llm.repair import ParsedArguments, extract_text_tool_calls, parse_arguments
from mas.messages import Message, ToolCall, Usage
from mas.tools.base import ToolSpec

logger = logging.getLogger(__name__)

OPENAI_BASE_URL = "https://api.openai.com/v1"
VLLM_BASE_URL = "http://localhost:8000/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}


class OpenAIChatModel(HttpChatModel):
    """A model behind an OpenAI-compatible ``/chat/completions`` endpoint.

    Args:
        model: The model id the server expects, e.g. "gpt-4o-mini" or "Qwen/Qwen2.5-7B-Instruct".
        base_url: API root ending in ``/v1``.
        api_key: Key to send. If None, read from `api_key_env`; if that is None
            too, no Authorization header is sent (local servers).
        provider: Prefix for `name` in traces and results, e.g. "vllm".
        max_tokens_field: OpenAI's newer models want ``max_completion_tokens``.
        parse_text_tool_calls: Turn ``<tool_call>`` blocks in reply text into tool calls.
        extra_body: Merged into every request (server-specific options).
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        provider: str = "openai",
        pricing: Pricing | None = None,
        timeout_s: float = 120.0,
        transport: Transport | None = None,
        max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
        parse_text_tool_calls: bool = False,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        if not model:
            raise ValueError("model must be non-empty")
        headers: dict[str, str] = {}
        if api_key is not None or api_key_env is not None:
            key = api_key_from_env(api_key_env or "OPENAI_API_KEY", api_key)
            headers["Authorization"] = f"Bearer {key}"
        super().__init__(
            name=f"{provider}:{model}",
            url=base_url.rstrip("/") + "/chat/completions",
            headers=headers,
            pricing=pricing,
            timeout_s=timeout_s,
            transport=transport,
        )
        self.model = model
        self.max_tokens_field = max_tokens_field
        self.parse_text_tool_calls = parse_text_tool_calls
        self.extra_body = dict(extra_body or {})

    @classmethod
    def vllm(cls, model: str, base_url: str | None = None, **kwargs: Any) -> OpenAIChatModel:
        """A model served by vLLM's OpenAI-compatible server. No key unless one is passed."""
        kwargs.setdefault("api_key_env", None)
        return cls(
            model,
            base_url=base_url or os.environ.get("MAS_VLLM_BASE_URL", VLLM_BASE_URL),
            provider="vllm",
            **kwargs,
        )

    @classmethod
    def ollama(cls, model: str, base_url: str | None = None, **kwargs: Any) -> OpenAIChatModel:
        """A model served by Ollama's OpenAI-compatible endpoint. No key needed."""
        kwargs.setdefault("api_key_env", None)
        kwargs.setdefault("parse_text_tool_calls", True)
        return cls(
            model,
            base_url=base_url or os.environ.get("MAS_OLLAMA_BASE_URL", OLLAMA_BASE_URL),
            provider="ollama",
            **kwargs,
        )

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        params: ChatParams | None = None,
    ) -> ChatResponse:
        """One Chat Completions call."""
        params = params or ChatParams()
        data, _ = self._post(self.build_request(messages, tools, params))
        return self.parse_response(data, tools_offered=bool(tools))

    def build_request(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], params: ChatParams
    ) -> dict[str, Any]:
        """The JSON payload for one call. Public so tests can check the wire format."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [to_openai_message(m) for m in messages],
            "temperature": params.temperature,
            self.max_tokens_field: params.max_tokens,
        }
        if params.seed is not None:
            payload["seed"] = params.seed
        if tools and params.tool_choice != "none":
            payload["tools"] = [t.to_openai() for t in tools]
            payload["tool_choice"] = params.tool_choice
            if not params.parallel_tool_calls:
                payload["parallel_tool_calls"] = False
        payload.update(self.extra_body)
        return payload

    def parse_response(self, data: Mapping[str, Any], *, tools_offered: bool) -> ChatResponse:
        """A `ChatResponse` from a decoded Chat Completions body."""
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelError(f"{self.name}: response has no choices")
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if not isinstance(content, str):
            # Content parts (a list of {"type": "text", ...}): keep the text.
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        seed = str(data.get("id") or content)
        calls = [
            _tool_call(raw, i, seed, self.name) for i, raw in enumerate(msg.get("tool_calls") or [])
        ]
        if not calls and tools_offered and self.parse_text_tool_calls and "<tool_call>" in content:
            content, found = extract_text_tool_calls(content)
            calls = [_from_parsed(name, p, _synth_id(seed, i)) for i, (name, p) in enumerate(found)]
        calls = _unique_ids(calls, seed)
        raw_finish = choice.get("finish_reason")
        finish: FinishReason | None = _FINISH.get(raw_finish) if raw_finish else None
        if calls and finish != "length":
            finish = "tool_calls"
        elif not calls and finish == "tool_calls":
            finish = "stop"
        usage = data.get("usage") or {}
        n_in = int(usage.get("prompt_tokens") or 0)
        n_out = int(usage.get("completion_tokens") or 0)
        if not usage:
            logger.warning(
                "%s: response has no usage; token budgets can't see this call", self.name
            )
        return ChatResponse(
            message=Message.assistant(content, calls),
            usage=Usage(
                input_tokens=n_in, output_tokens=n_out, cost_usd=self.pricing.cost(n_in, n_out)
            ),
            finish_reason=finish,
            model=str(data.get("model") or self.model),
        )


def to_openai_message(m: Message) -> dict[str, Any]:
    """One message in Chat Completions form."""
    if m.role == "tool":
        return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
    if m.role == "assistant" and m.tool_calls:
        return {
            "role": "assistant",
            "content": m.content or None,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ],
        }
    return {"role": m.role, "content": m.content}


def _tool_call(raw: Any, index: int, seed: str, model_name: str) -> ToolCall:
    if not isinstance(raw, dict):
        raise ModelError(f"{model_name}: tool call {index} is not an object")
    fn = raw.get("function") or {}
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ModelError(f"{model_name}: tool call {index} has no function name")
    call_id = raw.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = _synth_id(seed, index)
    return _from_parsed(name, parse_arguments(fn.get("arguments")), call_id)


def _from_parsed(name: str, parsed: ParsedArguments, call_id: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        name=name,
        arguments=parsed.arguments,
        repairs=parsed.repairs,
        arguments_error=parsed.error,
    )


def _unique_ids(calls: list[ToolCall], seed: str) -> list[ToolCall]:
    # Some servers number calls "call_0" per request or repeat one id; results
    # must map to calls one to one, so repeats get fresh ids.
    seen: set[str] = set()
    out = []
    for i, c in enumerate(calls):
        if c.id in seen:
            c = c.model_copy(update={"id": _synth_id(seed + "\x00dup", i)})
        seen.add(c.id)
        out.append(c)
    return out


def _synth_id(seed: str, index: int) -> str:
    # Deterministic, so a cached or replayed response gets the same ids.
    return "call_" + hashlib.sha256(f"{seed}\x00{index}".encode()).hexdigest()[:16]
