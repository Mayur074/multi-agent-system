"""Anthropic Messages API backend with tool use.

The Messages API differs from Chat Completions in ways that matter for a
multi-agent transcript, and the translation lives here so nothing above the
backend layer has to care:

- the system prompt is a top-level field, not a message. Leading system
  messages are joined into it. A system message later in the conversation
  (an orchestrator note, say) is sent as a user text block marked
  ``[system]``, since the API has nowhere else to put it;
- roles must alternate and tool results are content blocks of a *user* turn,
  so consecutive tool results (from parallel tool calls) and any user text
  after them are merged into one user turn;
- an assistant turn is a list of blocks: text (omitted when empty, which the
  API rejects) followed by ``tool_use`` blocks;
- ``tool_choice`` "required" is ``{"type": "any"}``, and disabling parallel
  calls is a flag on the tool choice;
- ``seed`` has no equivalent and is not sent.

Token usage counts cache writes and cache reads as input tokens. `Pricing`
charges them at the normal input rate, which overstates cost when prompt
caching is on; that is noted rather than modelled until it matters.
Extended-thinking blocks in a response are skipped; this backend does not
send them back, so thinking is not supported across turns.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from mas.errors import ModelError
from mas.llm.base import ChatParams, ChatResponse, FinishReason, Pricing
from mas.llm.http import HttpChatModel, Transport, api_key_from_env
from mas.llm.repair import parse_arguments
from mas.messages import Message, ToolCall, Usage
from mas.tools.base import ToolSpec

logger = logging.getLogger(__name__)

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"

_FINISH: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "content_filter",
}


class AnthropicChatModel(HttpChatModel):
    """A Claude model through the Messages API. The key comes from ``ANTHROPIC_API_KEY``."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = ANTHROPIC_BASE_URL,
        api_key: str | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        pricing: Pricing | None = None,
        timeout_s: float = 120.0,
        transport: Transport | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        if not model:
            raise ValueError("model must be non-empty")
        super().__init__(
            name=f"anthropic:{model}",
            url=base_url.rstrip("/") + "/messages",
            headers={
                "x-api-key": api_key_from_env(api_key_env, api_key),
                "anthropic-version": ANTHROPIC_VERSION,
            },
            pricing=pricing,
            timeout_s=timeout_s,
            transport=transport,
        )
        self.model = model
        self.extra_body = dict(extra_body or {})

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        params: ChatParams | None = None,
    ) -> ChatResponse:
        """One Messages API call."""
        params = params or ChatParams()
        data, _ = self._post(self.build_request(messages, tools, params))
        return self.parse_response(data)

    def build_request(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], params: ChatParams
    ) -> dict[str, Any]:
        """The JSON payload for one call. Public so tests can check the wire format."""
        system, turns = to_anthropic_messages(messages)
        if not turns:
            raise ModelError(f"{self.name}: no user or assistant messages to send")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": turns,
            "max_tokens": params.max_tokens,
            "temperature": min(params.temperature, 1.0),
        }
        if params.temperature > 1.0:
            logger.warning("%s: temperature %.2f capped at 1.0", self.name, params.temperature)
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [t.to_anthropic() for t in tools]
            choice: dict[str, Any] = {
                "auto": {"type": "auto"},
                "required": {"type": "any"},
                "none": {"type": "none"},
            }[params.tool_choice]
            if not params.parallel_tool_calls and params.tool_choice != "none":
                choice["disable_parallel_tool_use"] = True
            payload["tool_choice"] = choice
        payload.update(self.extra_body)
        return payload

    def parse_response(self, data: Mapping[str, Any]) -> ChatResponse:
        """A `ChatResponse` from a decoded Messages API body."""
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ModelError(f"{self.name}: response has no content list")
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in blocks:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "text":
                texts.append(str(block.get("text", "")))
            elif kind == "tool_use":
                calls.append(self._tool_call(block))
            elif kind in ("thinking", "redacted_thinking"):
                continue
            else:
                logger.debug("%s: skipping content block of type %r", self.name, kind)
        raw_stop = data.get("stop_reason")
        finish = _FINISH.get(raw_stop) if isinstance(raw_stop, str) else None
        if calls and finish != "length":
            finish = "tool_calls"
        usage = data.get("usage") or {}
        n_in = sum(
            int(usage.get(k) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        n_out = int(usage.get("output_tokens") or 0)
        return ChatResponse(
            message=Message.assistant("".join(texts), calls),
            usage=Usage(
                input_tokens=n_in, output_tokens=n_out, cost_usd=self.pricing.cost(n_in, n_out)
            ),
            finish_reason=finish,
            model=str(data.get("model") or self.model),
        )

    def _tool_call(self, block: Mapping[str, Any]) -> ToolCall:
        call_id, name = block.get("id"), block.get("name")
        if not (isinstance(call_id, str) and call_id and isinstance(name, str) and name):
            raise ModelError(f"{self.name}: tool_use block without id or name")
        parsed = parse_arguments(block.get("input"))
        return ToolCall(
            id=call_id,
            name=name,
            arguments=parsed.arguments,
            repairs=parsed.repairs,
            arguments_error=parsed.error,
        )


def to_anthropic_messages(messages: Sequence[Message]) -> tuple[str, list[dict[str, Any]]]:
    """Split a transcript into the system prompt and alternating Messages API turns."""
    system_parts: list[str] = []
    turns: list[dict[str, Any]] = []
    leading = True

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})

    for m in messages:
        if m.role == "system":
            if leading:
                system_parts.append(m.content)
            else:
                add("user", [{"type": "text", "text": f"[system] {m.content}"}])
            continue
        leading = False
        if m.role == "user":
            add("user", [{"type": "text", "text": m.content}])
        elif m.role == "tool":
            add(
                "user",
                [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}],
            )
        else:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in m.tool_calls
            )
            if not blocks:
                # An empty assistant turn would be rejected; it carries nothing anyway.
                logger.debug("dropping empty assistant message")
            add("assistant", blocks)
    return "\n\n".join(system_parts), turns
