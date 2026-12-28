"""A single tool-using agent: the loop every role in the system is built on.

The loop is the standard one: send the conversation and the tool specs, run any
tool calls the model asks for, append the results, repeat until the model
answers without calling a tool or a budget runs out. It is also the
single-agent baseline in the experiments, so it is kept deliberately plain:
the multi-agent system must beat this with the same model and tools.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mas.budget import Budget, BudgetTracker, BudgetUsage
from mas.errors import BudgetExceeded, ModelError
from mas.llm.base import ChatModel, ChatParams
from mas.messages import Message
from mas.tools.base import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

StopReason = Literal["final_answer", "budget", "error"]
DEFAULT_BUDGET = Budget(max_steps=10)


class AgentResult(BaseModel):
    """Everything one agent run produced, for scoring, tracing and failure analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: str
    answer: str | None
    stop_reason: StopReason
    messages: tuple[Message, ...]
    tool_results: tuple[ToolResult, ...]
    usage: BudgetUsage
    # Set when stop_reason is "budget" (which limit) or "error" (the message).
    detail: str | None = None
    # The final answer hit max_tokens, so it may be cut off.
    truncated: bool = False

    @property
    def ok(self) -> bool:
        """True when the agent produced an answer on its own terms."""
        return self.stop_reason == "final_answer"


class ToolAgent:
    """A model, a system prompt and the tools it may call."""

    def __init__(
        self,
        model: ChatModel,
        *,
        name: str = "agent",
        system_prompt: str = "You are a helpful assistant. Use the tools when they help.",
        tools: ToolRegistry | None = None,
        params: ChatParams | None = None,
    ) -> None:
        self.model = model
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools or ToolRegistry()
        self.params = params or ChatParams()

    def run(self, task: str, budget: Budget | BudgetTracker | None = None) -> AgentResult:
        """Work on `task` until a final answer or a budget stop.

        `budget` may be a `Budget` (a fresh tracker is made) or a tracker shared
        with other agents. Model failures (`ModelError`) end the run with
        `stop_reason="error"`; other exceptions are bugs and propagate.
        """
        tracker = (
            budget if isinstance(budget, BudgetTracker) else BudgetTracker(budget or DEFAULT_BUDGET)
        )
        messages: list[Message] = [Message.system(self.system_prompt), Message.user(task)]
        results: list[ToolResult] = []
        specs = self.tools.specs() if self.params.tool_choice != "none" else []

        def finish(
            stop: StopReason,
            answer: str | None = None,
            detail: str | None = None,
            truncated: bool = False,
        ) -> AgentResult:
            return AgentResult(
                agent=self.name,
                answer=answer,
                stop_reason=stop,
                messages=tuple(messages),
                tool_results=tuple(results),
                usage=tracker.snapshot(),
                detail=detail,
                truncated=truncated,
            )

        try:
            while True:
                tracker.begin_step()
                response = self.model.chat(messages, specs, self._capped_params(tracker))
                tracker.record_usage(response.usage)
                reply = response.message
                messages.append(reply.model_copy(update={"name": self.name}))
                if not reply.tool_calls:
                    truncated = response.finish_reason == "length"
                    if truncated:
                        logger.warning("%s: final answer hit max_tokens", self.name)
                    return finish("final_answer", reply.content, truncated=truncated)
                for tool_call in reply.tool_calls:
                    tracker.begin_tool_call()
                    result = self.tools.execute(tool_call)
                    results.append(result)
                    messages.append(result.to_message())
        except BudgetExceeded as exc:
            logger.info("%s stopped: %s", self.name, exc)
            return finish("budget", detail=exc.resource)
        except ModelError as exc:
            logger.warning("%s: model error: %s", self.name, exc)
            return finish("error", detail=f"{type(exc).__name__}: {exc}")

    def _capped_params(self, tracker: BudgetTracker) -> ChatParams:
        remaining = tracker.remaining_tokens()
        if remaining is None or remaining >= self.params.max_tokens:
            return self.params
        return self.params.model_copy(update={"max_tokens": max(1, remaining)})
