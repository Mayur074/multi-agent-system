"""A single tool-using agent: the loop every role in the system is built on.

The loop is the standard one: send the conversation and the tool specs, run any
tool calls the model asks for, append the results, repeat until the model
answers without calling a tool or a budget runs out. It is also the
single-agent baseline in the experiments, so it is kept deliberately plain:
the multi-agent system must beat this with the same model and tools.

Each run is one `agent` span; inside it every model call is a `model_call` span
(retried attempts are events on it) and every tool call a `tool_call` span.
Model calls that fail with a `TransientModelError` are retried under the
agent's `RetryPolicy`, with every retry charged to the run budget.

With a `LoopPolicy`, repeated identical tool outcomes first get a note in the
tool result and then stop the run with `stop_reason="guardrail"` (see
`mas.guardrails`). The baseline experiments run with the same policy as the
team, so neither side gets a guardrail the other lacks.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mas.budget import Budget, BudgetTracker, BudgetUsage
from mas.errors import BudgetExceeded, GuardrailTripped, ModelError
from mas.guardrails import LoopDetector, LoopPolicy
from mas.llm.base import ChatModel, ChatParams, ChatResponse
from mas.messages import Message, ToolCall
from mas.retry import RetryPolicy, call_with_retries
from mas.tools.base import ToolRegistry, ToolResult, ToolSpec
from mas.tracing.spans import ActiveSpan, Tracer

logger = logging.getLogger(__name__)

StopReason = Literal["final_answer", "budget", "guardrail", "error"]
DEFAULT_BUDGET = Budget(max_steps=10)
DEFAULT_RETRY = RetryPolicy()
_NO_TRACE = Tracer()


class AgentResult(BaseModel):
    """Everything one agent run produced, for scoring, tracing and failure analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: str
    answer: str | None
    stop_reason: StopReason
    messages: tuple[Message, ...]
    tool_results: tuple[ToolResult, ...]
    usage: BudgetUsage
    # Set when stop_reason is "budget" (which limit), "guardrail" (rule: what it saw)
    # or "error" (the message).
    detail: str | None = None
    # The final answer hit max_tokens, so it may be cut off.
    truncated: bool = False

    @property
    def ok(self) -> bool:
        """True when the agent produced an answer on its own terms."""
        return self.stop_reason == "final_answer"


class ToolAgent:
    """A model, a system prompt and the tools it may call.

    `tracer` receives the run's spans (none are kept by default). `sleep` and
    `rng` drive retry waits and jitter and exist so tests don't wait.
    """

    def __init__(
        self,
        model: ChatModel,
        *,
        name: str = "agent",
        system_prompt: str = "You are a helpful assistant. Use the tools when they help.",
        tools: ToolRegistry | None = None,
        params: ChatParams | None = None,
        retry: RetryPolicy | None = None,
        tracer: Tracer | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        loop_policy: LoopPolicy | None = None,
    ) -> None:
        self.model = model
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools or ToolRegistry()
        self.params = params or ChatParams()
        self.retry = retry or DEFAULT_RETRY
        self.tracer = tracer or _NO_TRACE
        self._sleep = sleep
        self._rng = rng or random.Random()
        self.loop_policy = loop_policy

    def run(self, task: str, budget: Budget | BudgetTracker | None = None) -> AgentResult:
        """Work on `task` until a final answer or a budget stop.

        `budget` may be a `Budget` (a fresh tracker is made) or a tracker shared
        with other agents. Model failures (`ModelError`) end the run with
        `stop_reason="error"`; other exceptions are bugs and propagate.
        """
        tracker = (
            budget if isinstance(budget, BudgetTracker) else BudgetTracker(budget or DEFAULT_BUDGET)
        )
        tr = self.tracer
        with tr.span(
            "agent",
            self.name,
            task=tr.content(task),
            model=self.model.name,
            tools=self.tools.names(),
        ) as span:
            result = self._loop(task, tracker, span)
            span.set(
                stop_reason=result.stop_reason,
                detail=result.detail,
                answer=tr.content(result.answer),
                truncated=result.truncated,
                usage=result.usage,
            )
            if result.stop_reason == "budget":
                span.set_status("stopped", f"budget: {result.detail}")
            elif result.stop_reason == "guardrail":
                span.set_status("stopped", f"guardrail: {result.detail}")
            elif result.stop_reason == "error":
                span.set_status("error", result.detail)
            return result

    def _loop(self, task: str, tracker: BudgetTracker, span: ActiveSpan) -> AgentResult:
        messages: list[Message] = [Message.system(self.system_prompt), Message.user(task)]
        results: list[ToolResult] = []
        specs = self.tools.specs() if self.params.tool_choice != "none" else []
        loops = LoopDetector(self.loop_policy) if self.loop_policy is not None else None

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
                response = self._model_call(messages, specs, tracker, step=tracker.steps)
                reply = response.message
                messages.append(reply.model_copy(update={"name": self.name}))
                if not reply.tool_calls:
                    truncated = response.finish_reason == "length"
                    if truncated:
                        logger.warning("%s: final answer hit max_tokens", self.name)
                    return finish("final_answer", reply.content, truncated=truncated)
                for tool_call in reply.tool_calls:
                    tracker.begin_tool_call()
                    result = self._tool_call(tool_call)
                    try:
                        if loops is not None:
                            result = loops.observe(tool_call, result)
                    finally:
                        # Kept even when the loop guardrail stops the run, so the
                        # result shows the call that tripped it.
                        results.append(result)
                        messages.append(result.to_message())
        except BudgetExceeded as exc:
            logger.info("%s stopped: %s", self.name, exc)
            return finish("budget", detail=exc.resource)
        except GuardrailTripped as exc:
            logger.info("%s stopped: %s", self.name, exc)
            return finish("guardrail", detail=f"{exc.rule}: {exc.detail}")
        except ModelError as exc:
            logger.warning("%s: model error: %s", self.name, exc)
            return finish("error", detail=f"{type(exc).__name__}: {exc}")

    def _model_call(
        self,
        messages: list[Message],
        specs: list[ToolSpec],
        tracker: BudgetTracker,
        *,
        step: int,
    ) -> ChatResponse:
        tr = self.tracer
        params = self._capped_params(tracker)
        with tr.span(
            "model_call",
            self.model.name,
            step=step,
            messages=len(messages),
            max_tokens=params.max_tokens,
        ) as span:
            response = call_with_retries(
                lambda: self.model.chat(messages, specs, params),
                self.retry,
                tracker=tracker,
                sleep=self._sleep,
                rng=self._rng,
                on_retry=lambda attempt: span.event("retry", **attempt.model_dump()),
            )
            tracker.record_usage(response.usage)
            span.add_usage(response.usage)
            span.set(
                finish_reason=response.finish_reason,
                cached=response.cached,
                output=tr.content(response.message.content),
                tool_calls=[_traced_call(c, tr) for c in response.message.tool_calls],
            )
            return response

    def _tool_call(self, tool_call: ToolCall) -> ToolResult:
        tr = self.tracer
        with tr.span(
            "tool_call",
            tool_call.name,
            call_id=tool_call.id,
            arguments=tr.content(tool_call.arguments),
        ) as span:
            result = self.tools.execute(tool_call)
            span.set(
                ok=result.ok,
                error_type=result.error_type,
                output=tr.content(result.content),
                truncated=result.truncated,
            )
            if not result.ok:
                span.set_status("error", result.error_type)
            return result

    def _capped_params(self, tracker: BudgetTracker) -> ChatParams:
        remaining = tracker.remaining_tokens()
        if remaining is None or remaining >= self.params.max_tokens:
            return self.params
        return self.params.model_copy(update={"max_tokens": max(1, remaining)})


def _traced_call(c: ToolCall, tr: Tracer) -> dict[str, object]:
    # Repair details only when there are some, so ordinary traces stay small.
    out: dict[str, object] = {"id": c.id, "name": c.name, "arguments": tr.content(c.arguments)}
    if c.repairs:
        out["repairs"] = list(c.repairs)
    if c.arguments_error is not None:
        out["arguments_error"] = c.arguments_error
    return out
