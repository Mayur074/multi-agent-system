"""Run-time guardrails: loop detection on tool calls and output contracts for roles.

Loop detection. Small models often get stuck calling the same tool with the
same arguments: searching the same query again after it found nothing, or
re-reading the same passage. A repeat is only a loop if it also brought back
the same result, so the detector keys on (tool, canonical arguments, ok,
result text). That needs no list of "safe to repeat" tools: `read_state` after
someone else wrote to the board returns something new and is not counted,
while the same `search` returning the same passages is.

- At `warn_after` identical outcomes, a note is appended to the tool result
  telling the model it learned nothing new, which is often enough to unstick
  it.
- At `stop_after`, the run stops with `GuardrailTripped("loop", ...)`, which the
  agent reports as `stop_reason="guardrail"`. Stopping early saves the budget
  for a re-plan instead of burning it on the same call.

Output contracts. Each role must leave something on the shared state during
its turn (`RoleConfig.must_write`, any of the listed fields). A role that
answers in prose without writing anything has not done its step, however
confident the prose is; `missing_outputs` finds that from the board's event
log, so the check can't be fooled by the agent's own claims.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mas.blackboard import StateEvent
from mas.errors import GuardrailTripped
from mas.messages import ToolCall
from mas.tools.base import ToolResult

REPEAT_NOTE = (
    "\n\nNote: you made this exact call before and got this exact result. "
    "Repeating it will not give new information; change the arguments or move on."
)


class LoopPolicy(BaseModel):
    """When to warn about and when to stop on repeated identical tool outcomes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    warn_after: int = Field(2, ge=2, description="identical outcomes before the note is added")
    stop_after: int = Field(3, ge=2, description="identical outcomes that stop the run")

    @model_validator(mode="after")
    def _check(self) -> LoopPolicy:
        if self.warn_after > self.stop_after:
            raise ValueError("warn_after can't be larger than stop_after")
        return self


class LoopDetector:
    """Counts identical tool outcomes within one agent run. Make a new one per run."""

    def __init__(self, policy: LoopPolicy | None = None) -> None:
        self.policy = policy or LoopPolicy()
        self._counts: Counter[str] = Counter()

    def observe(self, call: ToolCall, result: ToolResult) -> ToolResult:
        """Record one outcome; return the result (with a note once it repeats).

        Raises `GuardrailTripped` when the same outcome reaches `stop_after`.
        Calls whose arguments could not be parsed are keyed on the raw error,
        so a model repeating the same broken JSON is caught too.
        """
        key = _fingerprint(call, result)
        self._counts[key] += 1
        n = self._counts[key]
        if n >= self.policy.stop_after:
            raise GuardrailTripped(
                "loop",
                f"{call.name} called {n} times with the same arguments and the same result",
            )
        if n >= self.policy.warn_after:
            return result.model_copy(update={"content": result.content + REPEAT_NOTE})
        return result

    @property
    def max_repeats(self) -> int:
        """The highest count of any single outcome so far (1 means no repeats)."""
        return max(self._counts.values(), default=0)


def _fingerprint(call: ToolCall, result: ToolResult) -> str:
    args = (
        json.dumps(call.arguments, sort_keys=True, separators=(",", ":"), default=str)
        if call.arguments_error is None
        else f"!{call.arguments_error}"
    )
    body = json.dumps([call.name, args, result.ok, result.content], separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def missing_outputs(
    author: str,
    must_write: Sequence[str],
    events: Iterable[StateEvent],
    *,
    since: int = 0,
) -> list[str]:
    """The fields in `must_write` if `author` wrote none of them after version `since`.

    Returns an empty list when the contract holds (any one field is enough),
    or when there is no contract.
    """
    if not must_write:
        return []
    wanted = set(must_write)
    for e in events:
        if e.seq > since and e.author == author and e.field in wanted:
            return []
    return list(must_write)
