"""Run budgets: hard caps on steps, tool calls, tokens, cost and wall time.

A budget is checked *before* work starts (a model call or a tool call), because
that is the only point where stopping saves anything. Token and cost usage is
known only after a call returns, so a run can overshoot its token cap by at most
one call; agents shrink each call's `max_tokens` to what is left, which bounds
the overshoot to the prompt of that last call.

Trackers nest: `tracker.child(Budget(...))` gives a sub-agent its own share,
and everything it spends is also charged to the parent, so a team of agents
can't exceed the run's total even if each stays inside its share.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt

from mas.errors import BudgetExceeded
from mas.messages import Usage


class Budget(BaseModel):
    """Limits for one run or one agent. `None` means no limit on that resource."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int | None = Field(None, gt=0, description="model calls")
    max_tool_calls: int | None = Field(None, ge=0)
    max_tokens: int | None = Field(None, gt=0, description="input plus output tokens")
    max_cost_usd: float | None = Field(None, gt=0)
    max_wall_s: float | None = Field(None, gt=0)

    @classmethod
    def unlimited(cls) -> Budget:
        """No limits. Only sensible in tests: real runs should always cap steps."""
        return cls()


class BudgetUsage(BaseModel):
    """What a tracker has spent so far."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    steps: NonNegativeInt = 0
    tool_calls: NonNegativeInt = 0
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0
    elapsed_s: NonNegativeFloat = 0.0

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens


class BudgetTracker:
    """Counts spending against a `Budget`, and against a parent tracker if there is one."""

    def __init__(
        self,
        budget: Budget,
        *,
        parent: BudgetTracker | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.budget = budget
        self.parent = parent
        self._clock = clock
        self._start = clock()
        self.steps = 0
        self.tool_calls = 0
        self.usage = Usage()

    def child(self, budget: Budget) -> BudgetTracker:
        """A tracker for a sub-agent: its own limits, also charged to this one."""
        return BudgetTracker(budget, parent=self, clock=self._clock)

    @property
    def elapsed_s(self) -> float:
        """Seconds since this tracker was created."""
        return self._clock() - self._start

    def check(self) -> None:
        """Raise `BudgetExceeded` if any limit here or in a parent is already used up."""
        b = self.budget
        if b.max_steps is not None and self.steps >= b.max_steps:
            raise BudgetExceeded("steps", b.max_steps, self.steps)
        if b.max_tokens is not None and self.usage.total_tokens >= b.max_tokens:
            raise BudgetExceeded("tokens", b.max_tokens, self.usage.total_tokens)
        if b.max_cost_usd is not None and self.usage.cost_usd >= b.max_cost_usd:
            raise BudgetExceeded("cost_usd", b.max_cost_usd, self.usage.cost_usd)
        if b.max_wall_s is not None and self.elapsed_s >= b.max_wall_s:
            raise BudgetExceeded("wall_s", b.max_wall_s, self.elapsed_s)
        if self.parent is not None:
            self.parent.check()

    def begin_step(self) -> None:
        """Call before a model call: checks every limit, then counts the step."""
        self.check()
        self._add_step()

    def begin_tool_call(self) -> None:
        """Call before running a tool: checks the tool-call limit and every other limit.

        The step limit counts here too. A tool called after the last allowed model
        step could never have its result read, so running it would only waste time
        (and, for tools with side effects, do something nobody will see).
        """
        self._check_tool_calls()
        self.check()
        self._add_tool_call()

    def record_usage(self, usage: Usage) -> None:
        """Charge the tokens and cost of a finished model call. Never raises."""
        self.usage = self.usage + usage
        if self.parent is not None:
            self.parent.record_usage(usage)

    def remaining_tokens(self) -> int | None:
        """Tokens left before the tightest token cap in the chain, or None if uncapped."""
        caps = []
        t: BudgetTracker | None = self
        while t is not None:
            if t.budget.max_tokens is not None:
                caps.append(t.budget.max_tokens - t.usage.total_tokens)
            t = t.parent
        return max(0, min(caps)) if caps else None

    def snapshot(self) -> BudgetUsage:
        """Current spending of this tracker (not including siblings in the parent)."""
        return BudgetUsage(
            steps=self.steps,
            tool_calls=self.tool_calls,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            cost_usd=self.usage.cost_usd,
            elapsed_s=self.elapsed_s,
        )

    def _check_tool_calls(self) -> None:
        cap = self.budget.max_tool_calls
        if cap is not None and self.tool_calls >= cap:
            raise BudgetExceeded("tool_calls", cap, self.tool_calls)
        if self.parent is not None:
            self.parent._check_tool_calls()

    def _add_step(self) -> None:
        self.steps += 1
        if self.parent is not None:
            self.parent._add_step()

    def _add_tool_call(self) -> None:
        self.tool_calls += 1
        if self.parent is not None:
            self.parent._add_tool_call()
