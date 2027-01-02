"""Agent roles as data: prompt, tool names, budget share and message routes per role.

A role is configuration, not a class. Every role runs the same `ToolAgent`
loop; what differs is the system prompt, which tools it gets, what share of the
run budget it may spend, and whom it may message. Keeping roles as validated
data means a team can be written to JSON next to an experiment's results, and
the single-agent baseline and the team are provably built from the same parts.

`TeamConfig.check()` cross-checks a team against a tool registry and a
blackboard write policy before anything runs, and reports every problem at
once: a typo in a tool name should fail at setup, not as an
`unknown_tool` error in the middle of a 500-question experiment.

Budget shares split each cap of the run budget (see `share_budget`). The
shares may sum to less than 1, which leaves headroom for the orchestrator and
re-plans; the root tracker still enforces the run total, because every role's
tracker is a child of it.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mas.agent import ToolAgent
from mas.blackboard import WritePolicy
from mas.budget import Budget, BudgetTracker
from mas.bus import BROADCAST, MessageBus
from mas.errors import ConfigError
from mas.guardrails import LoopPolicy
from mas.llm.base import ChatModel, ChatParams
from mas.retry import RetryPolicy
from mas.tools.base import Tool, ToolRegistry
from mas.tracing.spans import Tracer

ORCHESTRATOR = "orchestrator"
_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
# Float slack for "shares sum to at most 1" and for flooring integer caps:
# 0.29 * 100 is 28.999999999999996 in binary floating point.
_EPS = 1e-9


class RoleConfig(BaseModel):
    """One role: what it is told, what it may call, and how much it may spend."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=_NAME_PATTERN)
    description: str = Field(min_length=1, description="one line, for humans and the planner")
    system_prompt: str = Field(min_length=1)
    tools: tuple[str, ...] = ()
    budget_share: float = Field(gt=0, le=1)
    params: ChatParams | None = Field(None, description="decoding overrides for this role")
    must_write: tuple[str, ...] = Field(
        (), description="state fields this role must write in each turn (any one is enough)"
    )

    @model_validator(mode="after")
    def _check(self) -> RoleConfig:
        if self.name == ORCHESTRATOR:
            raise ValueError(f"{ORCHESTRATOR!r} is reserved for the orchestrator")
        dupes = sorted({t for t in self.tools if self.tools.count(t) > 1})
        if dupes:
            raise ValueError(f"role {self.name!r} lists tools twice: {dupes}")
        return self


class TeamConfig(BaseModel):
    """A set of roles plus the message routes between them.

    The orchestrator is always a participant (named ``"orchestrator"``) and is
    not a role: it is the code that runs the plan. `routes` maps a sender to
    the participants it may message (``"*"`` allows broadcasts); `None` lets
    everyone message everyone.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    roles: tuple[RoleConfig, ...] = Field(min_length=1)
    routes: dict[str, tuple[str, ...]] | None = None

    @model_validator(mode="after")
    def _check(self) -> TeamConfig:
        names = [r.name for r in self.roles]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate role names: {dupes}")
        total = sum(r.budget_share for r in self.roles)
        if total > 1 + _EPS:
            raise ValueError(f"budget shares sum to {total:g}, more than 1")
        if self.routes is not None:
            known = {ORCHESTRATOR, *names}
            for sender, targets in self.routes.items():
                unknown = sorted(({sender, *targets} - known) - {BROADCAST})
                if unknown:
                    raise ValueError(f"routes name unknown participants: {unknown}")
                if sender in targets:
                    raise ValueError(f"route lets {sender!r} message itself")
        return self

    @property
    def names(self) -> list[str]:
        """Role names, in order."""
        return [r.name for r in self.roles]

    @property
    def participants(self) -> list[str]:
        """Everyone on the bus: the orchestrator, then the roles."""
        return [ORCHESTRATOR, *self.names]

    def role(self, name: str) -> RoleConfig:
        """The role called `name`; KeyError listing the roles if there is none."""
        for r in self.roles:
            if r.name == name:
                return r
        raise KeyError(f"no role {name!r}; roles: {self.names}")

    def check(self, registry: ToolRegistry, policy: WritePolicy | None = None) -> None:
        """Raise `ConfigError` listing every mismatch with the tools and the write policy."""
        problems = []
        for r in self.roles:
            missing = [t for t in r.tools if t not in registry]
            if missing:
                problems.append(f"role {r.name!r} uses unregistered tools {missing}")
            if policy is not None and r.must_write:
                allowed = set(policy.writable_by(r.name))
                cannot = [f for f in r.must_write if f not in allowed]
                if cannot:
                    problems.append(f"role {r.name!r} must write {cannot} but may not")
        if policy is not None:
            strangers = sorted(policy.authors() - set(self.participants))
            if strangers:
                problems.append(f"write policy names writers that aren't on the team: {strangers}")
        if problems:
            raise ConfigError("; ".join(problems))

    def bus(self, *, clock: Callable[[], float] = time.time, **kwargs: int) -> MessageBus:
        """A message bus with this team's participants and routes."""
        return MessageBus(self.participants, routes=self.routes, clock=clock, **kwargs)

    def to_json(self, path: str | Path | None = None) -> str:
        """The config as indented JSON; also written to `path` if given."""
        text = self.model_dump_json(indent=2, exclude_none=True) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> TeamConfig:
        """Load from a JSON file path, or from a JSON string that starts with ``{``."""
        text = str(source)
        if not text.lstrip().startswith("{"):
            text = Path(source).read_text(encoding="utf-8")
        return cls.model_validate(json.loads(text))


def share_budget(total: Budget, share: float) -> Budget:
    """`share` of every cap in `total`. Uncapped resources stay uncapped.

    Integer caps are floored (with float slack, so 0.29 of 100 steps is 29).
    Steps and tokens never drop below 1, since a zero cap isn't a valid
    budget; tool calls and retries may round down to 0, which means the role
    gets none.
    """
    if not 0 < share <= 1:
        raise ValueError(f"share must be in (0, 1], got {share}")

    def floor(cap: int | None, minimum: int) -> int | None:
        return None if cap is None else max(minimum, math.floor(cap * share + _EPS))

    def scale(cap: float | None) -> float | None:
        return None if cap is None else cap * share

    return Budget(
        max_steps=floor(total.max_steps, 1),
        max_tool_calls=floor(total.max_tool_calls, 0),
        max_tokens=floor(total.max_tokens, 1),
        max_cost_usd=scale(total.max_cost_usd),
        max_wall_s=scale(total.max_wall_s),
        max_retries=floor(total.max_retries, 0),
    )


def role_tracker(root: BudgetTracker, role: RoleConfig) -> BudgetTracker:
    """A child of `root` holding `role`'s share of the root budget."""
    return root.child(share_budget(root.budget, role.budget_share))


def build_agent(
    role: RoleConfig,
    model: ChatModel,
    registry: ToolRegistry,
    *,
    extra_tools: Iterable[Tool] = (),
    default_params: ChatParams | None = None,
    retry: RetryPolicy | None = None,
    tracer: Tracer | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    loop_policy: LoopPolicy | None = None,
) -> ToolAgent:
    """A `ToolAgent` for `role`: its prompt, its tool subset, plus `extra_tools`.

    `extra_tools` is for per-run tools bound to this agent, such as
    `blackboard_tools(board, role.name)` and `bus_tools(bus, role.name)`.
    """
    try:
        tools = registry.subset(role.tools)
    except KeyError as exc:
        raise ConfigError(f"role {role.name!r}: {exc.args[0]}") from exc
    for t in extra_tools:
        tools.register(t)
    return ToolAgent(
        model,
        name=role.name,
        system_prompt=role.system_prompt,
        tools=tools,
        params=role.params or default_params,
        retry=retry,
        tracer=tracer,
        sleep=sleep,
        rng=rng,
        loop_policy=loop_policy,
    )
