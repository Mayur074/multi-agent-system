"""Typed plans: steps with an assigned role and dependencies, checked before anything runs.

The planner writes a `Plan` to the shared state through `plan_tool`, whose
argument schema is the plan's own JSON schema with the role field narrowed to
an enum of the roles the planner may assign. A plan is checked in two layers:

- `Plan` itself (pure structure): unique step ids, dependencies that name
  existing steps, no self-dependencies and no cycles. A plan that passes can
  always be run to completion in `order()`.
- `check_plan(plan, team, limits)` (fit to a team): every role exists and is not
  the planner, the plan is no longer or deeper than `PlanLimits` allows, and it
  is not an exact repeat of a plan that already failed.

Depth is the number of steps on the longest dependency chain. A cap on it is
the plan-level version of a max-recursion rule: a small model that plans
twelve strictly sequential steps for a two-hop question is usually lost, and
each extra sequential step adds a full agent turn of latency that parallel
steps would not.

Refusals from `plan_tool` come back to the planner as tool errors with a code
(`invalid_plan`, `plan_too_long`, `plan_too_deep`, `unknown_role`,
`repeated_plan`), so a planner can fix its plan in the same turn, and the
failure tagger can count which rule small models break most.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mas.errors import StateWriteError, ToolError
from mas.tools.base import Tool

_STEP_ID = r"^s[0-9]{1,2}$"


class PlanStep(BaseModel):
    """One unit of work for one role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=_STEP_ID, description='short id, "s1", "s2", ...')
    role: str = Field(min_length=1, description="the team member who does this step")
    instruction: str = Field(
        min_length=1, max_length=400, description="what to find or compute, in one sentence"
    )
    depends_on: tuple[str, ...] = Field(
        (), description="ids of steps whose results this step needs"
    )


class Plan(BaseModel):
    """An acyclic set of steps. Steps may be listed in any order; `order()` sorts them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    steps: tuple[PlanStep, ...] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _check(self) -> Plan:
        ids = [s.id for s in self.steps]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate step ids: {dupes}")
        known = set(ids)
        for s in self.steps:
            if s.id in s.depends_on:
                raise ValueError(f"step {s.id} depends on itself")
            missing = sorted(set(s.depends_on) - known)
            if missing:
                raise ValueError(f"step {s.id} depends on unknown steps {missing}")
            if len(set(s.depends_on)) != len(s.depends_on):
                raise ValueError(f"step {s.id} lists a dependency twice")
        self.order()  # raises on a cycle
        return self

    @classmethod
    def chain(cls, *steps: tuple[str, str]) -> Plan:
        """A strictly sequential plan from (role, instruction) pairs: s1, then s2, ..."""
        return cls(
            steps=tuple(
                PlanStep(
                    id=f"s{i}",
                    role=role,
                    instruction=instruction,
                    depends_on=(f"s{i - 1}",) if i > 1 else (),
                )
                for i, (role, instruction) in enumerate(steps, start=1)
            )
        )

    def step(self, step_id: str) -> PlanStep:
        """The step with this id; KeyError if there is none."""
        for s in self.steps:
            if s.id == step_id:
                return s
        raise KeyError(f"no step {step_id!r}; steps: {[s.id for s in self.steps]}")

    def order(self) -> list[PlanStep]:
        """Steps in an order that respects dependencies (Kahn's algorithm).

        Ties keep the order the planner listed them in, so the run order is
        deterministic and matches what the planner wrote when it is valid.
        Raises `ValueError` naming the steps on a cycle.
        """
        pending = {s.id: set(s.depends_on) for s in self.steps}
        out: list[PlanStep] = []
        while pending:
            ready = [s for s in self.steps if s.id in pending and not pending[s.id]]
            if not ready:
                raise ValueError(f"dependency cycle among steps {sorted(pending)}")
            for s in ready:
                del pending[s.id]
                out.append(s)
            for deps in pending.values():
                deps.difference_update(s.id for s in ready)
        return out

    def depth(self) -> int:
        """Number of steps on the longest dependency chain."""
        level: dict[str, int] = {}
        for s in self.order():
            level[s.id] = 1 + max((level[d] for d in s.depends_on), default=0)
        return max(level.values())

    def ready(self, done: Iterable[str]) -> list[PlanStep]:
        """Steps not in `done` whose dependencies are all in `done`, in listed order."""
        finished = set(done)
        return [
            s
            for s in self.steps
            if s.id not in finished and all(d in finished for d in s.depends_on)
        ]

    def downstream(self, step_id: str) -> set[str]:
        """Ids of every step that depends on `step_id`, directly or not."""
        out: set[str] = set()
        frontier = {step_id}
        while frontier:
            nxt = {s.id for s in self.steps if frontier & set(s.depends_on)} - out
            out |= nxt
            frontier = nxt
        return out

    def fingerprint(self) -> str:
        """A canonical form for spotting a repeated plan: roles, instructions and edges.

        Whitespace and case in instructions are normalised; step ids are
        replaced by each step's position in `order()`, so renumbering the same
        plan doesn't make it new.
        """
        ordered = self.order()
        pos = {s.id: i for i, s in enumerate(ordered)}
        canon = [
            [s.role, " ".join(s.instruction.lower().split()), sorted(pos[d] for d in s.depends_on)]
            for s in ordered
        ]
        return json.dumps(canon, separators=(",", ":"))

    def render(self) -> str:
        """One line per step, for prompts and logs."""
        lines = []
        for s in self.order():
            after = f" (after {', '.join(s.depends_on)})" if s.depends_on else ""
            lines.append(f"{s.id} [{s.role}]{after}: {s.instruction}")
        return "\n".join(lines)


class PlanLimits(BaseModel):
    """Guardrails on plans and on re-planning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(6, ge=1, le=20, description="steps in one plan")
    max_depth: int = Field(4, ge=1, le=20, description="steps on the longest dependency chain")
    max_replans: int = Field(2, ge=0, description="new plans after the first one")
    max_step_attempts: int = Field(
        2, ge=1, description="runs of one step before it counts as failed"
    )
    max_step_runs: int = Field(
        12, ge=1, description="agent runs for plan steps across all plans of one question"
    )

    @model_validator(mode="after")
    def _check(self) -> PlanLimits:
        if self.max_depth > self.max_steps:
            raise ValueError("max_depth can't be larger than max_steps")
        return self


class PlanRejected(ValueError):
    """A plan broke a rule. `code` is snake_case, for the model and the failure tagger."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def check_plan(
    plan: Plan,
    roles: Sequence[str],
    limits: PlanLimits,
    *,
    failed: Iterable[str] = (),
) -> None:
    """Raise `PlanRejected` if `plan` doesn't fit the assignable `roles` or the limits.

    `failed` holds fingerprints of plans that already failed on this question.
    """
    unknown = sorted({s.role for s in plan.steps} - set(roles))
    if unknown:
        raise PlanRejected(
            "unknown_role", f"steps name roles {unknown}; assign each step to one of {list(roles)}"
        )
    if len(plan.steps) > limits.max_steps:
        raise PlanRejected(
            "plan_too_long",
            f"the plan has {len(plan.steps)} steps; use at most {limits.max_steps}",
        )
    depth = plan.depth()
    if depth > limits.max_depth:
        raise PlanRejected(
            "plan_too_deep",
            f"the longest chain of dependent steps is {depth}; keep it to {limits.max_depth} "
            "(steps that don't need each other's results should not depend on each other)",
        )
    if plan.fingerprint() in set(failed):
        raise PlanRejected(
            "repeated_plan",
            "this plan is the same as one that already failed; change the steps or the roles",
        )


def plan_tool(
    write: Callable[[Plan], int],
    roles: Sequence[str],
    limits: PlanLimits,
    *,
    failed: Callable[[], Iterable[str]] = tuple,
) -> Tool:
    """A `set_plan` tool that validates the plan before `write` stores it.

    `write(plan)` stores the plan (normally a blackboard write) and returns the
    new state version. `failed()` returns fingerprints of failed plans at call
    time, since the set grows during a run. The `role` field is an enum of
    `roles` in the schema, so a constrained decoder can't produce an unknown
    role at all.
    """
    if not roles:
        raise ValueError("a plan tool needs at least one assignable role")
    role_list = list(roles)

    def set_plan(plan: dict[str, Any]) -> str:
        try:
            parsed = Plan.model_validate(plan)
        except ValidationError as exc:
            raise ToolError("invalid_plan", _plan_errors(exc)) from exc
        try:
            check_plan(parsed, role_list, limits, failed=failed())
        except PlanRejected as exc:
            raise ToolError(exc.code, str(exc)) from exc
        try:
            version = write(parsed)
        except StateWriteError as exc:
            raise ToolError(exc.code, str(exc)) from exc
        return f"ok: plan with {len(parsed.steps)} steps saved (state version {version})"

    tool = Tool(
        set_plan,
        _PlanArgs,
        name="set_plan",
        description=(
            f"Save the team's plan: 1 to {limits.max_steps} steps, each assigned to one of "
            f"{role_list}. A step that needs another step's result lists it in depends_on. "
            "Replaces any earlier plan."
        ),
    )
    _narrow_roles(tool.spec.parameters, role_list)
    return tool


class _PlanArgs(BaseModel):
    """Tool arguments: the plan as one object, so the schema reads like the state field."""

    model_config = ConfigDict(extra="forbid")

    # A loose dict here, validated inside the tool as a Plan: that way a cycle or an
    # unknown dependency comes back as invalid_plan with the plan's own message,
    # instead of a generic invalid_arguments error.
    plan: dict[str, Any] = Field(
        description="The plan: {'steps': [{'id', 'role', 'instruction', 'depends_on'}, ...]}"
    )


def _narrow_roles(parameters: dict[str, Any], roles: list[str]) -> None:
    # Publish the full Plan schema (with a role enum) in place of the loose dict, so the
    # model sees the real shape. Validation still happens inside the tool.
    schema = Plan.model_json_schema()
    defs = schema.pop("$defs", {})
    step = defs.get("PlanStep", {})
    step.get("properties", {}).get("role", {})["enum"] = roles
    schema["properties"]["steps"]["items"] = step
    _drop_titles(schema)
    parameters["properties"]["plan"] = {
        **schema,
        "description": parameters["properties"]["plan"].get("description", ""),
    }


def _drop_titles(node: Any) -> None:
    if isinstance(node, dict):
        node.pop("title", None)
        for v in node.values():
            _drop_titles(v)
    elif isinstance(node, list):
        for v in node:
            _drop_titles(v)


def _plan_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors(include_url=False)[:5]:
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "the plan is not valid: " + "; ".join(parts)
