"""The orchestrator: get a typed plan from the planner, run it step by step, re-plan on failure.

One question runs like this:

1. **Plan.** The planner agent saves a `Plan` through `plan_tool`, which
   refuses plans that don't fit the team or the `PlanLimits`. If the planner's
   turn ends without a saved plan, it gets another attempt with the reason,
   up to `max_step_attempts`.
2. **Execute.** Steps run in dependency order (`Plan.order()`), one agent turn
   each. A step's task names the question, the whole plan, the step itself,
   and the replies of the steps it depends on. A step is done when the agent
   finished on its own terms *and* met its role's output contract (wrote one
   of `must_write` to the board during the turn). A step that misses its
   contract or trips the loop guardrail is retried once with the reason; a
   step that ran out of budget or hit a model error is not, since the same
   turn would fail the same way.
3. **Re-plan.** A failed step fails the plan. The planner is told which step
   failed and why and what is already done, and its new plan may not repeat
   the failed one (`repeated_plan`). Evidence and drafts from earlier plans
   stay on the board, so a re-plan only needs the missing work. At most
   `max_replans` new plans.
4. **Finish.** The orchestrator (code, not a model) writes `final_answer` from
   the draft, unless the critic's latest verdict on the *current* draft is
   "revise" or "reject". A verdict recorded before the draft last changed is
   stale and ignored. Day 7 turns a negative verdict into a bounded revise
   loop; until then the run ends as "unverified".

Stopping rules, checked before every agent turn: the run budget (the root
tracker), `max_step_runs` agent turns across all plans, and `max_replans`.
Each role spends from its own share of the run budget across all its steps
(one child tracker per role per question), so a re-plan can't reset a role's
spending.

Steps run sequentially for now. The plan's dependency graph already says
which steps could run in parallel; running them so is a later change that
the board (thread-safe) and the trackers allow.

Trace layout: one `run` span per question; inside it a `custom` span per
planning turn (`plan`) and per step (`step:s2`), each holding the agent span,
plus state snapshots after the plan and after every finished step.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from mas.agent import AgentResult, StopReason
from mas.blackboard import Blackboard, blackboard_tools
from mas.budget import Budget, BudgetTracker, BudgetUsage
from mas.bus import MessageBus, bus_tools
from mas.errors import BudgetExceeded, ConfigError
from mas.guardrails import LoopPolicy, missing_outputs
from mas.llm.base import ChatModel, ChatParams
from mas.plan import Plan, PlanLimits, PlanStep, plan_tool
from mas.retry import RetryPolicy
from mas.roles import ORCHESTRATOR, RoleConfig, TeamConfig, build_agent, role_tracker
from mas.team import TaskState, new_board
from mas.tools.base import Tool, ToolRegistry
from mas.tracing.spans import Tracer

logger = logging.getLogger(__name__)

TeamStop = Literal["answered", "unverified", "no_answer", "no_plan", "failed", "budget"]
StepStatus = Literal["done", "failed"]
PLAN_STEP_ID = "plan"
_NO_TRACE = Tracer()
# Agent stops worth one more try with feedback: the same turn may go differently.
_RETRYABLE: frozenset[StopReason] = frozenset({"final_answer", "guardrail"})


class StepRecord(BaseModel):
    """One agent turn: a planning turn (`step_id="plan"`) or a plan step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_index: NonNegativeInt  # which plan this turn belongs to (planning turns: the one made)
    step_id: str
    role: str
    attempt: int
    status: StepStatus
    agent_stop: StopReason
    answer: str | None
    # Why the turn failed: the agent's own detail, or the missed output contract.
    detail: str | None = None
    usage: BudgetUsage


class TeamResult(BaseModel):
    """Everything one question produced: the answer, the plans, every turn and the state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    answer: str | None
    stop_reason: TeamStop
    detail: str | None = None
    plans: tuple[Plan, ...]
    steps: tuple[StepRecord, ...]
    state: TaskState
    state_version: NonNegativeInt
    messages: NonNegativeInt
    usage: BudgetUsage

    @property
    def replans(self) -> int:
        """Plans made after the first one."""
        return max(0, len(self.plans) - 1)

    @property
    def ok(self) -> bool:
        """True when the run produced a final answer."""
        return self.stop_reason == "answered"


class _Outcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["done", "failed", "budget", "limit"]
    detail: str | None = None


class Orchestrator:
    """Runs one team on one question at a time.

    `models` is one chat model for every role, or a mapping from role name to
    model (tests give each role its own scripted model). `planner` names the
    role that plans; every other role can be assigned steps.
    """

    def __init__(
        self,
        team: TeamConfig,
        models: ChatModel | Mapping[str, ChatModel],
        registry: ToolRegistry,
        *,
        planner: str = "planner",
        limits: PlanLimits | None = None,
        loop_policy: LoopPolicy | None = None,
        default_params: ChatParams | None = None,
        retry: RetryPolicy | None = None,
        tracer: Tracer | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if planner not in team.names:
            raise ConfigError(f"planner role {planner!r} is not on the team {team.names}")
        if isinstance(models, Mapping):
            missing = [n for n in team.names if n not in models]
            if missing:
                raise ConfigError(f"no model for roles {missing}")
        self.team = team
        self.models = models
        self.registry = registry
        self.planner = planner
        self.assignable = [n for n in team.names if n != planner]
        if not self.assignable:
            raise ConfigError("the team needs at least one role besides the planner")
        self.limits = limits or PlanLimits()
        self.loop_policy = loop_policy if loop_policy is not None else LoopPolicy()
        self.default_params = default_params
        self.retry = retry
        self.tracer = tracer or _NO_TRACE
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._clock = clock
        # Fail at setup, not on question 1 of 500.
        team.check(registry, new_board("setup check").policy)

    # ---- public ----

    def run(
        self,
        question: str,
        budget: Budget | BudgetTracker,
        *,
        board: Blackboard[TaskState] | None = None,
    ) -> TeamResult:
        """Answer `question` within `budget`. Pass `board` to inspect it afterwards."""
        root = budget if isinstance(budget, BudgetTracker) else BudgetTracker(budget)
        board = board or new_board(question, tracer=self.tracer, clock=self._clock)
        run = _Run(self, question, root, board, self.team.bus(clock=self._clock))
        tr = self.tracer
        with tr.span("run", "team", question=tr.content(question), roles=self.team.names) as span:
            board.trace_snapshot("start")
            result = run.execute()
            span.set(
                stop_reason=result.stop_reason,
                detail=result.detail,
                answer=tr.content(result.answer),
                plans=len(result.plans),
                step_runs=sum(1 for s in result.steps if s.step_id != PLAN_STEP_ID),
                usage=result.usage,
            )
            if result.stop_reason == "budget":
                span.set_status("stopped", f"budget: {result.detail}")
            elif not result.ok:
                span.set_status("error", f"{result.stop_reason}: {result.detail}")
            return result

    def model_for(self, role: str) -> ChatModel:
        """The chat model that plays `role`."""
        if isinstance(self.models, Mapping):
            return self.models[role]
        return self.models


class _Run:
    """State for one question. Not reused."""

    def __init__(
        self,
        orch: Orchestrator,
        question: str,
        root: BudgetTracker,
        board: Blackboard[TaskState],
        bus: MessageBus,
    ) -> None:
        self.o = orch
        self.question = question
        self.root = root
        self.board = board
        self.bus = bus
        self.trackers = {r.name: role_tracker(root, r) for r in orch.team.roles}
        self.plans: list[Plan] = []
        self.failed_plans: list[str] = []
        self.records: list[StepRecord] = []
        self.step_runs = 0

    # ---- top level ----

    def execute(self) -> TeamResult:
        feedback: str | None = None
        while True:
            planned = self._plan(feedback)
            if planned.status != "done":
                stop: TeamStop = "budget" if planned.status == "budget" else "no_plan"
                return self._finish(stop, planned.detail)
            plan = self.plans[-1]
            outcome = self._run_plan(plan)
            if outcome.status == "done":
                return self._finalize()
            if outcome.status == "budget":
                return self._finish("budget", outcome.detail)
            if outcome.status == "limit":  # a re-plan would need more step runs
                return self._finish("failed", outcome.detail)
            self.failed_plans.append(plan.fingerprint())
            if len(self.plans) > self.o.limits.max_replans:
                return self._finish(
                    "failed", f"{outcome.detail}; no re-plans left ({self.o.limits.max_replans})"
                )
            feedback = outcome.detail

    # ---- planning ----

    def _plan(self, feedback: str | None) -> _Outcome:
        role = self.o.team.role(self.o.planner)
        reason: str | None = None
        for attempt in range(1, self.o.limits.max_step_attempts + 1):
            try:
                self.root.check()
            except BudgetExceeded as exc:
                return _Outcome(status="budget", detail=exc.resource)
            since = self.board.version
            task = self._planner_task(feedback, reason)
            with self.o.tracer.span(
                "custom", PLAN_STEP_ID, plan_index=len(self.plans), attempt=attempt
            ) as span:
                result, spent = self._turn(role, task, self._planner_tools(role))
                missing = missing_outputs(role.name, ("plan",), self.board.events, since=since)
                # A saved plan is complete by construction (plan_tool checked it), so
                # the turn counts even if the planner ran out of budget before its
                # closing reply. Step turns need both: their writes may be partial.
                ok = not missing
                span.set(ok=ok, agent_stop=result.stop_reason)
            detail = None if ok else _failure(result, missing)
            self._record(len(self.plans), PLAN_STEP_ID, role, attempt, ok, result, spent, detail)
            if ok and self.board.state.plan is not None:  # None only if code cleared it
                self.plans.append(self.board.state.plan)
                self.board.trace_snapshot(f"plan_{len(self.plans) - 1}")
                return _Outcome(status="done")
            if result.stop_reason not in _RETRYABLE:
                break
            reason = detail
        return _Outcome(status="failed", detail=f"the planner did not save a valid plan: {detail}")

    def _planner_tools(self, role: RoleConfig) -> list[Tool]:
        board = self.board
        tools = [t for t in blackboard_tools(board, role.name) if t.name != "set_plan"]
        tools.append(
            plan_tool(
                lambda plan: board.set(role.name, "plan", plan).seq,
                self.o.assignable,
                self.o.limits,
                failed=lambda: self.failed_plans,
            )
        )
        return [*tools, *bus_tools(self.bus, role.name)]

    def _planner_task(self, feedback: str | None, reason: str | None) -> str:
        lines = [f"Question: {self.question}", ""]
        lines.append("Team members you can assign steps to:")
        for name in self.o.assignable:
            lines.append(f"- {name}: {self.o.team.role(name).description}")
        if feedback is not None:
            lines += ["", f"An earlier plan failed: {feedback}"]
            done = self._completed_summary()
            if done:
                lines += ["Already done (its results are on the shared state):", *done]
            lines.append("Plan only the work that is still missing.")
        if reason is not None:
            lines += ["", f"Your last turn did not save a valid plan ({reason}). Call set_plan."]
        return "\n".join(lines)

    # ---- executing ----

    def _run_plan(self, plan: Plan) -> _Outcome:
        plan_index = len(self.plans) - 1
        replies: dict[str, str | None] = {}
        for step in plan.order():
            role = self.o.team.role(step.role)
            reason: str | None = None
            for attempt in range(1, self.o.limits.max_step_attempts + 1):
                if self.step_runs >= self.o.limits.max_step_runs:
                    return _Outcome(
                        status="limit",
                        detail=f"reached the limit of {self.o.limits.max_step_runs} step runs",
                    )
                try:
                    self.root.check()
                except BudgetExceeded as exc:
                    return _Outcome(status="budget", detail=exc.resource)
                self.step_runs += 1
                ok, result, spent, detail = self._run_step(
                    plan, plan_index, step, role, replies, reason
                )
                self._record(plan_index, step.id, role, attempt, ok, result, spent, detail)
                if ok:
                    replies[step.id] = result.answer
                    self.board.trace_snapshot(f"after_{step.id}")
                    break
                reason = detail
                if result.stop_reason not in _RETRYABLE:
                    break
            if step.id not in replies:
                return _Outcome(
                    status="failed", detail=f"step {step.id} ({role.name}) failed: {reason}"
                )
        return _Outcome(status="done")

    def _run_step(
        self,
        plan: Plan,
        plan_index: int,
        step: PlanStep,
        role: RoleConfig,
        replies: Mapping[str, str | None],
        reason: str | None,
    ) -> tuple[bool, AgentResult, BudgetUsage, str | None]:
        since = self.board.version
        self.bus.send(ORCHESTRATOR, role.name, f"{step.id}: {step.instruction}", kind="task")
        tools = [*blackboard_tools(self.board, role.name), *bus_tools(self.bus, role.name)]
        with self.o.tracer.span(
            "custom", f"step:{step.id}", role=role.name, plan_index=plan_index
        ) as span:
            result, spent = self._turn(role, self._step_task(plan, step, replies, reason), tools)
            missing = missing_outputs(role.name, role.must_write, self.board.events, since=since)
            ok = result.ok and not missing
            span.set(ok=ok, agent_stop=result.stop_reason)
            if not ok:
                span.set_status("error", _failure(result, missing))
        return ok, result, spent, None if ok else _failure(result, missing)

    def _step_task(
        self,
        plan: Plan,
        step: PlanStep,
        replies: Mapping[str, str | None],
        reason: str | None,
    ) -> str:
        lines = [
            f"Question: {self.question}",
            "",
            "Team plan:",
            plan.render(),
            "",
            f"Your step ({step.id}): {step.instruction}",
        ]
        if step.depends_on:
            lines += ["", "Results of the steps yours depends on:"]
            for dep in step.depends_on:
                lines.append(f"- {dep}: {replies.get(dep) or '(no reply; see the shared state)'}")
        lines += ["", "Do only your step, and record what you find with your write tools."]
        if reason is not None:
            lines += ["", f"Your previous attempt at this step failed: {reason}"]
        return "\n".join(lines)

    # ---- shared ----

    def _turn(
        self, role: RoleConfig, task: str, extra_tools: list[Tool]
    ) -> tuple[AgentResult, BudgetUsage]:
        """One agent turn for `role`, and what that turn alone spent."""
        tracker = self.trackers[role.name]
        before = tracker.snapshot()
        start = time.perf_counter()
        agent = build_agent(
            role,
            self.o.model_for(role.name),
            self.o.registry,
            extra_tools=extra_tools,
            default_params=self.o.default_params,
            retry=self.o.retry,
            tracer=self.o.tracer,
            sleep=self.o._sleep,
            rng=self.o._rng,
            loop_policy=self.o.loop_policy,
        )
        result = agent.run(task, tracker)
        # The role tracker accumulates over the question, so this turn's spend is the
        # difference; its elapsed_s counts from the tracker's creation, so time the turn.
        spent = _minus(result.usage, before).model_copy(
            update={"elapsed_s": time.perf_counter() - start}
        )
        return result, spent

    def _record(
        self,
        plan_index: int,
        step_id: str,
        role: RoleConfig,
        attempt: int,
        ok: bool,
        result: AgentResult,
        spent: BudgetUsage,
        detail: str | None,
    ) -> None:
        self.records.append(
            StepRecord(
                plan_index=plan_index,
                step_id=step_id,
                role=role.name,
                attempt=attempt,
                status="done" if ok else "failed",
                agent_stop=result.stop_reason,
                answer=result.answer,
                detail=detail,
                usage=spent,
            )
        )

    def _completed_summary(self) -> list[str]:
        out = []
        for r in self.records:
            if r.status == "done" and r.step_id != PLAN_STEP_ID:
                plan = self.plans[r.plan_index]
                out.append(f"- {r.role}: {plan.step(r.step_id).instruction} -> {r.answer or ''}")
        return out

    def _finalize(self) -> TeamResult:
        state = self.board.state
        if state.draft_answer is None:
            return self._finish("no_answer", "the plan finished without a draft answer")
        if state.verdict in ("revise", "reject") and self._verdict_is_current():
            return self._finish("unverified", f"critic verdict {state.verdict!r}: {state.critique}")
        self.board.set(ORCHESTRATOR, "final_answer", state.draft_answer)
        self.board.trace_snapshot("final")
        return self._finish("answered")

    def _verdict_is_current(self) -> bool:
        last: dict[str, int] = {}
        for e in self.board.events:
            last[e.field] = e.seq
        return last.get("verdict", 0) > last.get("draft_answer", 0)

    def _finish(self, stop: TeamStop, detail: str | None = None) -> TeamResult:
        if stop != "answered":
            logger.info("team stopped (%s): %s", stop, detail)
        return TeamResult(
            question=self.question,
            answer=self.board.state.final_answer,
            stop_reason=stop,
            detail=detail,
            plans=tuple(self.plans),
            steps=tuple(self.records),
            state=self.board.state,
            state_version=self.board.version,
            messages=len(self.bus.history),
            usage=self.root.snapshot(),
        )


def _failure(result: AgentResult, missing: list[str]) -> str:
    if result.stop_reason == "final_answer":
        return (
            f"the turn ended without writing any of {missing} to the shared state "
            "(use your write tools)"
        )
    if result.stop_reason == "budget":
        return f"{result.agent} ran out of its budget ({result.detail})"
    return f"{result.stop_reason}: {result.detail}"


def _minus(a: BudgetUsage, b: BudgetUsage) -> BudgetUsage:
    return BudgetUsage(
        steps=max(0, a.steps - b.steps),
        tool_calls=max(0, a.tool_calls - b.tool_calls),
        input_tokens=max(0, a.input_tokens - b.input_tokens),
        output_tokens=max(0, a.output_tokens - b.output_tokens),
        cost_usd=max(0.0, a.cost_usd - b.cost_usd),
        elapsed_s=max(0.0, a.elapsed_s - b.elapsed_s),
        retries=max(0, a.retries - b.retries),
    )
