"""The benchmark team: its shared state, who may write what, and the four default roles.

State fields and their writers:

| field | mode | writers |
|---|---|---|
| question | fixed at creation | nobody |
| plan | set | planner |
| evidence | append | researcher, coder |
| draft_answer | set | researcher, coder |
| critique, verdict | set | critic |
| final_answer | set once | orchestrator |

The split encodes the checks the experiments rely on: only the critic can
record a verdict, evidence can't be edited or removed once added (so a
revised answer has to be supported by what is already there or by new
evidence), and the final answer is written once, by code, not by a model.

The plan is a typed `mas.plan.Plan` (steps with a role and dependencies). The
planner writes it through `mas.plan.plan_tool`, which checks it against the
team and the plan limits before the board stores it; the board's own schema
check then runs on top.

Each role has an output contract (`must_write`): the planner must set the
plan, the researcher and coder must add evidence or set a draft, and the critic
must record a verdict. The orchestrator checks it from the event log after
every step.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mas.blackboard import Blackboard, FieldRule, WritePolicy
from mas.plan import Plan
from mas.roles import ORCHESTRATOR, RoleConfig, TeamConfig
from mas.tracing.spans import Tracer

Verdict = Literal["accept", "revise", "reject"]


class Evidence(BaseModel):
    """One supporting fact: where it came from and the exact text or result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(
        min_length=1,
        max_length=200,
        description="passage id or title, or 'python' / 'calculator' for a computed result",
    )
    quote: str = Field(
        min_length=1, max_length=2000, description="the exact sentence or the computed output"
    )
    note: str | None = Field(None, max_length=500, description="why it matters, in one line")


class TaskState(BaseModel):
    """What the team knows about one question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1)
    plan: Plan | None = Field(None, description="steps with roles and dependencies")
    evidence: tuple[Evidence, ...] = Field((), max_length=50, description="supporting facts")
    draft_answer: str | None = Field(
        None, min_length=1, max_length=2000, description="the proposed answer"
    )
    critique: str | None = Field(
        None, min_length=1, max_length=2000, description="what is wrong or missing in the draft"
    )
    verdict: Verdict | None = Field(None, description="the critic's decision on the draft")
    final_answer: str | None = Field(None, min_length=1, max_length=2000)

    @model_validator(mode="after")
    def _check(self) -> TaskState:
        if self.verdict is not None and self.draft_answer is None:
            raise ValueError("a verdict needs a draft answer to judge")
        if self.verdict in ("revise", "reject") and self.critique is None:
            raise ValueError(f"verdict {self.verdict!r} needs a critique saying why")
        return self


def default_policy() -> WritePolicy:
    """Write rules for `TaskState` (see the module docstring)."""
    return WritePolicy(
        rules={
            "plan": FieldRule(writers=frozenset({"planner"})),
            "evidence": FieldRule(writers=frozenset({"researcher", "coder"}), mode="append"),
            "draft_answer": FieldRule(writers=frozenset({"researcher", "coder"})),
            "critique": FieldRule(writers=frozenset({"critic"})),
            "verdict": FieldRule(writers=frozenset({"critic"})),
            "final_answer": FieldRule(writers=frozenset({ORCHESTRATOR}), once=True),
        }
    )


def new_board(
    question: str, *, tracer: Tracer | None = None, **kwargs: Any
) -> Blackboard[TaskState]:
    """A fresh blackboard for one question with the default write policy."""
    return Blackboard(TaskState, default_policy(), {"question": question}, tracer=tracer, **kwargs)


_SHARED = (
    "You are one member of a small team answering a question. The team shares a state "
    "(question, plan, evidence, draft answer, critique, verdict) that you can read with "
    "read_state. Write only through your own tools, and keep every write short and specific."
)

PLANNER_PROMPT = f"""{_SHARED}

You are the planner. Read the question and save a plan with set_plan. Each step has an id \
("s1", "s2", ...), the role that does it, one sentence saying what to find or compute, and \
depends_on: the ids of steps whose results it needs. Steps that don't need each other's \
results should not depend on each other. Give lookups to the researcher and arithmetic or \
code to the coder; add a final critic step when there is an answer to check. Use as few \
steps as the question needs (usually 2 to 4). Do not answer the question yourself. If you \
are told an earlier plan failed, plan only the work that is still missing. When the plan is \
saved, reply with one line saying it is ready."""

RESEARCHER_PROMPT = f"""{_SHARED}

You are the researcher. Use search and read to find the passages that answer the plan's \
steps. For every fact you rely on, call add_evidence with the passage title as source and \
the exact sentence as quote. Do not guess: if the passages don't contain a fact, say so. \
When the evidence is enough, write a short answer with set_draft_answer (the answer only, \
not an explanation) and reply with one line saying you are done."""

CODER_PROMPT = f"""{_SHARED}

You are the analyst. Do the arithmetic and data steps with calculator (simple expressions) \
or python (anything longer; print the result). Record each result that the answer depends \
on with add_evidence, source "calculator" or "python", and the printed result as quote. \
Then write the final number or short answer with set_draft_answer, without units unless \
the question asks for them, and reply with one line saying you are done."""

CRITIC_PROMPT = f"""{_SHARED}

You are the critic. Read the question, the evidence and the draft answer. Check that the \
evidence supports the draft and that the draft answers what was asked (right entity, \
right unit, right number). You may re-check facts with search, read and calculator. Then \
record a verdict with set_verdict: "accept" if the draft is correct and supported, \
"revise" if it can be fixed (first explain exactly what to fix with set_critique), \
"reject" if the approach is wrong (also with a critique). Do not rewrite the answer \
yourself. Reply with one line giving your verdict."""


def default_team() -> TeamConfig:
    """Planner, researcher, coder and critic, with 90% of the run budget shared out.

    The remaining 10% is headroom for the orchestrator's own model calls and
    re-plans. Routes: the orchestrator may message anyone or broadcast; every
    role may message the orchestrator; the researcher and coder may message
    each other to hand over facts or ask for a computation.
    """
    return TeamConfig(
        roles=(
            RoleConfig(
                name="planner",
                description="breaks the question into ordered steps",
                system_prompt=PLANNER_PROMPT,
                tools=(),
                budget_share=0.10,
                must_write=("plan",),
            ),
            RoleConfig(
                name="researcher",
                description="finds and quotes supporting passages",
                system_prompt=RESEARCHER_PROMPT,
                tools=("search", "read"),
                budget_share=0.35,
                must_write=("evidence", "draft_answer"),
            ),
            RoleConfig(
                name="coder",
                description="does arithmetic and data steps with the calculator or Python",
                system_prompt=CODER_PROMPT,
                tools=("calculator", "python"),
                budget_share=0.30,
                must_write=("evidence", "draft_answer"),
            ),
            RoleConfig(
                name="critic",
                description="checks the draft against the evidence and the question",
                system_prompt=CRITIC_PROMPT,
                tools=("search", "read", "calculator"),
                budget_share=0.15,
                must_write=("verdict",),
            ),
        ),
        routes={
            ORCHESTRATOR: ("planner", "researcher", "coder", "critic", "*"),
            "planner": (ORCHESTRATOR,),
            "researcher": (ORCHESTRATOR, "coder"),
            "coder": (ORCHESTRATOR, "researcher"),
            "critic": (ORCHESTRATOR,),
        },
    )
