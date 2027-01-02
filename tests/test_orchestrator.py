"""The orchestrator: planning, step execution, output contracts, re-planning and stop rules.

Every role is a scripted model, so each test spells out the turns a model
takes. The question and passages are synthetic.
"""

import pytest

from mas import Budget, BudgetTracker, Message
from mas.errors import ConfigError
from mas.guardrails import LoopPolicy
from mas.llm import ScriptedChatModel, call
from mas.orchestrator import PLAN_STEP_ID, Orchestrator
from mas.plan import PlanLimits
from mas.roles import RoleConfig, TeamConfig
from mas.team import default_team, new_board
from mas.tools import (
    Corpus,
    Passage,
    PythonSandbox,
    ToolRegistry,
    calculator,
    corpus_tools,
    python_tool,
)
from mas.tracing import Tracer
from mas.tracing.spans import MemorySink

Q = "How many years after the Kettle Bay lighthouse was built was Ilse Marek born?"
PASSAGES = [
    Passage(id="p0", title="Ilse Marek", sentences=("She was born in Kettle Bay in 1921.",)),
    Passage(id="p1", title="Kettle Bay", sentences=("Its lighthouse was built in 1874.",)),
]


def registry():
    return ToolRegistry([*corpus_tools(Corpus(PASSAGES)), calculator, python_tool(PythonSandbox())])


def step(id, role, instruction, deps=()):
    return {"id": id, "role": role, "instruction": instruction, "depends_on": list(deps)}


PLAN_A = {
    "steps": [
        step("s1", "researcher", "find both years"),
        step("s2", "coder", "subtract the years", ["s1"]),
        step("s3", "critic", "check the answer", ["s2"]),
    ]
}
PLAN_B = {
    "steps": [
        step("s1", "coder", "compute 1921 - 1874 from the evidence"),
        step("s2", "critic", "check the answer", ["s1"]),
    ]
}


def tools(*calls):
    return Message.assistant("", list(calls))


def planner(*plans, done="Plan ready."):
    turns = []
    for p in plans:
        turns += [tools(call("set_plan", plan=p)), done]
    return ScriptedChatModel(turns, name="planner")


EVIDENCE = [
    call("add_evidence", value={"source": "Ilse Marek", "quote": "born in 1921"}),
    call("add_evidence", value={"source": "Kettle Bay", "quote": "built in 1874"}),
]
RESEARCHER = [tools(call("search", query="Ilse Marek born")), tools(*EVIDENCE), "1921 and 1874"]
CODER = [
    tools(call("calculator", expression="1921 - 1874")),
    tools(call("set_draft_answer", value="47")),
    "47",
]
CRITIC_ACCEPT = [tools(call("set_verdict", value="accept")), "accept"]


def models(**overrides):
    base = {
        "planner": planner(PLAN_A),
        "researcher": ScriptedChatModel(RESEARCHER, name="researcher"),
        "coder": ScriptedChatModel(CODER, name="coder"),
        "critic": ScriptedChatModel(CRITIC_ACCEPT, name="critic"),
    }
    base.update(overrides)
    return base


def orch(ms=None, **kwargs):
    return Orchestrator(default_team(), ms or models(), registry(), **kwargs)


BUDGET = Budget(max_steps=60, max_tool_calls=60)

# ---- happy path ----


def test_plan_runs_in_order_and_the_orchestrator_writes_the_final_answer():
    sink = MemorySink()
    ms = models()
    board = new_board(Q)
    r = orch(ms, tracer=Tracer([sink])).run(Q, BUDGET, board=board)
    assert (r.stop_reason, r.answer, r.detail) == ("answered", "47", None)
    assert r.ok and r.replans == 0
    assert [(s.step_id, s.role, s.status) for s in r.steps] == [
        ("plan", "planner", "done"),
        ("s1", "researcher", "done"),
        ("s2", "coder", "done"),
        ("s3", "critic", "done"),
    ]
    assert r.state.final_answer == "47"
    assert board.events[-1].author == "orchestrator"
    assert r.state_version == board.version == 6  # plan, 2 evidence, draft, verdict, final
    assert r.messages == 3  # one task message per step
    # every script was used up: no extra or missing turns
    assert all(m.remaining == 0 for m in ms.values())
    # the coder's task names the plan, its step and its dependency's reply
    coder_task = ms["coder"].calls[0][0][1].content
    assert "Your step (s2): subtract the years" in coder_task
    assert "- s1: 1921 and 1874" in coder_task
    assert "s3 [critic] (after s2): check the answer" in coder_task


def test_per_turn_usage_adds_up_to_the_run_total():
    r = orch().run(Q, BUDGET)
    assert sum(s.usage.steps for s in r.steps) == r.usage.steps == 10
    assert sum(s.usage.tool_calls for s in r.steps) == r.usage.tool_calls
    assert sum(s.usage.input_tokens for s in r.steps) == r.usage.input_tokens
    assert all(s.usage.elapsed_s >= 0 for s in r.steps)


def test_trace_layout():
    sink = MemorySink()
    orch(tracer=Tracer([sink])).run(Q, BUDGET)
    spans = sink.spans
    run = next(s for s in spans if s.kind == "run")
    assert run.attributes["stop_reason"] == "answered"
    assert run.attributes["step_runs"] == 3
    custom = [s.name for s in spans if s.kind == "custom" and not s.name.startswith("state:")]
    assert custom == ["plan", "step:s1", "step:s2", "step:s3"]
    snaps = [s.name for s in spans if s.name.startswith("state:")]
    assert snaps == [
        "state:start",
        "state:plan_0",
        "state:after_s1",
        "state:after_s2",
        "state:after_s3",
        "state:final",
    ]
    by_id = {s.span_id: s for s in spans}
    coder_agent = next(s for s in spans if s.kind == "agent" and s.name == "coder")
    assert by_id[coder_agent.parent_id].name == "step:s2"
    assert {s.trace_id for s in spans} == {run.trace_id}


def test_a_single_model_can_play_every_role():
    turns = [
        tools(call("set_plan", plan={"steps": [step("s1", "coder", "compute")]})),
        "ready",
        tools(call("set_draft_answer", value="47")),
        "47",
    ]
    r = Orchestrator(default_team(), ScriptedChatModel(turns), registry()).run(Q, BUDGET)
    assert (r.stop_reason, r.answer) == ("answered", "47")


# ---- planning failures ----


def test_planner_gets_a_second_attempt_when_it_saves_no_plan():
    p = ScriptedChatModel(["The plan is: search, then subtract.", *planner(PLAN_A).steps])
    r = orch(models(planner=p)).run(Q, BUDGET)
    assert r.stop_reason == "answered"
    first, second = r.steps[:2]
    assert (first.step_id, first.status, first.attempt) == (PLAN_STEP_ID, "failed", 1)
    assert "without writing any of ['plan']" in first.detail
    assert (second.status, second.attempt) == ("done", 2)
    assert "did not save a valid plan" in p.calls[1][0][1].content


def test_planner_fixes_a_refused_plan_in_the_same_turn():
    bad = {"steps": [step("s1", "boss", "do it")]}
    p = ScriptedChatModel(
        [
            tools(call("set_plan", plan=bad)),
            lambda messages, tools_: (
                tools(call("set_plan", plan=PLAN_A))
                if "roles ['boss']" in messages[-1].content
                else "unexpected"
            ),
            "ready",
        ]
    )
    r = orch(models(planner=p)).run(Q, BUDGET)
    assert r.stop_reason == "answered"
    assert r.steps[0].attempt == 1


def test_no_plan_after_every_attempt():
    p = ScriptedChatModel(["no", "still no"])
    r = orch(models(planner=p)).run(Q, BUDGET)
    assert r.stop_reason == "no_plan"
    assert "did not save a valid plan" in r.detail
    assert r.plans == () and len(r.steps) == 2


def test_planner_budget_stop_is_not_retried():
    p = ScriptedChatModel([tools(call("read_state"))] * 5)
    r = orch(models(planner=p)).run(Q, Budget(max_steps=20))
    # planner share is 10% of 20 steps = 2 steps
    assert r.stop_reason == "no_plan"
    assert len(r.steps) == 1
    assert "ran out of its budget (steps)" in r.detail


# ---- step failures and re-planning ----


def test_contract_miss_is_retried_with_the_reason():
    coder = ScriptedChatModel(["The answer is 47.", *CODER], name="coder")
    r = orch(models(coder=coder)).run(Q, BUDGET)
    assert r.stop_reason == "answered"
    miss = next(s for s in r.steps if s.role == "coder")
    assert (miss.status, miss.attempt) == ("failed", 1)
    assert "without writing any of ['evidence', 'draft_answer']" in miss.detail
    assert "Your previous attempt at this step failed" in coder.calls[1][0][1].content


def test_failed_step_triggers_a_replan_that_may_not_repeat_the_plan():
    coder = ScriptedChatModel(["47", "47", *CODER], name="coder")
    p = ScriptedChatModel(
        [
            tools(call("set_plan", plan=PLAN_A)),
            "ready",
            tools(call("set_plan", plan=PLAN_A)),  # refused: repeated_plan
            tools(call("set_plan", plan=PLAN_B)),
            "ready",
        ]
    )
    r = orch(models(planner=p, coder=coder)).run(Q, BUDGET)
    assert (r.stop_reason, r.answer, r.replans) == ("answered", "47", 1)
    assert [x.fingerprint() for x in r.plans] == [
        r.plans[0].fingerprint(),
        r.plans[1].fingerprint(),
    ]
    assert r.plans[1].steps[0].role == "coder"
    replan_task = p.calls[2][0][1].content
    assert "An earlier plan failed: step s2 (coder) failed" in replan_task
    assert "- researcher: find both years -> 1921 and 1874" in replan_task
    assert "repeated_plan" not in replan_task
    # the refusal reached the planner as a tool error
    assert "same as one that already failed" in p.calls[3][0][-1].content
    # the researcher ran once: its evidence carried over
    assert sum(1 for s in r.steps if s.role == "researcher") == 1


def test_no_replans_left():
    coder = ScriptedChatModel(["47", "47"], name="coder")
    r = orch(models(coder=coder), limits=PlanLimits(max_replans=0)).run(Q, BUDGET)
    assert r.stop_reason == "failed"
    assert r.detail.endswith("no re-plans left (0)")
    assert r.answer is None


def test_loop_guardrail_fails_the_attempt_and_the_retry_can_recover():
    looping = [tools(call("search", query="Ilse Marek born"))] * 3
    researcher = ScriptedChatModel([*looping, tools(*EVIDENCE), "done"], name="researcher")
    r = orch(models(researcher=researcher)).run(Q, BUDGET)
    assert r.stop_reason == "answered"
    first = next(s for s in r.steps if s.role == "researcher")
    assert (first.agent_stop, first.status) == ("guardrail", "failed")
    assert first.detail.startswith("guardrail: loop: search called 3 times")


def test_loop_policy_is_configurable():
    looping = [tools(call("search", query="Ilse Marek born"))] * 2
    researcher = ScriptedChatModel([*looping, tools(*EVIDENCE), "done"], name="researcher")
    o = orch(models(researcher=researcher), loop_policy=LoopPolicy(warn_after=2, stop_after=2))
    r = o.run(Q, BUDGET)
    assert next(s for s in r.steps if s.role == "researcher").agent_stop == "guardrail"


def test_a_model_error_is_not_retried():
    from mas.errors import ModelError

    coder = ScriptedChatModel([ModelError("bad request")], name="coder")
    r = orch(models(coder=coder), limits=PlanLimits(max_replans=0)).run(Q, BUDGET)
    coder_turns = [s for s in r.steps if s.role == "coder"]
    assert len(coder_turns) == 1
    assert coder_turns[0].detail == "error: ModelError: bad request"


def test_step_run_limit():
    coder = ScriptedChatModel(["47"] * 10, name="coder")
    p = ScriptedChatModel(
        [
            tools(call("set_plan", plan=PLAN_A)),
            "ready",
            tools(call("set_plan", plan=PLAN_B)),
            "ready",
        ]
    )
    limits = PlanLimits(max_step_runs=3)
    r = orch(models(planner=p, coder=coder), limits=limits).run(Q, BUDGET)
    assert r.stop_reason == "failed"
    assert "limit of 3 step runs" in r.detail
    assert sum(1 for s in r.steps if s.step_id != PLAN_STEP_ID) == 3


# ---- budgets ----


def test_run_budget_stop():
    # Role shares sum to 90% of the run budget, so the run's own cap binds when the
    # run tracker is itself a child of a tighter one (e.g. a whole-experiment budget).
    experiment = BudgetTracker(Budget(max_steps=4))
    root = experiment.child(Budget(max_steps=100))
    r = orch().run(Q, root)
    assert (r.stop_reason, r.detail, r.answer) == ("budget", "steps", None)
    assert experiment.steps == 4


def test_planner_turn_counts_once_the_plan_is_saved():
    # The closing reply fails, but the saved plan was already checked by plan_tool.
    from mas.errors import ModelError

    p = ScriptedChatModel([tools(call("set_plan", plan=PLAN_A)), ModelError("bad request")])
    r = orch(models(planner=p)).run(Q, BUDGET)
    assert r.stop_reason == "answered"
    assert (r.steps[0].status, r.steps[0].agent_stop) == ("done", "error")


def test_role_out_of_budget_fails_the_step_without_a_retry():
    researcher = ScriptedChatModel([tools(call("search", query=f"q{i}")) for i in range(20)])
    r = orch(models(researcher=researcher), limits=PlanLimits(max_replans=0)).run(
        Q, Budget(max_steps=20)
    )
    assert r.stop_reason == "failed"
    turns = [s for s in r.steps if s.role == "researcher"]
    assert len(turns) == 1 and turns[0].usage.steps == 7  # 35% of 20
    assert "researcher ran out of its budget (steps)" in r.detail


def test_role_share_is_kept_across_plans():
    # One tracker per role per question: a re-plan doesn't refill the coder's share.
    root = BudgetTracker(Budget(max_steps=20))
    coder = ScriptedChatModel(
        [tools(call("calculator", expression=f"{i} + 1")) for i in range(10)], name="coder"
    )
    r = orch(models(coder=coder)).run(Q, root)
    coder_steps = sum(s.usage.steps for s in r.steps if s.role == "coder")
    assert coder_steps == 6  # 30% of 20 steps, spent once, across all coder turns
    assert all("ran out of its budget" in s.detail for s in r.steps if s.role == "coder")


# ---- finishing ----


def test_a_current_negative_verdict_leaves_the_answer_unverified():
    critic = ScriptedChatModel(
        [
            tools(call("set_critique", value="the years are swapped")),
            tools(call("set_verdict", value="reject")),
            "reject",
        ]
    )
    r = orch(models(critic=critic)).run(Q, BUDGET)
    assert (r.stop_reason, r.answer) == ("unverified", None)
    assert r.detail == "critic verdict 'reject': the years are swapped"
    assert r.state.draft_answer == "47"


def test_a_verdict_older_than_the_draft_is_ignored():
    plan = {
        "steps": [
            step("s1", "coder", "first draft"),
            step("s2", "critic", "check", ["s1"]),
            step("s3", "coder", "fix the draft", ["s2"]),
        ]
    }
    coder = ScriptedChatModel(
        [
            tools(call("set_draft_answer", value="2795")),
            "2795",
            tools(call("set_draft_answer", value="47")),
            "47",
        ]
    )
    critic = ScriptedChatModel(
        [
            tools(
                call("set_critique", value="added instead of subtracted"),
                call("set_verdict", value="revise"),
            ),
            "revise",
        ]
    )
    r = orch(models(planner=planner(plan), coder=coder, critic=critic)).run(Q, BUDGET)
    assert (r.stop_reason, r.answer) == ("answered", "47")


def test_no_draft_means_no_answer():
    plan = {"steps": [step("s1", "researcher", "find both years")]}
    r = orch(models(planner=planner(plan))).run(Q, BUDGET)
    assert r.stop_reason == "no_answer"


# ---- setup checks ----


def test_setup_errors():
    with pytest.raises(ConfigError, match="planner role 'boss'"):
        orch(planner="boss")
    with pytest.raises(ConfigError, match=r"no model for roles \['critic'\]"):
        orch({k: v for k, v in models().items() if k != "critic"})
    with pytest.raises(ConfigError, match="unregistered tools"):
        Orchestrator(default_team(), models(), ToolRegistry([calculator]))
    solo = TeamConfig(
        roles=(
            RoleConfig(name="planner", description="plans", system_prompt="p", budget_share=0.5),
        )
    )
    with pytest.raises(ConfigError, match="besides the planner"):
        Orchestrator(solo, ScriptedChatModel([]), registry())


def test_team_check_catches_contracts_the_policy_forbids():
    team = default_team()
    critic = team.role("critic").model_copy(update={"must_write": ("draft_answer",)})
    bad = TeamConfig(
        roles=tuple(critic if r.name == "critic" else r for r in team.roles), routes=team.routes
    )
    with pytest.raises(ConfigError, match=r"'critic' must write \['draft_answer'\] but may not"):
        Orchestrator(bad, models(), registry())
