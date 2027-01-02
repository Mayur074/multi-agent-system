"""Typed plans: structure, ordering, depth, fingerprints, limits and the set_plan tool."""

import json

import pytest
from pydantic import ValidationError

from mas.errors import StateWriteError
from mas.messages import ToolCall
from mas.plan import Plan, PlanLimits, PlanRejected, PlanStep, check_plan, plan_tool
from mas.tools import ToolRegistry

ROLES = ["researcher", "coder", "critic"]


def step(id, role="researcher", instruction=None, deps=()):
    return {"id": id, "role": role, "instruction": instruction or f"do {id}", "depends_on": deps}


def plan(*steps):
    return Plan.model_validate({"steps": list(steps)})


DIAMOND = plan(
    step("s1"),
    step("s2"),
    step("s3", "coder", deps=["s1", "s2"]),
    step("s4", "critic", deps=["s3"]),
)

# ---- structure ----


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([step("s1"), step("s1")], "duplicate step ids"),
        ([step("s1", deps=["s1"])], "depends on itself"),
        ([step("s1", deps=["s9"])], "unknown steps"),
        ([step("s1"), step("s2", deps=["s1", "s1"])], "dependency twice"),
        ([step("s1", deps=["s2"]), step("s2", deps=["s1"])], "cycle"),
        ([step("s1"), step("s2", deps=["s3"]), step("s3", deps=["s2"])], r"cycle.*s2.*s3"),
    ],
)
def test_structural_errors(steps, message):
    with pytest.raises(ValidationError, match=message):
        plan(*steps)


@pytest.mark.parametrize(
    "bad",
    [
        {"steps": []},
        {"steps": [{**step("s1"), "id": "step1"}]},
        {"steps": [{**step("s1"), "instruction": ""}]},
        {"steps": [{**step("s1"), "instruction": "x" * 401}]},
        {"steps": [{**step("s1"), "extra": 1}]},
        {"steps": [step(f"s{i}") for i in range(21)]},
        {"steps": [step("s1")], "notes": "x"},
    ],
)
def test_field_limits(bad):
    with pytest.raises(ValidationError):
        Plan.model_validate(bad)


def test_order_respects_dependencies_and_keeps_listed_order_for_ties():
    p = plan(step("s3", deps=["s1", "s2"]), step("s2"), step("s1"))
    assert [s.id for s in p.order()] == ["s2", "s1", "s3"]
    assert [s.id for s in DIAMOND.order()] == ["s1", "s2", "s3", "s4"]


def test_depth_is_the_longest_chain():
    assert DIAMOND.depth() == 3
    assert plan(step("s1"), step("s2"), step("s3")).depth() == 1
    assert Plan.chain(*[("coder", f"x{i}") for i in range(5)]).depth() == 5


def test_ready_and_downstream():
    assert [s.id for s in DIAMOND.ready([])] == ["s1", "s2"]
    assert [s.id for s in DIAMOND.ready(["s1"])] == ["s2"]
    assert [s.id for s in DIAMOND.ready(["s1", "s2"])] == ["s3"]
    assert DIAMOND.ready(["s1", "s2", "s3", "s4"]) == []
    assert DIAMOND.downstream("s1") == {"s3", "s4"}
    assert DIAMOND.downstream("s4") == set()


def test_chain_builds_a_sequential_plan():
    p = Plan.chain(("researcher", "find a"), ("coder", "compute b"))
    assert p.steps[1] == PlanStep(
        id="s2", role="coder", instruction="compute b", depends_on=("s1",)
    )
    with pytest.raises(ValidationError):
        Plan.chain()


def test_step_lookup():
    assert DIAMOND.step("s3").role == "coder"
    with pytest.raises(KeyError, match="no step 's9'"):
        DIAMOND.step("s9")


def test_fingerprint_ignores_ids_case_and_whitespace_but_not_roles_or_edges():
    a = plan(step("s1", instruction="Find  X"), step("s2", "coder", "add", deps=["s1"]))
    renumbered = plan(step("s7", instruction="find x"), step("s3", "coder", "add", deps=["s7"]))
    other_role = plan(step("s1", "critic", "Find X"), step("s2", "coder", "add", deps=["s1"]))
    no_edge = plan(step("s1", instruction="Find X"), step("s2", "coder", "add"))
    assert a.fingerprint() == renumbered.fingerprint()
    assert a.fingerprint() != other_role.fingerprint()
    assert a.fingerprint() != no_edge.fingerprint()


def test_render():
    assert DIAMOND.render().splitlines()[2] == "s3 [coder] (after s1, s2): do s3"


# ---- limits ----


def test_limits_validation():
    with pytest.raises(ValidationError, match="max_depth"):
        PlanLimits(max_steps=3, max_depth=4)
    assert PlanLimits().max_replans == 2


@pytest.mark.parametrize(
    ("p", "limits", "code"),
    [
        (plan(step("s1", "planner")), PlanLimits(), "unknown_role"),
        (plan(step("s1", "orchestrator")), PlanLimits(), "unknown_role"),
        (
            plan(*[step(f"s{i}") for i in range(4)]),
            PlanLimits(max_steps=3, max_depth=3),
            "plan_too_long",
        ),
        (DIAMOND, PlanLimits(max_depth=2), "plan_too_deep"),
    ],
)
def test_check_plan_refusals(p, limits, code):
    with pytest.raises(PlanRejected) as exc:
        check_plan(p, ROLES, limits)
    assert exc.value.code == code


def test_check_plan_refuses_a_repeat_of_a_failed_plan():
    check_plan(DIAMOND, ROLES, PlanLimits())
    with pytest.raises(PlanRejected) as exc:
        check_plan(DIAMOND, ROLES, PlanLimits(), failed=[DIAMOND.fingerprint()])
    assert exc.value.code == "repeated_plan"


# ---- the tool ----


def run(tool, **arguments):
    return ToolRegistry([tool]).execute(ToolCall(id="c1", name="set_plan", arguments=arguments))


def test_tool_schema_is_the_plan_schema_with_a_role_enum():
    tool = plan_tool(lambda p: 1, ROLES, PlanLimits())
    params = tool.spec.parameters
    step_schema = params["properties"]["plan"]["properties"]["steps"]["items"]
    assert step_schema["properties"]["role"]["enum"] == ROLES
    assert set(step_schema["required"]) == {"id", "role", "instruction"}
    assert "$ref" not in json.dumps(params)
    assert "title" not in json.dumps(params)
    assert params["required"] == ["plan"]
    assert "1 to 6 steps" in tool.spec.description


def test_tool_saves_a_valid_plan():
    saved = []

    def write(p):
        saved.append(p)
        return 4

    r = run(plan_tool(write, ROLES, PlanLimits()), plan={"steps": [step("s1")]})
    assert (r.ok, r.content) == (True, "ok: plan with 1 steps saved (state version 4)")
    assert saved == [plan(step("s1"))]


@pytest.mark.parametrize(
    ("value", "code", "text"),
    [
        ({"steps": [step("s1", deps=["s2"]), step("s2", deps=["s1"])]}, "invalid_plan", "cycle"),
        ({"steps": [step("s1", deps=["s9"])]}, "invalid_plan", "unknown steps"),
        ({"stepz": []}, "invalid_plan", "steps: Field required"),
        ({"steps": [step("s1", "boss")]}, "unknown_role", "boss"),
        ({"steps": [step(f"s{i}") for i in range(7)]}, "plan_too_long", "at most 6"),
    ],
)
def test_tool_refusals_reach_the_model_with_a_code(value, code, text):
    saved = []
    r = run(plan_tool(saved.append, ROLES, PlanLimits()), plan=value)
    assert not r.ok
    assert r.error_type == code
    assert text in r.content
    assert saved == []


def test_tool_reads_failed_plans_at_call_time():
    failed: list[str] = []
    tool = plan_tool(lambda p: 1, ROLES, PlanLimits(), failed=lambda: failed)
    value = {"steps": [step("s1")]}
    assert run(tool, plan=value).ok
    failed.append(plan(step("s1")).fingerprint())
    assert run(tool, plan=value).error_type == "repeated_plan"


def test_tool_passes_board_refusals_through():
    def refuse(p):
        raise StateWriteError("permission_denied", "nope")

    r = run(plan_tool(refuse, ROLES, PlanLimits()), plan={"steps": [step("s1")]})
    assert (r.ok, r.error_type) == (False, "permission_denied")


def test_tool_needs_roles():
    with pytest.raises(ValueError, match="at least one"):
        plan_tool(lambda p: 1, [], PlanLimits())
