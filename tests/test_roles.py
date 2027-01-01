"""Role and team configs, budget shares, agent building, and the default team."""

import itertools
import re

import pytest
from pydantic import ValidationError

from mas import (
    Budget,
    BudgetExceeded,
    BudgetTracker,
    ConfigError,
    RoleConfig,
    RoutingError,
    TeamConfig,
    blackboard_tools,
    build_agent,
    role_tracker,
    share_budget,
)
from mas.llm import ChatParams, ScriptedChatModel
from mas.team import TaskState, default_policy, default_team, new_board
from mas.tools import (
    Corpus,
    Passage,
    PythonSandbox,
    ToolRegistry,
    calculator,
    corpus_tools,
    python_tool,
)


def role(name="worker", share=0.5, tools=(), **kw):
    return RoleConfig(
        name=name,
        description="does work",
        system_prompt="You work.",
        tools=tools,
        budget_share=share,
        **kw,
    )


def benchmark_registry():
    corpus = Corpus([Passage(id="p0", title="T", text="Some text.")])
    return ToolRegistry([*corpus_tools(corpus), calculator, python_tool(PythonSandbox())])


# ---- share_budget ----


def test_share_budget_scales_each_cap():
    total = Budget(
        max_steps=40,
        max_tool_calls=30,
        max_tokens=10_000,
        max_cost_usd=1.0,
        max_wall_s=60.0,
        max_retries=5,
    )
    b = share_budget(total, 0.25)
    assert b == Budget(
        max_steps=10,
        max_tool_calls=7,
        max_tokens=2500,
        max_cost_usd=0.25,
        max_wall_s=15.0,
        max_retries=1,
    )


def test_share_budget_floors_without_float_error():
    # 0.29 * 100 == 28.999999999999996 in binary floating point.
    assert share_budget(Budget(max_steps=100), 0.29).max_steps == 29
    assert share_budget(Budget(max_tokens=1000), 0.7).max_tokens == 700
    assert share_budget(Budget(max_steps=10), 0.35).max_steps == 3


def test_share_budget_minimums():
    b = share_budget(Budget(max_steps=3, max_tokens=5, max_tool_calls=3, max_retries=1), 0.1)
    assert (b.max_steps, b.max_tokens) == (1, 1)  # a zero cap isn't a valid budget
    assert (b.max_tool_calls, b.max_retries) == (0, 0)  # zero means none


def test_share_budget_keeps_unlimited_resources_unlimited():
    assert share_budget(Budget(max_steps=10), 0.5) == Budget(max_steps=5)
    assert share_budget(Budget.unlimited(), 0.5) == Budget.unlimited()


@pytest.mark.parametrize("share", [0, -0.1, 1.01])
def test_share_budget_rejects_bad_shares(share):
    with pytest.raises(ValueError, match="share"):
        share_budget(Budget(max_steps=10), share)


def test_full_share_is_the_total():
    total = Budget(max_steps=7, max_cost_usd=0.3)
    assert share_budget(total, 1.0) == total


def test_role_trackers_charge_the_root_and_the_root_caps_the_team():
    team = TeamConfig(roles=(role("a", 0.6), role("b", 0.6 - 0.2)))
    root = BudgetTracker(Budget(max_steps=10))
    a = role_tracker(root, team.role("a"))
    b = role_tracker(root, team.role("b"))
    assert (a.budget.max_steps, b.budget.max_steps) == (6, 4)
    for _ in range(6):
        a.begin_step()
    with pytest.raises(BudgetExceeded):
        a.begin_step()
    for _ in range(4):
        b.begin_step()
    assert root.steps == 10
    with pytest.raises(BudgetExceeded) as exc:
        role_tracker(root, team.role("a")).begin_step()  # a fresh share, but the root is spent
    assert exc.value.limit == 10


# ---- RoleConfig and TeamConfig validation ----


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "orchestrator"}, "reserved"),
        ({"name": "Planner"}, "pattern"),
        ({"name": "a" * 33}, "pattern"),
        ({"tools": ("search", "search")}, "twice"),
        ({"share": 0}, "greater than 0"),
        ({"share": 1.5}, "less than or equal to 1"),
    ],
)
def test_bad_roles(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        role(**kwargs)


def test_team_rejects_duplicate_names_and_overspent_shares():
    with pytest.raises(ValidationError, match="duplicate role names"):
        TeamConfig(roles=(role("a", 0.1), role("a", 0.1)))
    with pytest.raises(ValidationError, match="more than 1"):
        TeamConfig(roles=(role("a", 0.6), role("b", 0.5)))
    with pytest.raises(ValidationError):
        TeamConfig(roles=())


def test_shares_over_one_by_float_noise_are_accepted():
    TeamConfig(roles=(role("a", 0.5), role("b", 0.5 + 1e-12)))
    with pytest.raises(ValidationError, match="more than 1"):
        TeamConfig(roles=(role("a", 0.5), role("b", 0.5 + 1e-6)))


@pytest.mark.parametrize(
    ("routes", "match"),
    [
        ({"a": ("ghost",)}, "unknown participants"),
        ({"ghost": ("a",)}, "unknown participants"),
        ({"a": ("a",)}, "itself"),
    ],
)
def test_team_route_validation(routes, match):
    with pytest.raises(ValidationError, match=match):
        TeamConfig(roles=(role("a", 0.5), role("b", 0.5)), routes=routes)


def test_role_lookup():
    team = TeamConfig(roles=(role("a", 0.5),))
    assert team.role("a").name == "a"
    assert team.participants == ["orchestrator", "a"]
    with pytest.raises(KeyError, match="roles: \\['a'\\]"):
        team.role("b")


def test_check_reports_every_problem_at_once():
    team = TeamConfig(
        roles=(role("a", 0.3, tools=("search", "nope")), role("b", 0.3, tools=("zap",)))
    )
    with pytest.raises(ConfigError) as exc:
        team.check(benchmark_registry(), default_policy())
    msg = str(exc.value)
    assert "role 'a' uses unregistered tools ['nope']" in msg
    assert "role 'b' uses unregistered tools ['zap']" in msg
    assert "writers that aren't on the team: ['coder', 'critic', 'planner', 'researcher']" in msg
    assert isinstance(exc.value, ValueError)


def test_json_round_trip_via_string_and_file(tmp_path):
    team = default_team()
    text = team.to_json()
    assert TeamConfig.from_json(text) == team
    path = tmp_path / "team.json"
    team.to_json(path)
    assert TeamConfig.from_json(path) == team
    assert TeamConfig.from_json(str(path)) == team
    assert '"params"' not in text  # unset overrides are left out


def test_role_params_survive_json():
    team = TeamConfig(roles=(role("a", 0.5, params=ChatParams(temperature=0.7, max_tokens=64)),))
    assert TeamConfig.from_json(team.to_json()).role("a").params == ChatParams(
        temperature=0.7, max_tokens=64
    )


# ---- build_agent ----


def test_build_agent_uses_the_role_prompt_tools_and_extra_tools():
    team = default_team()
    board = new_board("Q?")
    agent = build_agent(
        team.role("critic"),
        ScriptedChatModel(["ok"]),
        benchmark_registry(),
        extra_tools=blackboard_tools(board, "critic"),
    )
    assert agent.name == "critic"
    assert agent.system_prompt == team.role("critic").system_prompt
    assert agent.tools.names() == [
        "search",
        "read",
        "calculator",
        "read_state",
        "set_critique",
        "set_verdict",
    ]


def test_build_agent_params_role_override_beats_default():
    default = ChatParams(max_tokens=100)
    plain = build_agent(role(), ScriptedChatModel([]), ToolRegistry(), default_params=default)
    assert plain.params == default
    custom = role(params=ChatParams(max_tokens=7))
    agent = build_agent(custom, ScriptedChatModel([]), ToolRegistry(), default_params=default)
    assert agent.params.max_tokens == 7


def test_build_agent_with_unknown_tool_is_a_config_error():
    with pytest.raises(ConfigError, match="role 'worker'"):
        build_agent(role(tools=("nope",)), ScriptedChatModel([]), ToolRegistry())


def test_build_agent_does_not_change_the_shared_registry():
    registry = benchmark_registry()
    before = registry.names()
    build_agent(
        default_team().role("planner"),
        ScriptedChatModel([]),
        registry,
        extra_tools=blackboard_tools(new_board("Q?"), "planner"),
    )
    assert registry.names() == before


# ---- the default team ----


def test_default_team_is_consistent_with_the_benchmark_tools_and_policy():
    team = default_team()
    team.check(benchmark_registry(), default_policy())
    assert team.names == ["planner", "researcher", "coder", "critic"]
    assert sum(r.budget_share for r in team.roles) == pytest.approx(0.9)


def test_default_team_routes():
    bus = default_team().bus()
    assert bus.recipients_of("critic") == ["orchestrator"]
    assert bus.recipients_of("researcher") == ["orchestrator", "coder"]
    assert bus.can_send("orchestrator", "*")
    with pytest.raises(RoutingError):
        bus.send("critic", "researcher", "you are wrong")
    with pytest.raises(RoutingError):
        bus.broadcast("planner", "plan is ready")


def test_every_role_prompt_mentions_only_tools_it_has():
    # A prompt that tells a role to call a tool it doesn't get produces unknown_tool
    # errors on every run; this catches prompt and config drifting apart.
    team = default_team()
    all_tools = {"search", "read", "calculator", "python", "read_state", "send_message"}
    all_tools |= {f"set_{f}" for f in TaskState.model_fields} | {"add_evidence"}
    policy = default_policy()
    for r in team.roles:
        mine = (
            set(r.tools)
            | {"read_state"}
            | {t.name for t in blackboard_tools(new_board("Q?"), r.name)}
        )
        # Only names that can't be ordinary English words ("read", "search" can).
        words = set(re.findall(r"[a-z_]+", r.system_prompt))
        mentioned = {t for t in all_tools if ("_" in t or t in ("calculator", "python"))}
        mentioned &= words
        assert "read_state" in mentioned, r.name
        assert mentioned <= mine, (r.name, mentioned - mine)
        assert set(policy.writable_by(r.name)) <= {f for f in TaskState.model_fields}


@pytest.mark.parametrize(
    ("author", "field"),
    list(itertools.product(
        ["planner", "researcher", "coder", "critic", "orchestrator"],
        ["question", "plan", "evidence", "draft_answer", "critique", "verdict", "final_answer"],
    )),
)  # fmt: skip
def test_default_write_matrix(author, field):
    allowed = {
        "plan": {"planner"},
        "evidence": {"researcher", "coder"},
        "draft_answer": {"researcher", "coder"},
        "critique": {"critic"},
        "verdict": {"critic"},
        "final_answer": {"orchestrator"},
    }
    rule = default_policy().rule(field)
    writers = rule.writers if rule else frozenset()
    assert (author in writers) == (author in allowed.get(field, set()))
