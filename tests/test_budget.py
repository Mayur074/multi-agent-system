import pytest
from pydantic import ValidationError

from mas.budget import Budget, BudgetTracker
from mas.errors import AgentStop, BudgetExceeded
from mas.messages import Usage


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_step_limit_allows_exactly_n_steps():
    tr = BudgetTracker(Budget(max_steps=2))
    tr.begin_step()
    tr.begin_step()
    with pytest.raises(BudgetExceeded) as ei:
        tr.begin_step()
    assert (ei.value.resource, ei.value.limit, ei.value.used) == ("steps", 2, 2)
    assert tr.steps == 2  # the refused step is not counted


def test_tool_call_limit_zero_means_no_tools():
    tr = BudgetTracker(Budget(max_tool_calls=0))
    with pytest.raises(BudgetExceeded, match="tool_calls"):
        tr.begin_tool_call()


def test_tool_call_limit_does_not_block_model_steps():
    tr = BudgetTracker(Budget(max_tool_calls=1))
    tr.begin_tool_call()
    tr.begin_step()  # still allowed: the model can answer without tools
    with pytest.raises(BudgetExceeded):
        tr.begin_tool_call()


def test_token_limit_checked_after_usage_recorded():
    tr = BudgetTracker(Budget(max_tokens=100))
    tr.begin_step()
    tr.record_usage(Usage(input_tokens=90, output_tokens=20))  # overshoot is allowed, never raises
    assert tr.remaining_tokens() == 0
    with pytest.raises(BudgetExceeded, match="tokens"):
        tr.begin_step()


def test_cost_limit():
    tr = BudgetTracker(Budget(max_cost_usd=0.01))
    tr.record_usage(Usage(cost_usd=0.01))
    with pytest.raises(BudgetExceeded, match="cost_usd"):
        tr.check()


def test_wall_time_limit_with_fake_clock():
    clock = FakeClock()
    tr = BudgetTracker(Budget(max_wall_s=5), clock=clock)
    clock.t += 4.9
    tr.check()
    clock.t += 0.1
    with pytest.raises(BudgetExceeded, match="wall_s"):
        tr.check()
    assert tr.snapshot().elapsed_s == pytest.approx(5.0)


def test_child_spending_is_charged_to_parent():
    parent = BudgetTracker(Budget(max_steps=10))
    child = parent.child(Budget(max_steps=3))
    child.begin_step()
    child.begin_tool_call()
    child.record_usage(Usage(input_tokens=5, output_tokens=1, cost_usd=0.1))
    assert (parent.steps, parent.tool_calls, parent.usage.total_tokens) == (1, 1, 6)
    assert parent.usage.cost_usd == pytest.approx(0.1)


def test_parent_limit_stops_child_inside_its_share():
    parent = BudgetTracker(Budget(max_steps=3))
    a = parent.child(Budget(max_steps=2))
    b = parent.child(Budget(max_steps=2))
    a.begin_step()
    a.begin_step()
    b.begin_step()
    with pytest.raises(BudgetExceeded) as ei:
        b.begin_step()  # b has used 1 of 2, but the team has used 3 of 3
    assert ei.value.limit == 3


def test_parent_tool_limit_reaches_child():
    parent = BudgetTracker(Budget(max_tool_calls=1))
    child = parent.child(Budget())
    child.begin_tool_call()
    with pytest.raises(BudgetExceeded, match="tool_calls"):
        child.begin_tool_call()


def test_remaining_tokens_is_tightest_cap():
    parent = BudgetTracker(Budget(max_tokens=100))
    child = parent.child(Budget(max_tokens=60))
    assert child.remaining_tokens() == 60
    parent.record_usage(Usage(input_tokens=70))  # a sibling spent 70
    assert child.remaining_tokens() == 30
    assert BudgetTracker(Budget()).remaining_tokens() is None


def test_budget_exceeded_is_an_agent_stop():
    assert issubclass(BudgetExceeded, AgentStop)


@pytest.mark.parametrize(
    "kwargs", [{"max_steps": 0}, {"max_tokens": 0}, {"max_cost_usd": 0}, {"max_wall_s": -1}]
)
def test_invalid_limits_rejected(kwargs):
    with pytest.raises(ValidationError):
        Budget(**kwargs)


def test_unlimited_never_stops():
    tr = BudgetTracker(Budget.unlimited())
    for _ in range(1000):
        tr.begin_step()
        tr.begin_tool_call()
    assert tr.snapshot().steps == 1000
