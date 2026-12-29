import random
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest
from pydantic import ValidationError

from mas import Budget, BudgetTracker
from mas.errors import BudgetExceeded, ModelError, RetryExhausted, TransientModelError
from mas.retry import (
    RetryAttempt,
    RetryPolicy,
    call_with_retries,
    error_from_status,
    is_transient_status,
    parse_retry_after,
)


class Flaky:
    """Fails with the given errors in order, then returns "ok"."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def transient(msg: str = "rate limited", **kw: object) -> TransientModelError:
    return TransientModelError(msg, **kw)


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


# --- the policy -----------------------------------------------------------


def test_backoff_without_jitter_is_exponential_and_capped():
    p = RetryPolicy(base_delay_s=1, multiplier=2, max_delay_s=5, jitter="none")
    rng = random.Random(0)
    assert [p.backoff_s(i, rng) for i in range(5)] == [1, 2, 4, 5, 5]


def test_full_jitter_stays_within_zero_and_the_cap():
    p = RetryPolicy(base_delay_s=1, multiplier=2, max_delay_s=8, jitter="full")
    rng = random.Random(1)
    for i in range(6):
        cap = min(8, 2**i)
        draws = [p.backoff_s(i, rng) for _ in range(200)]
        assert all(0 <= d <= cap for d in draws)
        # Spread out, not all the same value: that's the point of jitter.
        assert max(draws) - min(draws) > cap / 2


def test_equal_jitter_keeps_at_least_half_the_backoff():
    p = RetryPolicy(base_delay_s=2, multiplier=1, jitter="equal")
    rng = random.Random(2)
    assert all(1 <= p.backoff_s(0, rng) <= 2 for _ in range(200))


def test_backoff_is_reproducible_with_a_seed():
    p = RetryPolicy()
    a = [p.backoff_s(i, random.Random(7)) for i in range(4)]
    b = [p.backoff_s(i, random.Random(7)) for i in range(4)]
    assert a == b


def test_negative_retry_index_is_rejected():
    with pytest.raises(ValueError, match="retry_index"):
        RetryPolicy().backoff_s(-1, random.Random())


def test_retry_after_overrides_backoff_and_beyond_the_cap_means_give_up():
    p = RetryPolicy(max_delay_s=10, jitter="none")
    rng = random.Random()
    assert p.delay_s(0, transient(retry_after=3.5), rng) == 3.5
    assert p.delay_s(0, transient(retry_after=-2), rng) == 0.0
    assert p.delay_s(0, transient(retry_after=60), rng) is None
    ignoring = RetryPolicy(max_delay_s=10, jitter="none", honor_retry_after=False)
    assert ignoring.delay_s(0, transient(retry_after=60), rng) == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [{"max_attempts": 0}, {"multiplier": 0.5}, {"base_delay_s": -1}, {"jitter": "random"}],
)
def test_invalid_policies_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        RetryPolicy(**kwargs)


# --- call_with_retries ------------------------------------------------------


def test_success_after_transient_failures():
    t = FakeTime()
    fn = Flaky(transient(), transient())
    seen: list[RetryAttempt] = []
    out = call_with_retries(fn, RetryPolicy(jitter="none"), sleep=t.sleep, on_retry=seen.append)
    assert out == "ok" and fn.calls == 3
    assert t.sleeps == [1.0, 2.0]
    assert [a.attempt for a in seen] == [1, 2]
    assert seen[0].error_type == "TransientModelError" and seen[0].delay_s == 1.0


def test_permanent_errors_are_not_retried():
    fn = Flaky(ModelError("401 unauthorized"))
    with pytest.raises(ModelError, match="401"):
        call_with_retries(fn, RetryPolicy(), sleep=lambda s: None)
    assert fn.calls == 1


def test_other_exceptions_propagate_untouched():
    fn = Flaky(KeyError("bug"))
    with pytest.raises(KeyError):
        call_with_retries(fn, RetryPolicy(), sleep=lambda s: None)
    assert fn.calls == 1


def test_gives_up_after_max_attempts_and_chains_the_last_error():
    last = transient("still down", status=503)
    fn = Flaky(transient(), transient(), last)
    with pytest.raises(RetryExhausted) as info:
        call_with_retries(fn, RetryPolicy(max_attempts=3), sleep=lambda s: None)
    err = info.value
    assert err.attempts == 3 and err.reason == "max_attempts"
    assert err.last_error is last and err.__cause__ is last
    assert isinstance(err, ModelError)  # an agent treats it as a model failure
    assert fn.calls == 3


def test_never_policy_makes_one_attempt():
    fn = Flaky(transient())
    with pytest.raises(RetryExhausted, match="1 attempt"):
        call_with_retries(fn, RetryPolicy.never(), sleep=lambda s: None)


def test_gives_up_without_sleeping_when_server_asks_for_too_long():
    t = FakeTime()
    fn = Flaky(transient(retry_after=600))
    with pytest.raises(RetryExhausted) as info:
        call_with_retries(fn, RetryPolicy(max_delay_s=30), sleep=t.sleep)
    assert info.value.reason == "max_delay" and t.sleeps == []


def test_retries_are_charged_to_the_run_budget_and_capped_there():
    t = FakeTime()
    tracker = BudgetTracker(Budget(max_retries=2), clock=t.clock)
    fn = Flaky(transient(), transient(), transient())
    with pytest.raises(BudgetExceeded) as info:
        call_with_retries(fn, RetryPolicy(max_attempts=10), tracker=tracker, sleep=t.sleep)
    assert info.value.resource == "retries"
    assert tracker.retries == 2 and fn.calls == 3
    assert tracker.snapshot().retries == 2


def test_team_retries_share_the_parents_cap():
    root = BudgetTracker(Budget(max_retries=3))
    a, b = root.child(Budget()), root.child(Budget())
    pol = RetryPolicy(max_attempts=10, jitter="none")
    call_with_retries(Flaky(transient(), transient()), pol, tracker=a, sleep=lambda s: None)
    with pytest.raises(BudgetExceeded, match="retries"):
        call_with_retries(Flaky(transient(), transient()), pol, tracker=b, sleep=lambda s: None)
    assert (a.retries, b.retries, root.retries) == (2, 1, 3)


def test_retries_do_not_count_as_steps():
    tracker = BudgetTracker(Budget(max_steps=1))
    tracker.begin_step()
    out = call_with_retries(
        Flaky(transient()), RetryPolicy(), tracker=tracker, sleep=lambda s: None
    )
    assert out == "ok" and tracker.steps == 1 and tracker.retries == 1


def test_wait_that_would_overrun_wall_budget_is_not_started():
    t = FakeTime()
    tracker = BudgetTracker(Budget(max_wall_s=5), clock=t.clock)
    t.now = 3.0  # two seconds left
    fn = Flaky(transient(retry_after=2.5))
    with pytest.raises(RetryExhausted) as info:
        call_with_retries(fn, RetryPolicy(), tracker=tracker, sleep=t.sleep)
    assert info.value.reason == "wall_time" and t.sleeps == [] and tracker.retries == 0


def test_wall_budget_in_a_parent_also_limits_waits():
    t = FakeTime()
    root = BudgetTracker(Budget(max_wall_s=1), clock=t.clock)
    child = root.child(Budget(max_wall_s=100))
    assert child.remaining_wall_s() == 1
    with pytest.raises(RetryExhausted, match="wall_time"):
        call_with_retries(
            Flaky(transient(retry_after=2)), RetryPolicy(), tracker=child, sleep=t.sleep
        )


def test_remaining_wall_is_none_without_caps_and_never_negative():
    t = FakeTime()
    assert BudgetTracker(Budget(), clock=t.clock).remaining_wall_s() is None
    tracker = BudgetTracker(Budget(max_wall_s=1), clock=t.clock)
    t.now = 5
    assert tracker.remaining_wall_s() == 0.0


# --- HTTP helpers -------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "transient_"),
    [(429, True), (500, True), (503, True), (529, True), (408, True),
     (400, False), (401, False), (403, False), (404, False), (409, False), (422, False)],
)  # fmt: skip
def test_status_classification(status, transient_):
    assert is_transient_status(status) is transient_
    err = error_from_status(status, "boom", retry_after=1.0)
    assert isinstance(err, TransientModelError) is transient_
    assert f"HTTP {status}" in str(err)
    if transient_:
        assert err.status == status and err.retry_after == 1.0


def test_parse_retry_after_seconds_and_garbage():
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after(" 1.5 ") == 1.5
    assert parse_retry_after("-3") == 0.0
    for bad in (None, "", "   ", "soon", "nan"):
        assert parse_retry_after(bad) is None


def test_parse_retry_after_http_date():
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    later = format_datetime(now + timedelta(seconds=30), usegmt=True)
    earlier = format_datetime(now - timedelta(seconds=30), usegmt=True)
    assert parse_retry_after(later, now=now) == 30.0
    assert parse_retry_after(earlier, now=now) == 0.0
