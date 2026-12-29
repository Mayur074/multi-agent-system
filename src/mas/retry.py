"""Retrying transient model failures: exponential backoff with jitter, bounded by the run budget.

What gets retried is decided by exception type, not by the retry code:
backends raise `TransientModelError` for failures worth another try (HTTP 408,
425, 429, 5xx, Anthropic's 529, timeouts, dropped connections) and plain
`ModelError` for everything else. `error_from_status` is the one place that
maps an HTTP status to the right one.

Three limits apply to each failing call, and whichever comes first wins:
- the policy's `max_attempts` (per call);
- the policy's `max_delay_s`: a server asking for a longer wait than that is
  treated as "not soon", and the call gives up instead of sleeping;
- the run budget: each retry is charged to `BudgetTracker.begin_retry` (so a
  team can't multiply retries by its size), and a wait that would run past the
  remaining wall time is not started.

Jitter defaults to "full" (a uniform wait in [0, backoff]): when many agents hit
the same rate limit at once, waits without jitter make them retry in lockstep
and hit it again together.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat

from mas.budget import BudgetTracker
from mas.errors import ModelError, RetryExhausted, TransientModelError

T = TypeVar("T")

# Statuses worth retrying. 409 is left out on purpose: providers use it for
# conflicts that don't clear on their own. 529 is Anthropic's "overloaded".
TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 529})


class RetryPolicy(BaseModel):
    """How to retry one model call that failed with a `TransientModelError`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(4, ge=1, description="calls in total, including the first")
    base_delay_s: NonNegativeFloat = 1.0
    multiplier: float = Field(2.0, ge=1.0)
    max_delay_s: NonNegativeFloat = Field(30.0, description="cap on any single wait")
    jitter: Literal["full", "equal", "none"] = "full"
    honor_retry_after: bool = True

    @classmethod
    def never(cls) -> RetryPolicy:
        """One attempt, no retries."""
        return cls(max_attempts=1)

    def backoff_s(self, retry_index: int, rng: random.Random) -> float:
        """Wait before retry number `retry_index` (0 for the first retry), ignoring Retry-After.

        The exponential term is capped at `max_delay_s` before jitter, so waits
        never exceed the cap.
        """
        if retry_index < 0:
            raise ValueError("retry_index must be >= 0")
        cap = min(self.max_delay_s, self.base_delay_s * self.multiplier**retry_index)
        if self.jitter == "full":
            return rng.uniform(0.0, cap)
        if self.jitter == "equal":
            return cap / 2 + rng.uniform(0.0, cap / 2)
        return cap

    def delay_s(
        self, retry_index: int, error: TransientModelError, rng: random.Random
    ) -> float | None:
        """Wait before the next retry, or None if the server asked for longer than allowed."""
        if self.honor_retry_after and error.retry_after is not None:
            wait = max(0.0, error.retry_after)
            return wait if wait <= self.max_delay_s else None
        return self.backoff_s(retry_index, rng)


class RetryAttempt(BaseModel):
    """One failed attempt that is about to be retried, for traces and logs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt: int = Field(ge=1, description="the attempt that failed, 1-based")
    error_type: str
    message: str
    status: int | None = None
    delay_s: NonNegativeFloat


def call_with_retries(
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    tracker: BudgetTracker | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    on_retry: Callable[[RetryAttempt], None] | None = None,
) -> T:
    """Call `fn`, retrying `TransientModelError` under `policy` and the tracker's limits.

    Raises:
        RetryExhausted: the policy or the wall-time budget ruled out another try.
        BudgetExceeded: the run's retry cap (or another limit) was already used up.
        ModelError: a non-transient failure, raised on the first occurrence.
    """
    rng = rng or random.Random()
    attempt = 1
    while True:
        try:
            return fn()
        except TransientModelError as err:
            if attempt >= policy.max_attempts:
                raise RetryExhausted(attempt, "max_attempts", err) from err
            delay = policy.delay_s(attempt - 1, err, rng)
            if delay is None:
                raise RetryExhausted(attempt, "max_delay", err) from err
            if tracker is not None:
                left = tracker.remaining_wall_s()
                if left is not None and delay >= left:
                    raise RetryExhausted(attempt, "wall_time", err) from err
                tracker.begin_retry()
            if on_retry is not None:
                on_retry(
                    RetryAttempt(
                        attempt=attempt,
                        error_type=type(err).__name__,
                        message=str(err),
                        status=err.status,
                        delay_s=delay,
                    )
                )
            sleep(delay)
            attempt += 1


def is_transient_status(status: int) -> bool:
    """True for HTTP statuses worth retrying."""
    return status in TRANSIENT_STATUSES


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Seconds to wait from a `Retry-After` header: delta-seconds or an HTTP date.

    Returns None for a missing or unparseable header. Dates in the past give 0.
    Fractional seconds are accepted, since some providers send them.
    """
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        return max(0.0, seconds) if seconds == seconds else None  # reject NaN
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (when - now).total_seconds())


def error_from_status(status: int, message: str, *, retry_after: float | None = None) -> ModelError:
    """The exception a backend should raise for an HTTP error status."""
    text = f"HTTP {status}: {message}"
    if is_transient_status(status):
        return TransientModelError(text, retry_after=retry_after, status=status)
    return ModelError(text)
