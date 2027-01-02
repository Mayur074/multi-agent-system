"""Exception hierarchy.

Two families matter for control flow:

- `AgentStop` and its subclasses end a run on purpose (a budget ran out). Tool
  execution never swallows them, so a tool that charges the budget can stop the
  run from inside a tool call.
- Everything else under `MASError` is a failure to report: a bad tool definition
  is a programming error and is raised at definition time; a model failure ends
  the run with `stop_reason="error"`.

Model failures split in two. `TransientModelError` (rate limits, timeouts,
overloaded or 5xx servers, dropped connections) is retried under a
`RetryPolicy`; any other `ModelError` (bad request, auth, a context window
overflow) fails the same way every time, so it is not.
"""

from __future__ import annotations

import re


class MASError(Exception):
    """Base class for every error this package raises on purpose."""


class AgentStop(MASError):
    """Ends a run deliberately. Never caught by tool execution."""


class BudgetExceeded(AgentStop):
    """A run used up one of its budget limits.

    `resource` names the limit (`steps`, `tool_calls`, `tokens`, `cost_usd`,
    `wall_s`), `limit` is the configured cap and `used` what had been spent when
    the check failed.
    """

    def __init__(self, resource: str, limit: float, used: float) -> None:
        self.resource = resource
        self.limit = limit
        self.used = used
        super().__init__(f"budget exceeded: {resource} used {used:g} of {limit:g}")


class GuardrailTripped(AgentStop):
    """A guardrail ended a run on purpose, e.g. the same tool call repeated with the
    same result. `rule` names the guardrail (``"loop"``), `detail` says what it saw."""

    def __init__(self, rule: str, detail: str) -> None:
        self.rule = rule
        self.detail = detail
        super().__init__(f"guardrail {rule}: {detail}")


class ToolDefinitionError(MASError):
    """A tool was defined in a way that can't be exposed to a model."""


class ToolError(MASError):
    """Raised inside a tool to fail the call with a specific, machine-readable error type.

    The message goes to the model as the tool result; `error_type` (snake_case,
    e.g. ``"not_found"`` or ``"python_timeout"``) goes into the `ToolResult` and
    the trace, so failure analysis can count failures by kind. Any other
    exception a tool raises is reported as ``"tool_exception"``.
    """

    def __init__(self, error_type: str, message: str) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", error_type):
            raise ValueError(f"error_type must be snake_case, got {error_type!r}")
        self.error_type = error_type
        super().__init__(message)


class ConfigError(MASError, ValueError):
    """A team, role or policy configuration doesn't fit together (e.g. a role names a
    tool that isn't registered). Raised at setup, before any model call."""


class CoordinationError(MASError):
    """A shared-state write or a bus message was refused.

    `code` is a snake_case reason (``"permission_denied"``, ``"invalid_value"``,
    ``"unknown_recipient"``, ...). Tools that wrap the blackboard or the bus turn
    it into a `ToolError` with the same code, so the model sees why and the
    failure tagger can count it.
    """

    def __init__(self, code: str, message: str) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
            raise ValueError(f"code must be snake_case, got {code!r}")
        self.code = code
        super().__init__(message)


class StateWriteError(CoordinationError):
    """A blackboard write was refused: unknown field, no permission, wrong mode,
    write-once field already set, invalid value, or a stale expected version."""


class RoutingError(CoordinationError):
    """A bus message was refused: unknown sender or recipient, route not allowed,
    self-addressed, too long, or a reply to a message the sender never received."""


class ModelError(MASError):
    """A chat model call failed. Not retried unless it is a `TransientModelError`."""


class ContextWindowExceeded(ModelError):
    """The request was longer than the model's context window. Retrying can't help."""


class TransientModelError(ModelError):
    """A model call failed in a way that may succeed if tried again later.

    `retry_after` is the server's requested wait in seconds (from a
    `Retry-After` header), if it sent one. `status` is the HTTP status, if any.
    """

    def __init__(
        self, message: str, *, retry_after: float | None = None, status: int | None = None
    ) -> None:
        self.retry_after = retry_after
        self.status = status
        super().__init__(message)


class RetryExhausted(ModelError):
    """Retrying a transient failure was given up.

    `attempts` is how many calls were made, `reason` why retrying stopped
    (`max_attempts`, `max_delay`, `wall_time`), and `last_error` the final
    transient error (also chained as `__cause__`).
    """

    def __init__(self, attempts: int, reason: str, last_error: TransientModelError) -> None:
        self.attempts = attempts
        self.reason = reason
        self.last_error = last_error
        super().__init__(
            f"gave up after {attempts} attempt(s) ({reason}): "
            f"{type(last_error).__name__}: {last_error}"
        )


class ScriptExhausted(ModelError):
    """A scripted test model was called more times than it has responses for."""
