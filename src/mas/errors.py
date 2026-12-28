"""Exception hierarchy.

Two families matter for control flow:

- `AgentStop` and its subclasses end a run on purpose (a budget ran out). Tool
  execution never swallows them, so a tool that charges the budget can stop the
  run from inside a tool call.
- Everything else under `MASError` is a failure to report: a bad tool definition
  is a programming error and is raised at definition time; a model failure ends
  the run with `stop_reason="error"`.
"""

from __future__ import annotations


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


class ToolDefinitionError(MASError):
    """A tool was defined in a way that can't be exposed to a model."""


class ModelError(MASError):
    """A chat model call failed and should not be retried."""


class ScriptExhausted(ModelError):
    """A scripted test model was called more times than it has responses for."""
