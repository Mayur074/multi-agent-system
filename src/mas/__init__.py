"""multi-agent-system: typed agents, tools, budgets and tracing."""

from mas.agent import AgentResult, StopReason, ToolAgent
from mas.budget import Budget, BudgetTracker, BudgetUsage
from mas.errors import (
    AgentStop,
    BudgetExceeded,
    ContextWindowExceeded,
    MASError,
    ModelError,
    RetryExhausted,
    ScriptExhausted,
    ToolDefinitionError,
    ToolError,
    TransientModelError,
)
from mas.messages import Message, Role, ToolCall, Usage
from mas.retry import RetryPolicy
from mas.tracing import Tracer

__version__ = "0.1.0"

__all__ = [
    "AgentResult",
    "AgentStop",
    "Budget",
    "BudgetExceeded",
    "BudgetTracker",
    "BudgetUsage",
    "ContextWindowExceeded",
    "MASError",
    "Message",
    "ModelError",
    "RetryExhausted",
    "RetryPolicy",
    "Role",
    "ScriptExhausted",
    "StopReason",
    "ToolAgent",
    "ToolCall",
    "ToolDefinitionError",
    "ToolError",
    "Tracer",
    "TransientModelError",
    "Usage",
    "__version__",
]
