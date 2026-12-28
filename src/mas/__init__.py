"""multi-agent-system: typed agents, tools, budgets and tracing."""

from mas.agent import AgentResult, StopReason, ToolAgent
from mas.budget import Budget, BudgetTracker, BudgetUsage
from mas.errors import (
    AgentStop,
    BudgetExceeded,
    MASError,
    ModelError,
    ScriptExhausted,
    ToolDefinitionError,
)
from mas.messages import Message, Role, ToolCall, Usage

__version__ = "0.1.0"

__all__ = [
    "AgentResult",
    "AgentStop",
    "Budget",
    "BudgetExceeded",
    "BudgetTracker",
    "BudgetUsage",
    "MASError",
    "Message",
    "ModelError",
    "Role",
    "ScriptExhausted",
    "StopReason",
    "ToolAgent",
    "ToolCall",
    "ToolDefinitionError",
    "Usage",
    "__version__",
]
