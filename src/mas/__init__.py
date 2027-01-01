"""multi-agent-system: typed agents, tools, budgets, tracing, shared state and messaging."""

from mas.agent import AgentResult, StopReason, ToolAgent
from mas.blackboard import Blackboard, FieldRule, StateEvent, WritePolicy, blackboard_tools
from mas.budget import Budget, BudgetTracker, BudgetUsage
from mas.bus import Envelope, MessageBus, bus_tools
from mas.errors import (
    AgentStop,
    BudgetExceeded,
    ConfigError,
    ContextWindowExceeded,
    CoordinationError,
    MASError,
    ModelError,
    RetryExhausted,
    RoutingError,
    ScriptExhausted,
    StateWriteError,
    ToolDefinitionError,
    ToolError,
    TransientModelError,
)
from mas.messages import Message, Role, ToolCall, Usage
from mas.retry import RetryPolicy
from mas.roles import RoleConfig, TeamConfig, build_agent, role_tracker, share_budget
from mas.tracing import Tracer

__version__ = "0.1.0"

__all__ = [
    "AgentResult",
    "AgentStop",
    "Blackboard",
    "Budget",
    "BudgetExceeded",
    "BudgetTracker",
    "BudgetUsage",
    "ConfigError",
    "ContextWindowExceeded",
    "CoordinationError",
    "Envelope",
    "FieldRule",
    "MASError",
    "Message",
    "MessageBus",
    "ModelError",
    "RetryExhausted",
    "RetryPolicy",
    "Role",
    "RoleConfig",
    "RoutingError",
    "ScriptExhausted",
    "StateEvent",
    "StateWriteError",
    "StopReason",
    "TeamConfig",
    "ToolAgent",
    "ToolCall",
    "ToolDefinitionError",
    "ToolError",
    "Tracer",
    "TransientModelError",
    "Usage",
    "WritePolicy",
    "__version__",
    "blackboard_tools",
    "build_agent",
    "bus_tools",
    "role_tracker",
    "share_budget",
]
