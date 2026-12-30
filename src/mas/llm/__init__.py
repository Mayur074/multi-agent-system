"""Chat model interface and backends."""

from mas.llm.anthropic import AnthropicChatModel
from mas.llm.base import (
    ChatModel,
    ChatParams,
    ChatResponse,
    FinishReason,
    Pricing,
    ScriptedChatModel,
    call,
)
from mas.llm.cache import CachedChatModel, CacheMiss, CacheStats
from mas.llm.factory import make_model
from mas.llm.http import (
    FakeTransport,
    HttpChatModel,
    HttpResponse,
    RecordingTransport,
    Transport,
    TransportError,
    UrllibTransport,
)
from mas.llm.openai_compat import OpenAIChatModel
from mas.llm.repair import ParsedArguments, extract_text_tool_calls, parse_arguments

__all__ = [
    "AnthropicChatModel",
    "CacheMiss",
    "CacheStats",
    "CachedChatModel",
    "ChatModel",
    "ChatParams",
    "ChatResponse",
    "FakeTransport",
    "FinishReason",
    "HttpChatModel",
    "HttpResponse",
    "OpenAIChatModel",
    "ParsedArguments",
    "Pricing",
    "RecordingTransport",
    "ScriptedChatModel",
    "Transport",
    "TransportError",
    "UrllibTransport",
    "call",
    "extract_text_tool_calls",
    "make_model",
    "parse_arguments",
]
