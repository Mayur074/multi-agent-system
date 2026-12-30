"""Building a backend from a short spec string, as used in configs and on the command line."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mas.llm.anthropic import AnthropicChatModel
from mas.llm.base import ChatModel
from mas.llm.cache import CachedChatModel
from mas.llm.openai_compat import OpenAIChatModel

PROVIDERS = ("anthropic", "ollama", "openai", "openai-compat", "vllm")


def make_model(spec: str, *, cache_dir: str | Path | None = None, **kwargs: Any) -> ChatModel:
    """A chat model from ``"<provider>:<model>"``.

    Providers: ``openai``, ``anthropic``, ``vllm``, ``ollama`` and
    ``openai-compat`` (any other Chat Completions server; pass ``base_url``).
    Only the first colon splits, so Ollama tags work: ``"ollama:qwen2.5:7b"``.
    Extra keyword arguments go to the backend's constructor. With `cache_dir`,
    the model is wrapped in a `CachedChatModel`.
    """
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"model spec must look like 'provider:model', got {spec!r}")
    provider = provider.strip().lower()
    backend: ChatModel
    if provider == "openai":
        backend = OpenAIChatModel(model, **kwargs)
    elif provider == "anthropic":
        backend = AnthropicChatModel(model, **kwargs)
    elif provider == "vllm":
        backend = OpenAIChatModel.vllm(model, **kwargs)
    elif provider == "ollama":
        backend = OpenAIChatModel.ollama(model, **kwargs)
    elif provider == "openai-compat":
        if "base_url" not in kwargs:
            raise ValueError("openai-compat models need base_url")
        kwargs.setdefault("api_key_env", None)
        kwargs.setdefault("provider", "openai-compat")
        backend = OpenAIChatModel(model, **kwargs)
    else:
        raise ValueError(f"unknown provider {provider!r}; expected one of {', '.join(PROVIDERS)}")
    return CachedChatModel(backend, cache_dir) if cache_dir is not None else backend
