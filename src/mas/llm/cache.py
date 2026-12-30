"""A disk cache for model calls, so a benchmark run can be replayed exactly and for free.

Greedy decoding is not bit-for-bit deterministic on real servers (vLLM batches
requests, GPU kernels reorder float sums), so "temperature 0" alone does not
make a run reproducible. Caching does: the first run stores every response,
and re-running the same experiment reads them back, giving the same answers,
the same tool calls and the same token counts.

Design points:

- The key is a SHA-256 of a canonical JSON encoding of everything that can
  change the answer: the model's `cache_identity` (name plus endpoint for HTTP
  backends), the full messages, the tool specs and the decoding parameters,
  plus a format version. It errs toward misses: anything that might matter is
  in the key.
- Only deterministic requests are cached (temperature 0) unless
  ``deterministic_only=False``. Caching a sampled response would make one
  random draw permanent, which is wrong for experiments that sample on purpose.
- A hit returns the stored usage unchanged, flagged ``cached=True``. Budgets
  therefore behave the same on a replay as on the original run (a run that
  stopped on its token budget stops at the same step), and reported costs are
  the costs of producing the answers, not of reading a file.
- Errors are never cached: a 429 today says nothing about tomorrow.
- Files are written to a temporary name and renamed, so a crash mid-write
  can't leave a half-written entry. An unreadable entry is counted as corrupt,
  treated as a miss, and overwritten.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from mas.llm.base import ChatModel, ChatParams, ChatResponse
from mas.messages import Message
from mas.tools.base import ToolSpec

logger = logging.getLogger(__name__)

CACHE_FORMAT = 1
CacheMode = Literal["read_write", "read_only", "write_only"]


class CacheStats(BaseModel):
    """Counters for one `CachedChatModel`."""

    model_config = ConfigDict(extra="forbid")

    hits: int = 0
    misses: int = 0
    writes: int = 0
    skipped: int = 0  # not cacheable (sampling) or not looked up (write_only)
    corrupt: int = 0


class CacheMiss(LookupError):
    """A read-only cache had no entry for a request."""


class CachedChatModel(ChatModel):
    """Wraps a `ChatModel` with a content-addressed response cache on disk.

    Modes: ``read_write`` (default) reads hits and stores misses; ``read_only``
    raises `CacheMiss` instead of calling the model, for checking that a replay
    is complete; ``write_only`` always calls the model and refreshes entries.
    """

    def __init__(
        self,
        inner: ChatModel,
        directory: str | Path,
        *,
        mode: CacheMode = "read_write",
        deterministic_only: bool = True,
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.directory = Path(directory)
        self.mode = mode
        self.deterministic_only = deterministic_only
        self.stats = CacheStats()

    @property
    def cache_identity(self) -> str:
        """Same as the wrapped model's, so wrapping twice doesn't change keys."""
        return self.inner.cache_identity

    def key(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], params: ChatParams
    ) -> str:
        """The cache key for one request."""
        material = {
            "format": CACHE_FORMAT,
            "model": self.inner.cache_identity,
            "messages": [m.model_dump(mode="json") for m in messages],
            "tools": [t.model_dump(mode="json") for t in tools],
            "params": params.model_dump(mode="json"),
        }
        blob = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def path_for(self, key: str) -> Path:
        """Where an entry lives: two-character fan-out keeps directories small."""
        return self.directory / key[:2] / f"{key}.json"

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        params: ChatParams | None = None,
    ) -> ChatResponse:
        """Answer from the cache when possible, otherwise call the wrapped model."""
        params = params or ChatParams()
        if self.deterministic_only and params.temperature != 0.0:
            self.stats.skipped += 1
            return self.inner.chat(messages, tools, params)
        key = self.key(messages, tools, params)
        path = self.path_for(key)
        if self.mode == "write_only":
            self.stats.skipped += 1
        else:
            hit = self._read(path)
            if hit is not None:
                self.stats.hits += 1
                return hit.model_copy(update={"cached": True})
            self.stats.misses += 1
            if self.mode == "read_only":
                raise CacheMiss(f"{self.name}: no cache entry {key[:12]} in {self.directory}")
        response = self.inner.chat(messages, tools, params)
        try:
            self._write(path, key, response)
        except OSError as exc:  # a full disk shouldn't throw away a paid-for answer
            logger.warning("cache: can't write %s: %s", path, exc)
        return response

    def close(self) -> None:
        """Close the wrapped model."""
        self.inner.close()

    def _read(self, path: Path) -> ChatResponse | None:
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("cache: can't read %s: %s", path, exc)
            self.stats.corrupt += 1
            return None
        try:
            entry = json.loads(raw)
            if entry.get("format") != CACHE_FORMAT:
                raise ValueError(f"format {entry.get('format')!r}")
            return ChatResponse.model_validate(entry["response"])
        except (json.JSONDecodeError, KeyError, ValueError, ValidationError, AttributeError) as exc:
            logger.warning("cache: ignoring corrupt entry %s: %s", path.name, exc)
            self.stats.corrupt += 1
            return None

    def _write(self, path: Path, key: str, response: ChatResponse) -> None:
        entry: dict[str, Any] = {
            "format": CACHE_FORMAT,
            "key": key,
            "model": self.inner.cache_identity,
            "response": response.model_dump(mode="json", exclude={"cached"}),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entry, f, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self.stats.writes += 1
