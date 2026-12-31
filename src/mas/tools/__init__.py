"""Typed tools, the registry an agent calls them through, and the benchmark tools.

The benchmark tools: `corpus_tools` (BM25 `search` and `read` over a
per-question passage corpus) and `calculator` (exact arithmetic).
"""

from mas.tools.base import (
    DEFAULT_MAX_OUTPUT_CHARS,
    Tool,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    render_output,
    tool,
)
from mas.tools.calculator import CalculatorError, calculator, evaluate, format_number
from mas.tools.corpus import Corpus, Passage, SearchHit, corpus_tools, tokenize

# Plain sorted order (tests/test_public_api.py checks it), not ruff's isort-style order.
__all__ = [  # noqa: RUF022
    "CalculatorError",
    "Corpus",
    "DEFAULT_MAX_OUTPUT_CHARS",
    "Passage",
    "SearchHit",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "calculator",
    "corpus_tools",
    "evaluate",
    "format_number",
    "render_output",
    "tokenize",
    "tool",
]
