"""Typed tools, the registry an agent calls them through, and the benchmark tools.

The benchmark tools: `corpus_tools` (BM25 `search` and `read` over a
per-question passage corpus), `calculator` (exact arithmetic), and
`python_tool` (model-written code in a limited subprocess).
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
from mas.tools.sandbox import (
    PythonSandbox,
    SandboxLimits,
    SandboxResult,
    format_result,
    python_tool,
)

# Plain sorted order (tests/test_public_api.py checks it), not ruff's isort-style order.
__all__ = [  # noqa: RUF022
    "CalculatorError",
    "Corpus",
    "DEFAULT_MAX_OUTPUT_CHARS",
    "Passage",
    "PythonSandbox",
    "SandboxLimits",
    "SandboxResult",
    "SearchHit",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "calculator",
    "corpus_tools",
    "evaluate",
    "format_number",
    "format_result",
    "python_tool",
    "render_output",
    "tokenize",
    "tool",
]
