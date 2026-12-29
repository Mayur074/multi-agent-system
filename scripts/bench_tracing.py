"""Measure what tracing costs per agent run, with a scripted model (no network).

Each run is 1 agent span, 4 model calls and 3 tool calls (8 spans). Reports the
median over repeats of the mean time per run for three setups: the default
(spans are built but sent nowhere), an in-memory sink, and a JSONL file sink.

    python scripts/bench_tracing.py --runs 2000 --repeats 5
"""

from __future__ import annotations

import argparse
import platform
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from mas import Budget, Message, ToolAgent
from mas.llm import ScriptedChatModel, call
from mas.tools import ToolRegistry, tool
from mas.tracing import JsonlSink, MemorySink, Tracer


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


TOOLS = ToolRegistry([add])
SCRIPT = [Message.assistant("", [call("add", f"c{i}", a=i, b=1)]) for i in range(3)] + ["done"]


def one_run(tracer: Tracer | None) -> None:
    ToolAgent(ScriptedChatModel(SCRIPT), tools=TOOLS, tracer=tracer).run(
        "add things", Budget(max_steps=10)
    )


def time_runs(make_tracer: Callable[[], Tracer | None], runs: int) -> float:
    tracer = make_tracer()
    t0 = time.perf_counter()
    for _ in range(runs):
        one_run(tracer)
    elapsed = time.perf_counter() - t0
    if tracer is not None:
        tracer.close()
    return elapsed / runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    configs = {
        "no sink": lambda: None,
        "memory sink": lambda: Tracer([MemorySink()]),
        "jsonl sink": lambda: Tracer([JsonlSink(tmp / "bench.jsonl")]),
    }
    one_run(None)  # warm up imports and pydantic validators
    print(
        f"python {platform.python_version()}, {platform.machine()}, "
        f"{args.runs} runs x {args.repeats} repeats, 8 spans per run"
    )
    base = None
    for name, make in configs.items():
        per_run = statistics.median(time_runs(make, args.runs) for _ in range(args.repeats))
        base = base or per_run
        extra = (per_run - base) / 8 * 1e6
        print(f"{name:11s} {per_run * 1e6:8.1f} us/run  (+{extra:5.1f} us per span vs no sink)")
    size = (tmp / "bench.jsonl").stat().st_size
    lines = sum(1 for _ in (tmp / "bench.jsonl").open())
    print(f"jsonl: {size / lines:.0f} bytes per span on average")


if __name__ == "__main__":
    main()
