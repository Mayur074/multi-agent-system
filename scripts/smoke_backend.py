"""Check that a real backend can drive the tool loop: a few arithmetic tasks with two tools.

Not a benchmark (four fixed tasks); it answers "does tool calling work end to
end with this model and server?" before spending time on real experiments.
It prints one line per task, writes a JSONL trace, and with ``--record`` saves
every HTTP exchange (credentials removed) for turning into test fixtures.

    # Ollama on Colab or locally
    python scripts/smoke_backend.py --model ollama:qwen2.5:7b --record recordings/ollama.jsonl
    # vLLM (set MAS_VLLM_BASE_URL if not on localhost:8000)
    python scripts/smoke_backend.py --model vllm:Qwen/Qwen2.5-7B-Instruct
    # Hosted, with OPENAI_API_KEY or ANTHROPIC_API_KEY in the environment
    python scripts/smoke_backend.py --model openai:gpt-4o-mini
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from mas import Budget, ToolAgent
from mas.llm import ChatModel, RecordingTransport, UrllibTransport, make_model
from mas.tools import ToolRegistry, tool
from mas.tracing import JsonlSink, Tracer, read_trace, render_summary, summarize


@tool
def add(a: float, b: float) -> float:
    """Add two numbers.

    Args:
        a: First addend.
        b: Second addend.
    """
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers.

    Args:
        a: First factor.
        b: Second factor.
    """
    return a * b


TASKS: list[tuple[str, float]] = [
    ("What is 17 multiplied by 23? Use the tools.", 391),
    ("Add 1234.5 and 765.5 using the tools.", 2000),
    ("Compute (12 + 30) * 3 with the tools, one step at a time.", 126),
    ("A box holds 24 pencils. How many pencils are in 15 boxes? Use the tools.", 360),
]
SYSTEM = (
    "You solve arithmetic with the provided tools. Call a tool for every operation. "
    "When done, reply with the final number only."
)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_number(text: str | None) -> float | None:
    """The last number in a reply, ignoring thousands separators."""
    found = _NUMBER.findall(text or "")
    return float(found[-1].replace(",", "")) if found else None


def run_smoke(model: ChatModel, trace_path: Path) -> int:
    """Run every task; return how many were answered correctly."""
    with Tracer([JsonlSink(trace_path)]) as tracer:
        agent = ToolAgent(
            model,
            name="smoke",
            system_prompt=SYSTEM,
            tools=ToolRegistry([add, multiply]),
            tracer=tracer,
        )
        correct = 0
        for task, expected in TASKS:
            r = agent.run(task, Budget(max_steps=6, max_tokens=8_000, max_wall_s=180))
            got = last_number(r.answer)
            hit = got is not None and abs(got - expected) < 1e-6
            correct += hit
            tools_used = [t.name + ("" if t.ok else f"!{t.error_type}") for t in r.tool_results]
            mark = "ok " if hit else "BAD"
            print(f"{mark} {r.stop_reason:<12} {got!s:>8} (want {expected:g})  tools={tools_used}")
    return correct


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help='e.g. "ollama:qwen2.5:7b"')
    ap.add_argument("--base-url", help="override the server URL (OpenAI-compatible backends)")
    ap.add_argument("--trace", default="traces/smoke.jsonl")
    ap.add_argument("--record", help="save HTTP exchanges to this JSONL file")
    ap.add_argument("--cache-dir", help="cache responses here")
    args = ap.parse_args()
    kwargs: dict[str, object] = {"base_url": args.base_url} if args.base_url else {}
    if args.record:
        kwargs["transport"] = RecordingTransport(UrllibTransport(), args.record)
    model = make_model(args.model, cache_dir=args.cache_dir, **kwargs)
    trace = Path(args.trace)
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.unlink(missing_ok=True)
    correct = run_smoke(model, trace)
    print(f"\n{correct}/{len(TASKS)} correct with {model.name}\n")
    print(render_summary(summarize(read_trace(trace))))


if __name__ == "__main__":
    main()
