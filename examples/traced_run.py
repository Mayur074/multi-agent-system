"""Two agents under one run span, traced to JSONL. Offline: the models are scripted.

The script includes one rate-limit error (retried after the server's
Retry-After) and one tool call with a bad argument (returned to the model,
which corrects it), so the trace shows both failure paths.

    python examples/traced_run.py traces/demo.jsonl
    mas-trace summary traces/demo.jsonl
    mas-trace tree traces/demo.jsonl
"""

from __future__ import annotations

import random
import sys

from mas import Budget, BudgetTracker, Message, RetryPolicy, ToolAgent, TransientModelError
from mas.llm import Pricing, ScriptedChatModel, call
from mas.tools import ToolRegistry, tool
from mas.tracing import JsonlSink, Tracer


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers.

    Args:
        a: First factor.
        b: Second factor.
    """
    return a * b


def main(path: str) -> None:
    pricing = Pricing(input_per_mtok=0.15, output_per_mtok=0.60)
    planner_model = ScriptedChatModel(
        [
            TransientModelError("rate limited", status=429, retry_after=0.01),
            "1. multiply 12 by 7. 2. report the product.",
        ],
        name="scripted-planner",
        pricing=pricing,
    )
    solver_model = ScriptedChatModel(
        [
            Message.assistant("", [call("multiply", a=12, b="seven")]),
            Message.assistant("", [call("multiply", a=12, b=7)]),
            lambda messages, tools: f"12 x 7 = {messages[-1].content}",
        ],
        name="scripted-solver",
        pricing=pricing,
    )
    with Tracer([JsonlSink(path)]) as tracer:
        common = {"tracer": tracer, "retry": RetryPolicy(), "rng": random.Random(0)}
        planner = ToolAgent(planner_model, name="planner", **common)
        solver = ToolAgent(solver_model, name="solver", tools=ToolRegistry([multiply]), **common)
        run_budget = BudgetTracker(Budget(max_steps=10, max_retries=3))
        with tracer.span("run", "demo", question="What is 12 times 7?"):
            plan = planner.run("Plan: what is 12 times 7?", run_budget.child(Budget(max_steps=2)))
            answer = solver.run(plan.answer or "", run_budget.child(Budget(max_steps=4)))
    print(answer.answer)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "traces/demo.jsonl")
