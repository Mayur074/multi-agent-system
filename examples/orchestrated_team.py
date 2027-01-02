"""The orchestrator following a typed plan, with a failed step, a re-plan and a guardrail.

Offline: every role is a scripted model taking the turns a small open model
plausibly would. What happens, in order:

1. The planner's first plan assigns a step to a role that doesn't exist; the
   set_plan tool refuses it (unknown_role) and the planner fixes it in the
   same turn. The plan: researcher finds both years, coder subtracts, critic
   checks.
2. The researcher repeats the same search and the loop guardrail stops its
   turn; the retry (told why) records the evidence.
3. The coder twice answers in prose without writing anything, so it misses its
   output contract and the step fails, which fails the plan.
4. The planner is told what failed and what is done; it first re-submits the
   same plan (refused: repeated_plan), then plans only the missing work.
5. The coder writes the draft, the critic accepts, and the orchestrator writes
   the final answer.

The question and passages are synthetic, written for this example.

    python examples/orchestrated_team.py traces/orchestrated.jsonl
    mas-trace summary traces/orchestrated.jsonl
"""

from __future__ import annotations

import sys
from typing import Any

from mas import Budget, Message, Orchestrator, TeamResult
from mas.llm import ScriptedChatModel, call
from mas.team import default_team
from mas.tools import (
    Corpus,
    Passage,
    PythonSandbox,
    ToolRegistry,
    calculator,
    corpus_tools,
    python_tool,
)
from mas.tracing import JsonlSink, Tracer

QUESTION = "How many years after the Kettle Bay lighthouse was built was Ilse Marek born?"
PASSAGES = [
    Passage(
        id="p0",
        title="Ilse Marek",
        sentences=("Ilse Marek is a painter.", "She was born in Kettle Bay in 1921."),
    ),
    Passage(
        id="p1",
        title="Kettle Bay",
        sentences=("Kettle Bay is a town.", "Its lighthouse was built in 1874."),
    ),
]


def step(id: str, role: str, instruction: str, *deps: str) -> dict[str, Any]:
    return {"id": id, "role": role, "instruction": instruction, "depends_on": list(deps)}


FIRST_PLAN = {
    "steps": [
        step("s1", "researcher", "find the birth year of Ilse Marek and the lighthouse year"),
        step("s2", "coder", "subtract the lighthouse year from the birth year", "s1"),
        step("s3", "critic", "check the draft against the evidence", "s2"),
    ]
}
SECOND_PLAN = {
    "steps": [
        step("s1", "coder", "compute 1921 - 1874 using the recorded evidence"),
        step("s2", "critic", "check the draft against the evidence", "s1"),
    ]
}


def tools(*calls: Any) -> Message:
    return Message.assistant("", list(calls))


def scripts() -> dict[str, ScriptedChatModel]:
    """One scripted model per role."""
    wrong_role = {"steps": [{**FIRST_PLAN["steps"][0], "role": "librarian"}]}
    search = tools(call("search", query="Ilse Marek born"))
    return {
        "planner": ScriptedChatModel(
            [
                tools(call("set_plan", plan=wrong_role)),  # refused: unknown_role
                tools(call("set_plan", plan=FIRST_PLAN)),
                "Plan ready.",
                tools(call("set_plan", plan=FIRST_PLAN)),  # refused: repeated_plan
                tools(call("set_plan", plan=SECOND_PLAN)),
                "New plan ready.",
            ],
            name="scripted-planner",
        ),
        "researcher": ScriptedChatModel(
            [
                search,
                search,  # same result: a note is added
                search,  # third time: the loop guardrail stops the turn
                tools(call("read", passage="Ilse Marek"), call("read", passage="Kettle Bay")),
                tools(
                    call(
                        "add_evidence",
                        value={
                            "source": "Ilse Marek",
                            "quote": "She was born in Kettle Bay in 1921.",
                        },
                    ),
                    call(
                        "add_evidence",
                        value={
                            "source": "Kettle Bay",
                            "quote": "Its lighthouse was built in 1874.",
                        },
                    ),
                ),
                "1921 (born) and 1874 (lighthouse)",
            ],
            name="scripted-researcher",
        ),
        "coder": ScriptedChatModel(
            [
                "1921 - 1874 = 47",  # no write: misses the output contract
                "The answer is 47.",  # still no write: the step fails
                tools(call("calculator", expression="1921 - 1874")),
                tools(
                    call(
                        "add_evidence", value={"source": "calculator", "quote": "1921 - 1874 = 47"}
                    ),
                    call("set_draft_answer", value="47"),
                ),
                "47",
            ],
            name="scripted-coder",
        ),
        "critic": ScriptedChatModel(
            [tools(call("read_state")), tools(call("set_verdict", value="accept")), "accept"],
            name="scripted-critic",
        ),
    }


def registry() -> ToolRegistry:
    return ToolRegistry([*corpus_tools(Corpus(PASSAGES)), calculator, python_tool(PythonSandbox())])


def main(path: str) -> TeamResult:
    with Tracer([JsonlSink(path)]) as tracer:
        orch = Orchestrator(default_team(), scripts(), registry(), tracer=tracer)
        result = orch.run(QUESTION, Budget(max_steps=60, max_tool_calls=60))
    for s in result.steps:
        note = f"  ({s.detail})" if s.detail else ""
        print(f"plan {s.plan_index}  {s.step_id:<4} {s.role:<10} {s.status:<6}{note}")
    print(
        f"{result.stop_reason}: {result.answer}  "
        f"plans {len(result.plans)}  turns {len(result.steps)}  model calls {result.usage.steps}"
    )
    return result


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "traces/orchestrated.jsonl")
