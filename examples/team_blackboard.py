"""Four roles sharing one blackboard and one message bus. Offline: every model is scripted.

The orchestrator here is a fixed sequence (planner, researcher, coder,
critic), to show the coordination layer on its own; `orchestrated_team.py`
shows the orchestrator that follows the planner's typed plan. This example
shows:

- each role is built from `default_team()`: its prompt, its tool subset and its
  share of one run budget;
- each role gets `read_state` plus write tools only for the fields it may
  write, and `send_message` only to the recipients its routes allow;
- the critic's first verdict is refused by the state's own rule (a "revise"
  verdict needs a critique), which shows up as a tool error and a state
  rejection in the trace;
- the board's state is snapshotted into the trace after each role, and the
  event log is replayed at the end to check it reproduces the final state.

The question and passages are synthetic, written for this example.

    python examples/team_blackboard.py traces/team.jsonl
    mas-trace summary traces/team.jsonl
"""

from __future__ import annotations

import sys

from mas import Blackboard, Budget, BudgetTracker, Message, blackboard_tools, bus_tools
from mas.llm import ScriptedChatModel, call
from mas.roles import build_agent, role_tracker
from mas.team import TaskState, default_team, new_board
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
    Passage(id="p2", title="Lighthouse", sentences=("A lighthouse guides ships.",)),
]


def scripts() -> dict[str, ScriptedChatModel]:
    """One scripted model per role: the turns a well-behaved model might take."""
    return {
        "planner": ScriptedChatModel(
            [
                Message.assistant(
                    "",
                    [
                        call(
                            "set_plan",
                            value={
                                "steps": [
                                    {
                                        "id": "s1",
                                        "role": "researcher",
                                        "instruction": "find the year Ilse Marek was born",
                                    },
                                    {
                                        "id": "s2",
                                        "role": "researcher",
                                        "instruction": "find when the lighthouse was built",
                                    },
                                    {
                                        "id": "s3",
                                        "role": "coder",
                                        "instruction": "subtract the two years",
                                        "depends_on": ["s1", "s2"],
                                    },
                                ]
                            },
                        )
                    ],
                ),
                "Plan ready.",
            ],
            name="scripted-planner",
        ),
        "researcher": ScriptedChatModel(
            [
                Message.assistant("", [call("read_state", fields=["question", "plan"])]),
                Message.assistant("", [call("search", query="Ilse Marek born")]),
                Message.assistant("", [call("read", passage="Ilse Marek")]),
                Message.assistant("", [call("read", passage="Kettle Bay")]),
                Message.assistant(
                    "",
                    [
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
                    ],
                ),
                Message.assistant(
                    "",
                    [
                        call(
                            "send_message",
                            to="coder",
                            content="Evidence has both years (1921 and 1874); please subtract.",
                        )
                    ],
                ),
                "Evidence recorded; the coder has the subtraction.",
            ],
            name="scripted-researcher",
        ),
        "coder": ScriptedChatModel(
            [
                Message.assistant("", [call("read_messages")]),
                Message.assistant("", [call("calculator", expression="1921 - 1874")]),
                Message.assistant(
                    "",
                    [
                        call(
                            "add_evidence",
                            value={"source": "calculator", "quote": "1921 - 1874 = 47"},
                        ),
                        call("set_draft_answer", value="47"),
                    ],
                ),
                "Draft answer set: 47.",
            ],
            name="scripted-coder",
        ),
        "critic": ScriptedChatModel(
            [
                Message.assistant("", [call("read_state")]),
                # Refused: the state requires a critique before a "revise" verdict.
                Message.assistant("", [call("set_verdict", value="revise")]),
                Message.assistant("", [call("calculator", expression="1874 + 47")]),
                Message.assistant("", [call("set_verdict", value="accept")]),
                "accept",
            ],
            name="scripted-critic",
        ),
    }


def main(path: str) -> Blackboard[TaskState]:
    team = default_team()
    registry = ToolRegistry(
        [*corpus_tools(Corpus(PASSAGES)), calculator, python_tool(PythonSandbox())]
    )
    models = scripts()
    with Tracer([JsonlSink(path)]) as tracer:
        board = new_board(QUESTION, tracer=tracer)
        bus = team.bus()
        team.check(registry, board.policy)
        root = BudgetTracker(Budget(max_steps=40, max_tool_calls=40))
        with tracer.span("run", "team-demo", question=QUESTION):
            board.trace_snapshot("start")
            for role in team.roles:
                bus.send("orchestrator", role.name, f"Your turn: {role.description}.", kind="task")
                agent = build_agent(
                    role,
                    models[role.name],
                    registry,
                    extra_tools=[
                        *blackboard_tools(board, role.name),
                        *bus_tools(bus, role.name),
                    ],
                    tracer=tracer,
                )
                result = agent.run(QUESTION, role_tracker(root, role))
                print(f"{role.name:<10} {result.stop_reason:<12} {result.answer}")
                board.trace_snapshot(f"after_{role.name}")
            if board.state.verdict == "accept" and board.state.draft_answer is not None:
                board.set("orchestrator", "final_answer", board.state.draft_answer)
            board.trace_snapshot("final")
    replayed = Blackboard.replay(TaskState, board.policy, board.initial, board.events)
    if replayed.state != board.state or replayed.head != board.head:
        raise RuntimeError("replaying the event log did not reproduce the final state")
    print(f"final answer: {board.state.final_answer}  (state version {board.version})")
    return board


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "traces/team.jsonl")
