"""Cost of the coordination layer: blackboard writes, replay, bus messages, prompt size.

Every blackboard write rebuilds and validates the whole state model, so an
append costs more as a list field grows. This measures how much, plus replay
and bus throughput, and counts how many characters of tool schema the
coordination tools add to each role's request (the part that costs tokens on
every model call).

    python scripts/bench_coordination.py --repeats 5
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from mas import Blackboard, FieldRule, MessageBus, WritePolicy, blackboard_tools, bus_tools
from mas.team import Evidence, default_team, new_board
from mas.tools import Corpus, Passage, PythonSandbox, calculator, corpus_tools, python_tool


class Log(BaseModel):
    """A state with an unbounded append-only list, to see how writes scale."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: tuple[Evidence, ...] = ()
    note: str = ""


LOG_POLICY = WritePolicy(
    rules={
        "items": FieldRule(writers=frozenset({"w"}), mode="append"),
        "note": FieldRule(writers=frozenset({"w"})),
    }
)
ITEM = {"source": "Kettle Bay", "quote": "Its lighthouse was built in 1874."}


def median_us(fn: Callable[[], None], n: int, repeats: int) -> float:
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        runs.append((time.perf_counter() - t0) / n * 1e6)
    return statistics.median(runs)


def write_cost(size: int, n: int, repeats: int) -> tuple[float, float]:
    """Median microseconds per append and per scalar set, with `size` items already present.

    Each append is timed on its own fresh board, so the list doesn't grow
    during the measurement.
    """
    initial = Log(items=tuple(Evidence(**ITEM) for _ in range(size)))
    runs = []
    for _ in range(repeats):
        boards = [Blackboard(Log, LOG_POLICY, initial) for _ in range(n)]
        total = 0.0
        for board in boards:
            t0 = time.perf_counter()
            board.append("w", "items", ITEM)
            total += time.perf_counter() - t0
        runs.append(total / n * 1e6)
    board = Blackboard(Log, LOG_POLICY, initial)
    set_us = median_us(lambda: board.set("w", "note", "x"), n, repeats)
    return statistics.median(runs), set_us


def replay_cost(events: int, repeats: int) -> float:
    board = Blackboard(Log, LOG_POLICY, {})
    for i in range(events):
        board.set("w", "note", f"n{i}")
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        Blackboard.replay(Log, LOG_POLICY, {}, board.events)
        runs.append(time.perf_counter() - t0)
    return statistics.median(runs) * 1e3


def bus_cost(n: int, repeats: int) -> float:
    bus = MessageBus(["a", "b"])

    def one() -> None:
        bus.send("a", "b", "please subtract 1874 from 1921")
        bus.receive("b")

    return median_us(one, n, repeats)


def spec_chars() -> list[tuple[str, int, int]]:
    """Per role: characters of its own tool specs, and of the coordination tools added."""
    corpus = Corpus([Passage(id="p0", title="T", text="x")])
    tools = {t.name: t for t in [*corpus_tools(corpus), calculator, python_tool(PythonSandbox())]}
    team = default_team()
    bus = team.bus()
    board = new_board("Q?")
    rows = []
    for role in team.roles:
        own = sum(len(json.dumps(tools[n].spec.to_openai())) for n in role.tools)
        extra = [*blackboard_tools(board, role.name), *bus_tools(bus, role.name)]
        rows.append((role.name, own, sum(len(json.dumps(t.spec.to_openai())) for t in extra)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writes", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    print(f"# {platform.processor() or platform.machine()}, Python {platform.python_version()}")
    print("items_present  append_us  set_us")
    for size in (0, 50, 500, 5000):
        a, s = write_cost(size, args.writes, args.repeats)
        print(f"{size:<13}  {a:9.1f}  {s:6.1f}")
    print(f"replay 1000 events: {replay_cost(1000, args.repeats):.1f} ms")
    print(f"bus send+receive: {bus_cost(args.writes * 10, args.repeats):.1f} us")
    board = new_board("Q?")
    board_us = median_us(
        lambda: board.set("researcher", "draft_answer", "1874"), args.writes, args.repeats
    )
    print(f"TaskState set (default team board): {board_us:.1f} us")
    print("role        own_tool_spec_chars  coordination_spec_chars")
    for name, own, extra in spec_chars():
        print(f"{name:<10}  {own:19d}  {extra:23d}")


if __name__ == "__main__":
    main()
