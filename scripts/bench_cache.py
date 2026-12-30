"""Measure what the response cache costs per call: key hashing, and a hit read from disk.

Transcripts are synthetic (repeated user/assistant/tool turns with ~200-character
contents, plus 4 tool specs), sized to look like agent runs of 4 to 64 messages.
For each size it reports the median over repeats of the mean time to compute the
key, and to answer a call from a warm cache entry (key + file read + validation).

    python scripts/bench_cache.py --calls 500 --repeats 5
"""

from __future__ import annotations

import argparse
import platform
import statistics
import tempfile
import time
from collections.abc import Callable

from mas import Message
from mas.llm import CachedChatModel, ChatParams, ScriptedChatModel, call
from mas.tools import tool


@tool
def search(query: str, k: int = 5) -> str:
    """Search the passage corpus.

    Args:
        query: What to look for.
        k: How many passages to return.
    """
    return query


SPECS = [search.spec] * 4
TEXT = "lorem ipsum dolor sit amet " * 8  # ~216 characters


def transcript(n: int) -> list[Message]:
    msgs = [Message.system("You are a researcher."), Message.user("Question: " + TEXT)]
    i = 0
    while len(msgs) < n:
        cid = f"c{i}"
        msgs.append(Message.assistant("", [call("search", cid, query=TEXT[:40], k=3)]))
        msgs.append(Message.tool(cid, "search", TEXT))
        i += 1
    return msgs[:n]


def timed(fn: Callable[[], object], calls: int, repeats: int) -> float:
    means = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        means.append((time.perf_counter() - start) / calls)
    return statistics.median(means)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calls", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    print(f"{platform.machine()} {platform.processor() or ''} Python {platform.python_version()}")
    print(f"{'messages':>8}  {'key us':>8}  {'hit us':>8}  {'entry KB':>8}")
    params = ChatParams()
    for n in (4, 16, 64):
        msgs = transcript(n)
        with tempfile.TemporaryDirectory() as d:
            m = CachedChatModel(ScriptedChatModel(["an answer"]), d)
            m.chat(msgs, SPECS, params)  # fills the entry
            key_s = timed(
                lambda m=m, msgs=msgs: m.key(msgs, SPECS, params), args.calls, args.repeats
            )
            hit_s = timed(
                lambda m=m, msgs=msgs: m.chat(msgs, SPECS, params), args.calls, args.repeats
            )
            size = m.path_for(m.key(msgs, SPECS, params)).stat().st_size
        print(f"{n:>8}  {key_s * 1e6:>8.1f}  {hit_s * 1e6:>8.1f}  {size / 1024:>8.2f}")


if __name__ == "__main__":
    main()
