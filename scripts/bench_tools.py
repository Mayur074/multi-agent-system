"""Latency of the benchmark tools: sandbox start-up, BM25 index and query, calculator.

    python scripts/bench_tools.py --repeats 20

Sandbox numbers are per call (a fresh interpreter each time), median and p90 of
`--repeats` runs. The corpus is synthetic (random words), sized like a HotpotQA
distractor item (10 passages of about 60 words) and 100 times larger.
"""

from __future__ import annotations

import argparse
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable

from mas.tools import Corpus, Passage, PythonSandbox, evaluate


def _timed(fn: Callable[[], object], repeats: int) -> tuple[float, float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    samples.sort()
    p90 = samples[min(len(samples) - 1, int(0.9 * len(samples)))]
    return statistics.median(samples), p90


def _passages(n: int, rng: random.Random) -> list[Passage]:
    vocab = [f"w{i}" for i in range(2_000)]
    return [
        Passage(
            id=f"p{i}",
            title=" ".join(rng.choices(vocab, k=2)),
            text=" ".join(rng.choices(vocab, k=60)),
        )
        for i in range(n)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    rng = random.Random(0)
    print(
        f"python {platform.python_version()} on {platform.machine()}, {platform.processor() or '?'}"
    )

    box = PythonSandbox()
    rows: list[tuple[str, float, float]] = []
    for label, code in [
        ("sandbox: print(1)", "print(1)"),
        ("sandbox: sum(range(10**6))", "print(sum(range(10**6)))"),
        ("sandbox: import numpy", "import numpy\nprint(numpy.__version__)"),
    ]:
        first = box.run(code)  # also warms the OS file cache
        if first.status != "ok":
            print(f"skipping {label}: {first.stderr[:200]}", file=sys.stderr)
            continue
        rows.append((label, *_timed(lambda c=code: box.run(c), args.repeats)))

    for n in (10, 1_000):
        passages = _passages(n, rng)
        rows.append((f"bm25: index {n} passages", *_timed(lambda p=passages: Corpus(p), 50)))
        corpus = Corpus(passages)
        rows.append(
            (f"bm25: query {n} passages", *_timed(lambda c=corpus: c.search("w1 w2 w3 w4", 5), 200))
        )
    rows.append(
        ("calculator: (120 - 35) * 4 / 5", *_timed(lambda: evaluate("(120 - 35) * 4 / 5"), 2_000))
    )

    width = max(len(r[0]) for r in rows)
    print(f"{'':{width}}  {'median':>10}  {'p90':>10}")
    for label, med, p90 in rows:
        print(f"{label:{width}}  {med * 1e3:8.3f}ms  {p90 * 1e3:8.3f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
