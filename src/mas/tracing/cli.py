"""`mas-trace`: summarise or print the span tree of JSONL trace files.

    mas-trace summary traces/run.jsonl [more.jsonl ...] [--json]
    mas-trace tree traces/run.jsonl [--trace TRACE_ID]

Exit status: 0 on success, 2 if a file is missing or malformed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from mas.tracing.summary import TraceFormatError, read_trace, render_summary, render_tree, summarize


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit status."""
    parser = argparse.ArgumentParser(prog="mas-trace", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_sum = sub.add_parser("summary", help="totals, per-agent and per-tool tables")
    p_sum.add_argument("paths", nargs="+")
    p_sum.add_argument("--json", action="store_true", help="print the summary as JSON")
    p_tree = sub.add_parser("tree", help="indented span tree")
    p_tree.add_argument("path")
    p_tree.add_argument("--trace", dest="trace_id", help="only this trace id")
    args = parser.parse_args(argv)

    paths = args.paths if args.command == "summary" else [args.path]
    spans = []
    for path in paths:
        try:
            spans.extend(read_trace(path))
        except FileNotFoundError:
            print(f"mas-trace: no such file: {path}", file=sys.stderr)
            return 2
        except TraceFormatError as exc:
            print(f"mas-trace: {exc}", file=sys.stderr)
            return 2

    if args.command == "summary":
        summary = summarize(spans)
        print(summary.model_dump_json(indent=2) if args.json else render_summary(summary))
    else:
        tree = render_tree(spans, args.trace_id)
        if not tree:
            print("mas-trace: no spans" + (f" for trace {args.trace_id}" if args.trace_id else ""),
                  file=sys.stderr)  # fmt: skip
            return 2
        print(tree)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
