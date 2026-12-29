"""The example scripts must keep working as the API changes."""

import runpy
from pathlib import Path

from mas.tracing import read_trace, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_traced_run_example_writes_a_trace_with_both_failure_paths(tmp_path, capsys):
    mod = runpy.run_path(str(ROOT / "examples" / "traced_run.py"))
    path = tmp_path / "demo.jsonl"
    mod["main"](str(path))
    assert capsys.readouterr().out.strip() == "12 x 7 = 84.0"
    s = summarize(read_trace(path))
    assert (s.traces, s.orphans, s.retries, s.tool_errors) == (1, 0, 1, 1)
    assert {a.name for a in s.agents} == {"planner", "solver"}
