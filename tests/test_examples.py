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


def test_smoke_backend_script_runs_against_a_scripted_model(tmp_path, capsys):
    from mas import Message
    from mas.llm import ScriptedChatModel, call

    mod = runpy.run_path(str(ROOT / "scripts" / "smoke_backend.py"))
    script = [
        Message.assistant("", [call("multiply", a=17, b=23)]), "391",
        Message.assistant("", [call("add", a="1234.5", b=765.5)]), "The sum is 2,000.",
        "126",  # answers without tools: still scored on the number
        Message.assistant("", [call("multiply", a=24)]), "I could not compute it",
    ]  # fmt: skip
    correct = mod["run_smoke"](ScriptedChatModel(script), tmp_path / "t.jsonl")
    out = capsys.readouterr().out.splitlines()
    assert correct == 3
    assert out[-1].startswith("BAD") and "multiply!invalid_arguments" in out[-1]
    assert summarize(read_trace(tmp_path / "t.jsonl")).agents[0].runs == 4
    assert mod["last_number"]("about -1,234.50 units") == -1234.5
    assert mod["last_number"]("none") is None


def test_bench_cache_script_runs(capsys, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["bench_cache.py", "--calls", "2", "--repeats", "1"])
    runpy.run_path(str(ROOT / "scripts" / "bench_cache.py"), run_name="__main__")
    assert len(capsys.readouterr().out.splitlines()) == 5
