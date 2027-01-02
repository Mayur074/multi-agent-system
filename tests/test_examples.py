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


def test_team_blackboard_example(tmp_path, capsys):
    from mas.tracing import render_summary

    mod = runpy.run_path(str(ROOT / "examples" / "team_blackboard.py"))
    path = tmp_path / "team.jsonl"
    board = mod["main"](str(path))
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "final answer: 47  (state version 7)"
    assert board.state.verdict == "accept"
    assert [r.code for r in board.rejections] == ["invalid_value"]
    spans = read_trace(path)
    s = summarize(spans)
    assert (s.traces, s.orphans, s.state_writes, s.messages) == (1, 0, 7, 5)
    assert s.state_rejections == {"invalid_value": 1}
    assert s.message_rejections == {}
    assert "state writes 7  refused 1 (invalid_value=1)  messages 5  refused 0" in render_summary(s)
    snaps = [sp for sp in spans if sp.name.startswith("state:")]
    assert [sp.name for sp in snaps] == [
        "state:start",
        "state:after_planner",
        "state:after_researcher",
        "state:after_coder",
        "state:after_critic",
        "state:final",
    ]
    assert [sp.attributes["version"] for sp in snaps] == [0, 1, 3, 5, 6, 7]
    assert snaps[-1].attributes["state"]["final_answer"] == "47"


def test_bench_coordination_script_runs(capsys, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["bench_coordination.py", "--writes", "2", "--repeats", "1"])
    runpy.run_path(str(ROOT / "scripts" / "bench_coordination.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "replay 1000 events" in out
    assert out.strip().splitlines()[-1].startswith("critic")


def test_orchestrated_team_example(tmp_path, capsys):
    mod = runpy.run_path(str(ROOT / "examples" / "orchestrated_team.py"))
    path = tmp_path / "orchestrated.jsonl"
    result = mod["main"](str(path))
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "answered: 47  plans 2  turns 8  model calls 20"
    assert [(s.plan_index, s.step_id, s.status) for s in result.steps] == [
        (0, "plan", "done"),
        (0, "s1", "failed"),
        (0, "s1", "done"),
        (0, "s2", "failed"),
        (0, "s2", "failed"),
        (1, "plan", "done"),
        (1, "s1", "done"),
        (1, "s2", "done"),
    ]
    s = summarize(read_trace(path))
    assert (s.traces, s.orphans) == (1, 0)
    planner = next(t for t in s.tools if t.name == "set_plan")
    assert planner.error_types == {"unknown_role": 1, "repeated_plan": 1}
    assert next(a for a in s.agents if a.name == "researcher").stop_reasons == {
        "final_answer": 1,
        "guardrail": 1,
    }
