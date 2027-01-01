"""The README's Python example must run and print what the README says it prints."""

import contextlib
import io
import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_example_runs_and_matches_comment():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.S)
    assert blocks, "README has no python example"
    code = blocks[0]
    expected = re.search(r"print\(.*\)\s+#\s*(.+)", code).group(1).strip()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {"__name__": "readme"})
    assert out.getvalue().strip() == expected


def test_readme_benchmark_tools_example():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.S)
    (code,) = [b for b in blocks if "corpus_tools" in b]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {"__name__": "readme"})
    lines = out.getvalue().splitlines()
    assert lines == [
        "1. [p0] Kettle Bay (score 0.58)",
        "   Its lighthouse was built in 1874.",
        "0.3",
        "stdout:",
        "5050",
    ]
    # The comments in the README show the same output.
    for line in lines[:3]:
        assert f"# {line}" in code
    assert "# stdout:\\n5050" in code


def test_readme_shared_state_example():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.S)
    (code,) = [b for b in blocks if "new_board" in b]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "README.md", "exec"), {"__name__": "readme"})
    lines = out.getvalue().splitlines()
    assert lines == [
        "permission_denied",
        "['read_state', 'set_critique', 'set_verdict']",
        "['orchestrator']",
    ]
    for line in lines:
        assert f"# {line}" in code
