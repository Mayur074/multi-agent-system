"""Sandbox tests. Each one starts a real interpreter, so limits are kept small."""

import os
import signal
import sys
from pathlib import Path

import pytest

from mas.messages import ToolCall
from mas.tools import PythonSandbox, SandboxLimits, format_result, python_tool
from mas.tools.sandbox import _status

pytestmark = pytest.mark.skipif(not hasattr(os, "setsid"), reason="POSIX only")


@pytest.fixture(scope="module")
def box():
    return PythonSandbox(SandboxLimits(timeout_s=3, memory_mb=512))


def test_prints_and_shows_a_final_expression(box):
    r = box.run("x = 6 * 7\nprint('x is', x)\nx + 1")
    assert r.status == "ok"
    assert r.exit_code == 0
    assert r.stdout == "x is 42\n43\n"
    assert r.stderr == ""


def test_a_final_none_is_not_shown(box):
    assert box.run("print('hi')").stdout == "hi\n"  # print() returns None
    assert box.run("None").stdout == ""


def test_exception_traceback_shows_only_the_models_code(box):
    r = box.run("def f():\n    return 1 / 0\n\nf()")
    assert r.status == "error"
    assert 'File "<code>", line 4' in r.stderr
    assert 'File "<code>", line 2, in f' in r.stderr
    assert "return 1 / 0" in r.stderr  # source lines are shown
    assert r.stderr.rstrip().endswith("ZeroDivisionError: division by zero")
    assert "_sandbox_runner" not in r.stderr


def test_syntax_error(box):
    r = box.run("def (:\n")
    assert r.status == "error"
    assert "SyntaxError" in r.stderr
    assert "_sandbox_runner" not in r.stderr


def test_output_before_an_error_is_kept(box):
    r = box.run("print('step 1')\nraise ValueError('bad')")
    assert r.status == "error"
    assert r.stdout == "step 1\n"
    assert "ValueError: bad" in format_result(r)


def test_wall_timeout_kills_a_sleeping_process(box):
    r = box.run("import time\ntime.sleep(30)", limits=SandboxLimits(timeout_s=0.5))
    assert r.status == "timeout"
    assert r.exit_code == -signal.SIGKILL
    assert r.duration_s < 3


def test_cpu_limit_stops_a_busy_loop_before_the_wall_timeout(box):
    r = box.run("while True:\n    pass", limits=SandboxLimits(timeout_s=10, cpu_s=1))
    assert r.status == "timeout"
    assert r.exit_code in (-signal.SIGXCPU, -signal.SIGKILL)
    assert r.duration_s < 5


def test_memory_limit(box):
    r = box.run("x = bytearray(2 * 1024**3)", limits=SandboxLimits(memory_mb=256))
    assert r.status == "memory"


def test_output_flood_hits_the_file_size_limit(box):
    r = box.run(
        "while True:\n    print('x' * 1000)",
        limits=SandboxLimits(max_file_bytes=50_000, max_output_chars=200),
    )
    assert r.status == "output_limit"
    assert r.stdout_truncated
    assert "[output truncated: 200 of" in r.stdout


def test_long_output_is_truncated_but_ok(box):
    r = box.run("print('y' * 5000)", limits=SandboxLimits(max_output_chars=100))
    assert r.status == "ok"
    assert r.stdout_truncated
    assert r.stdout.startswith("y" * 100)
    assert "100 of 5001 bytes shown" in r.stdout


def test_truncation_inside_a_multibyte_character_does_not_fail(box):
    r = box.run("print('\u00e9' * 200)", limits=SandboxLimits(max_output_chars=101))
    assert r.status == "ok"
    assert r.stdout.startswith("\u00e9" * 50 + "\ufffd")


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("import socket\nsocket.socket()", "network access is disabled"),
        ("import socket\nsocket.create_connection(('127.0.0.1', 9))", "network access"),
        ("import os\nos.system('true')", "starting processes"),
        ("import subprocess\nsubprocess.run(['true'])", "importing _posixsubprocess"),
        ("import os\nos.fork()", "starting processes"),
        ("import os\nos.execv('/bin/sh', ['sh'])", "starting processes"),
        ("import os\nos.posix_spawn('/bin/true', ['true'], {})", "starting processes"),
        ("import os\nos.kill(1, 0)", "sending signals"),
        ("import ctypes", "importing ctypes"),
        ("import multiprocessing", "importing multiprocessing"),
        ("open('/tmp/mas_sbx_escape.txt', 'w')", "writing outside the work directory"),
        ("open('../escape.txt', 'a')", "writing outside the work directory"),
        ("import os\nos.open('/tmp/mas_sbx_escape.txt', os.O_CREAT | os.O_WRONLY)", "writing"),
        ("import pathlib\npathlib.Path('/tmp/mas_sbx_escape.txt').write_text('x')", "writing"),
        ("import os\nos.remove('/etc/hostname')", "changing files outside"),
        ("import shutil\nshutil.rmtree('/tmp/does-not-exist')", "changing files outside"),
        ("import os\nos.makedirs('/tmp/mas_sbx_dir/x')", "changing files outside"),
        ("open('a', 'w').close()\nimport os\nos.rename('a', '/tmp/mas_sbx_b')", "changing files"),
        ("import os\nos.symlink('/tmp', 'link')", "changing files outside"),
    ],
)
def test_refused_operations(box, code, reason):
    r = box.run(code)
    assert r.status == "blocked", (r.stdout, r.stderr)
    assert f"[sandbox refused: {reason}" in r.stderr
    assert "PermissionError" in r.stderr or "SandboxViolation" in r.stderr
    assert not Path("/tmp/mas_sbx_escape.txt").exists()
    assert not Path("/tmp/mas_sbx_dir").exists()


def test_a_refusal_wrapped_by_a_library_is_still_reported_as_blocked(box):
    # urllib turns the refused socket into a URLError.
    r = box.run("import urllib.request\nurllib.request.urlopen('http://127.0.0.1:9')")
    assert r.status == "blocked"
    assert "URLError" in r.stderr


def test_a_refusal_the_code_catches_is_visible_but_not_fatal(box):
    r = box.run(
        "import socket\ntry:\n    socket.socket()\nexcept PermissionError:\n    print('ok')"
    )
    assert r.status == "ok"
    assert r.stdout == "ok\n"
    assert "[sandbox refused: network access is disabled" in r.stderr


def test_files_inside_the_work_directory_are_allowed_and_removed_afterwards(box):
    r = box.run(
        "import os\nopen('notes.txt', 'w').write('hi')\nos.mkdir('sub')\n"
        "os.rename('notes.txt', 'sub/n.txt')\nprint(open('sub/n.txt').read())\nprint(os.getcwd())"
    )
    assert r.status == "ok", r.stderr
    out, cwd = r.stdout.splitlines()
    assert out == "hi"
    assert Path(cwd).name == "work"
    assert not Path(cwd).exists()


def test_environment_is_not_inherited(box, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:1")
    r = box.run("import os\nprint(sorted(os.environ))")
    assert "OPENAI_API_KEY" not in r.stdout
    assert "HTTPS_PROXY" not in r.stdout
    assert "PYTHONHASHSEED" in r.stdout


def test_set_output_is_the_same_on_every_run(box):
    code = "print({'apple', 'banana', 'cherry', 'date', 'elderberry'})"
    assert len({box.run(code).stdout for _ in range(3)}) == 1


def test_package_internals_are_not_importable(box):
    r = box.run("import base")  # a module next to the runner
    assert r.status == "error"
    assert "ModuleNotFoundError" in r.stderr


def test_exit_codes(box):
    assert box.run("import sys\nprint('a')\nsys.exit(0)").status == "ok"
    assert box.run("import sys\nsys.exit()").status == "ok"
    # exit(3) is the code's, so it must not read as the runner's memory status.
    r = box.run("import sys\nsys.exit(3)")
    assert r.status == "error"
    assert "SystemExit: 3" in r.stderr
    assert box.run("raise SystemExit('done badly')").status == "error"


def test_threads_work(box):
    r = box.run(
        "import threading\nt = threading.Thread(target=print, args=('t',))\nt.start()\nt.join()"
    )
    assert r.status == "ok"
    assert r.stdout == "t\n"


def test_numpy_loads_although_ctypes_is_refused(box):
    pytest.importorskip("numpy")
    r = box.run("import numpy as np\nprint(int(np.arange(10).sum()))")
    assert r.status == "ok", r.stderr
    assert r.stdout == "45\n"
    # numpy has ctypes loaded, but reaching for it from the code is still refused.
    r = box.run("import numpy as np\nnp.ctypeslib.ctypes.CDLL(None)")
    assert r.status == "blocked"


def test_unicode_round_trip(box):
    assert box.run("print('h\u00e9llo \u2713')").stdout == "h\u00e9llo \u2713\n"


def test_limits_validation():
    assert SandboxLimits(timeout_s=2.5).cpu_s == 3
    assert SandboxLimits(timeout_s=5, cpu_s=2).cpu_s == 2
    with pytest.raises(ValueError, match="greater than 0"):
        SandboxLimits(timeout_s=0)
    with pytest.raises(ValueError, match="greater than or equal to 64"):
        SandboxLimits(memory_mb=10)


@pytest.mark.parametrize(
    ("returncode", "kwargs", "status"),
    [
        (0, {}, "ok"),
        (1, {}, "error"),
        (3, {}, "memory"),
        (4, {}, "blocked"),
        (5, {}, "output_limit"),
        (1, {"file_limit_hit": True}, "output_limit"),
        (-signal.SIGKILL, {"timed_out": True}, "timeout"),
        (-signal.SIGXCPU, {}, "timeout"),
        (-signal.SIGSEGV, {}, "crashed"),
        (-signal.SIGABRT, {"stderr": "Fatal Python error: out of memory"}, "memory"),
        (2, {"stderr": "Python was stopped because it couldn't allocate memory."}, "memory"),
        (2, {"stderr": "can't open file"}, "error"),
        (0, {"timed_out": True}, "timeout"),
    ],
)
def test_status_mapping(returncode, kwargs, status):
    args = {"timed_out": False, "file_limit_hit": False, **kwargs}
    assert _status(returncode, **args) == status


def test_python_tool_results():
    tool = python_tool(PythonSandbox(SandboxLimits(timeout_s=1)))
    assert tool.name == "python"
    assert "1-second time limit" in tool.spec.description
    assert tool.spec.parameters["required"] == ["code"]

    ok = tool.invoke(ToolCall(id="1", name="python", arguments={"code": "print(2 + 2)"}))
    assert ok.ok
    assert ok.content == "stdout:\n4"

    silent = tool.invoke(ToolCall(id="2", name="python", arguments={"code": "x = 1"}))
    assert silent.ok
    assert silent.content == "(no output; use print() to show values)"

    err = tool.invoke(ToolCall(id="3", name="python", arguments={"code": "print('a')\nint('x')"}))
    assert err.error_type == "python_error"
    assert err.content.startswith("Error: the code raised an exception (status: error).")
    assert "stdout:\na" in err.content
    assert "ValueError: invalid literal" in err.content

    slow = tool.invoke(
        ToolCall(id="4", name="python", arguments={"code": "import time\ntime.sleep(5)"})
    )
    assert slow.error_type == "python_timeout"

    empty = tool.invoke(ToolCall(id="5", name="python", arguments={"code": ""}))
    assert empty.error_type == "invalid_arguments"


def test_custom_interpreter_path_is_used():
    box = PythonSandbox(python=sys.executable)
    assert box.run("import sys\nprint(sys.flags.no_user_site)").stdout == "1\n"
