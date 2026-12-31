"""Run model-written Python in a separate, limited process, and the `python` tool over it.

Each call starts a fresh interpreter (``python -s -B``) in a new session with:

- an empty temporary work directory as cwd, ``HOME`` and ``TMPDIR``, deleted afterwards;
- a fixed environment: no inherited variables, so API keys and proxy settings
  never reach the code, ``PYTHONHASHSEED=0`` so set and dict-of-set output is
  the same on every run, and one thread for BLAS/OpenMP so numpy fits the
  memory limit;
- resource limits: address space, CPU seconds, maximum file size (stdout and
  stderr go to files, so this also caps output), no core dumps;
- a wall-clock timeout, after which the whole process group is killed;
- a PEP 578 audit hook that refuses sockets, starting processes, signals,
  ctypes, and writes, deletions or renames outside the work directory.

What this is and isn't: it contains the mistakes a model makes (an infinite
loop, a huge allocation, printing a million lines, ``rm`` on the wrong path)
and the obvious escape attempts. It is not a boundary against code written by
someone trying to break out: audit hooks don't see what C extensions do, and
reads anywhere on the filesystem are allowed (imports need them). For untrusted
users, run this inside a container or a gVisor/Firecracker VM with no network.
The benchmark code here is written by the model under test, so the threat is
accidents, which this covers. Linux and macOS only (needs `resource`); memory
limits are not enforced on macOS.

Calls are stateless: variables don't survive between calls. That keeps runs
reproducible and lets calls run in parallel, at the cost of the model resending
setup code. Running a final bare expression prints its value, like a notebook.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mas.errors import ToolError
from mas.tools import _sandbox_runner as runner
from mas.tools.base import Tool, tool

logger = logging.getLogger(__name__)

SandboxStatus = Literal["ok", "error", "timeout", "memory", "output_limit", "blocked", "crashed"]
_RUNNER_PATH = Path(runner.__file__).resolve()
_TRUNCATION = "\n... [output truncated: {shown} of {total} bytes shown]"


class SandboxLimits(BaseModel):
    """Limits for one sandboxed run.

    `cpu_s` defaults to `timeout_s`. `max_file_bytes` caps every file the code
    writes, including its stdout and stderr; `max_output_chars` is how much of
    each stream comes back.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout_s: float = Field(10.0, gt=0, le=600)
    cpu_s: int | None = Field(None, ge=1, le=600)
    memory_mb: int = Field(512, ge=64, le=16_384)
    max_file_bytes: int = Field(1_000_000, ge=1_000)
    max_output_chars: int = Field(4_000, ge=100)

    @model_validator(mode="after")
    def _cpu_default(self) -> SandboxLimits:
        if self.cpu_s is None:
            object.__setattr__(self, "cpu_s", max(1, int(self.timeout_s + 0.999)))
        return self


class SandboxResult(BaseModel):
    """What a sandboxed run did. `exit_code` is negative when a signal ended it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: SandboxStatus
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def ok(self) -> bool:
        """True when the code ran to the end without an exception."""
        return self.status == "ok"


def _env(workdir: str) -> dict[str, str]:
    return {
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }


def _read_capped(path: Path, limit: int) -> tuple[str, bool]:
    total = path.stat().st_size
    with path.open("rb") as f:
        data = f.read(limit)
    # A cut in the middle of a multi-byte character becomes one replacement character.
    text = data.decode("utf-8", errors="replace")
    if total > limit:
        return text + _TRUNCATION.format(shown=limit, total=total), True
    return text, False


class PythonSandbox:
    """Runs code in a fresh, limited subprocess. Thread-safe; every run is independent.

    Args:
        limits: Resource limits for each run.
        python: The interpreter to run. Defaults to the current one, so the
            code sees the same installed packages (numpy, sympy, ...).
    """

    def __init__(self, limits: SandboxLimits | None = None, *, python: str | None = None) -> None:
        if not hasattr(os, "setsid"):
            raise RuntimeError("PythonSandbox needs a POSIX system (Linux or macOS)")
        self.limits = limits or SandboxLimits()
        self.python = python or sys.executable

    def run(self, code: str, *, limits: SandboxLimits | None = None) -> SandboxResult:
        """Run `code` and report what happened. Never raises for anything the code does."""
        lim = limits or self.limits
        with tempfile.TemporaryDirectory(prefix="mas-sbx-") as tmp:
            base = Path(tmp)
            work = base / "work"
            work.mkdir()
            code_file = base / "code.py"
            code_file.write_text(code, encoding="utf-8")
            out_path, err_path = base / "stdout", base / "stderr"
            payload = json.dumps(
                {
                    "memory_mb": lim.memory_mb,
                    "cpu_s": lim.cpu_s,
                    "max_file_bytes": lim.max_file_bytes,
                }
            )
            cmd = [self.python, "-s", "-B", str(_RUNNER_PATH), str(work), str(code_file), payload]
            start = time.perf_counter()
            with out_path.open("wb") as out, err_path.open("wb") as err:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    cwd=work,
                    env=_env(str(work)),
                    start_new_session=True,
                    close_fds=True,
                )
                # Not proc.wait(timeout=...): with a timeout, CPython polls with sleeps that
                # double from 0.5 ms up to 50 ms, so a run that ends at 31 ms is noticed at
                # about 63 ms. A blocking wait returns as soon as the child exits, and a timer
                # thread does the killing.
                fired = threading.Event()

                def on_timeout() -> None:
                    fired.set()
                    _kill_group(proc.pid)

                timer = threading.Timer(lim.timeout_s, on_timeout)
                timer.daemon = True
                timer.start()
                try:
                    proc.wait()
                finally:
                    timer.cancel()
                    _kill_group(proc.pid)  # anything left in the group
                    proc.wait()
            duration = time.perf_counter() - start
            # The timer can fire just after a normal exit; only a kill counts as a timeout.
            timed_out = fired.is_set() and proc.returncode == -signal.SIGKILL
            stdout, out_trunc = _read_capped(out_path, lim.max_output_chars)
            stderr, err_trunc = _read_capped(err_path, lim.max_output_chars)
            file_limit_hit = max(out_path.stat().st_size, err_path.stat().st_size) >= (
                lim.max_file_bytes
            )
        status = _status(
            proc.returncode, timed_out=timed_out, file_limit_hit=file_limit_hit, stderr=stderr
        )
        if status == "crashed" or proc.returncode == runner.EXIT_SETUP:
            logger.warning("sandbox run ended with %s (exit %s)", status, proc.returncode)
        return SandboxResult(
            status=status,
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
        )


def _kill_group(pid: int) -> None:
    # The child leads its own session, so this also reaches anything it managed to start.
    # After the leader is reaped its pid can't be reused while the group still exists,
    # so this never signals an unrelated process.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


# Exit codes the runner never uses itself; with one of these phrases on stderr, the
# interpreter died from a failed allocation rather than raising MemoryError (some
# sandboxed hosts make allocation failure fatal; stock CPython raises MemoryError).
_FOREIGN_EXIT = {2, 120, 134}
_OOM_PHRASES = (
    "couldn't allocate memory",
    "cannot allocate memory",
    "memoryerror",
    "out of memory",
)


def _status(
    returncode: int, *, timed_out: bool, file_limit_hit: bool, stderr: str = ""
) -> SandboxStatus:
    if timed_out or returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        # SIGKILL without our timeout is the CPU hard limit (or the kernel OOM killer,
        # which RLIMIT_AS normally pre-empts with a MemoryError).
        return "timeout"
    if returncode == runner.EXIT_OK:
        return "ok"
    if returncode == runner.EXIT_MEMORY:
        return "memory"
    if returncode == runner.EXIT_BLOCKED:
        return "blocked"
    if returncode == runner.EXIT_OUTPUT_LIMIT:
        return "output_limit"
    if returncode == runner.EXIT_ERROR and file_limit_hit:
        return "output_limit"
    if (returncode < 0 or returncode in _FOREIGN_EXIT) and any(
        p in stderr.lower() for p in _OOM_PHRASES
    ):
        return "memory"
    if returncode < 0:
        return "crashed"  # SIGSEGV, SIGABRT: usually a C extension failing an allocation
    return "error"


_STATUS_HINTS: dict[str, str] = {
    "timeout": "the code ran past the time limit; look for an infinite loop or use a faster method",
    "memory": "the code ran out of memory; work with smaller data",
    "output_limit": "the code printed too much; print only the values you need",
    "blocked": "the sandbox refused an operation (no network, processes or writes outside "
    "the work directory)",
    "crashed": "the interpreter crashed, often from a failed allocation in a C extension",
    "error": "the code raised an exception",
}


def format_result(result: SandboxResult) -> str:
    """The text the model sees for a run: stdout, then stderr, labeled."""
    parts = []
    if result.stdout:
        parts.append(f"stdout:\n{result.stdout.rstrip()}")
    if result.stderr:
        parts.append(f"stderr:\n{result.stderr.rstrip()}")
    if result.ok:
        return "\n".join(parts) if parts else "(no output; use print() to show values)"
    hint = _STATUS_HINTS[result.status]
    return f"{hint} (status: {result.status}).\n" + "\n".join(parts)


def python_tool(sandbox: PythonSandbox | None = None, *, name: str = "python") -> Tool:
    """A tool that runs Python in `sandbox` (a default one if not given).

    A failed run is a tool error with type ``python_<status>`` (``python_error``,
    ``python_timeout``, ...), so traces count failures by kind; the message still
    includes whatever the code printed before it failed.
    """
    box = sandbox or PythonSandbox()
    secs = f"{box.limits.timeout_s:g}"

    def python(code: Annotated[str, Field(min_length=1, max_length=20_000)]) -> str:
        result = box.run(code)
        text = format_result(result)
        if not result.ok:
            raise ToolError(f"python_{result.status}", text)
        return text

    python.__doc__ = f"""Run Python 3 code and return what it prints. Each call starts fresh:
        variables do not carry over between calls. The standard library is available; there
        is no network access and a {secs}-second time limit. The value of a final bare
        expression is printed.

        Args:
            code: A complete Python program.
        """
    return tool(python, name=name)
