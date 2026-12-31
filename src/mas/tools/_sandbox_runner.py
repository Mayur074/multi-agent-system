"""Child-process entry point for `PythonSandbox`. Not imported by the package.

Run as ``python -s -B _sandbox_runner.py WORKDIR CODE_FILE LIMITS_JSON`` with
stdout and stderr already redirected to files by the parent. In order, it:

1. drops its own directory from ``sys.path`` (so code can't import package internals),
2. sets resource limits (address space, CPU seconds, file size, no core dumps),
3. compiles the code, turning a final bare expression into a printed value the
   way a notebook cell does,
4. installs an audit hook that refuses sockets, process creation, ctypes, and
   file writes or deletions outside WORKDIR, then
5. runs the code and exits with a status code the parent maps to a result.

Audit hooks (PEP 578) can't be removed once added, but they are not a security
boundary against code written to escape: C extensions can skip them. They stop
the mistakes and casual attempts a model makes. Real isolation needs a
container or VM; see docs in `mas.tools.sandbox`.

Only the standard library is used here, and nothing from `mas`.
"""

import ast
import builtins
import contextlib
import errno
import json
import linecache
import os
import resource
import signal
import sys
import traceback

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_MEMORY = 3
EXIT_BLOCKED = 4
EXIT_OUTPUT_LIMIT = 5
EXIT_SETUP = 6

CODE_NAME = "<code>"
# Libraries imported before the hook when the code imports them (see _preload).
PRELOAD = frozenset({"numpy", "pandas", "scipy", "sympy"})

_BLOCKED_EVENTS = {
    "socket.__new__": "network access is disabled",
    "socket.getaddrinfo": "network access is disabled",
    "socket.gethostbyname": "network access is disabled",
    "socket.gethostbyaddr": "network access is disabled",
    "subprocess.Popen": "starting processes is disabled",
    "os.system": "starting processes is disabled",
    "os.exec": "starting processes is disabled",
    "os.posix_spawn": "starting processes is disabled",
    "os.spawn": "starting processes is disabled",
    "os.fork": "starting processes is disabled",
    "os.forkpty": "starting processes is disabled",
    "os.kill": "sending signals is disabled",
    "os.killpg": "sending signals is disabled",
    "ctypes.dlopen": "ctypes is disabled",
    "ctypes.dlsym": "ctypes is disabled",
    "ctypes.cdata": "ctypes is disabled",
    "webbrowser.open": "opening a browser is disabled",
}
# Modules whose import is refused: direct process creation with no audit event, and ctypes.
_BLOCKED_MODULES = {"_posixsubprocess", "ctypes", "_ctypes", "multiprocessing", "pty"}
# Events whose first argument is a path that must be inside the work directory.
_PATH_EVENTS = {
    "os.remove",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "os.utime",
    "shutil.rmtree",
    "os.symlink",
    "os.link",
    "os.rename",
}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


class SandboxViolation(PermissionError):
    """Raised by the audit hook when code tries something the sandbox refuses."""


def _set_limits(limits: dict) -> None:
    mem = int(limits["memory_mb"]) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    cpu = int(limits["cpu_s"])
    # Soft limit sends SIGXCPU; the hard limit one second later is SIGKILL.
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    fsize = int(limits["max_file_bytes"])
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Without this, exceeding RLIMIT_FSIZE kills the process with SIGXFSZ and no message;
    # ignored, the write fails with EFBIG, which is reported as an output limit.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)


_refusals: list[str] = []


def _make_hook(workdir: str):  # noqa: ANN202
    root = os.path.realpath(workdir)

    def inside(path: object) -> bool:
        if isinstance(path, int):  # an already-open descriptor
            return True
        try:
            p = os.path.realpath(os.fsdecode(path))
        except (TypeError, ValueError):
            return False
        return p == root or p.startswith(root + os.sep) or p == os.devnull

    def refuse(reason: str) -> None:
        # Also noted on stderr, so a refusal the code catches and ignores is still visible.
        _refusals.append(reason)
        sys.stderr.write(f"[sandbox refused: {reason}]\n")
        raise SandboxViolation(f"sandbox: {reason}")

    def hook(event: str, args: tuple) -> None:
        if event in _BLOCKED_EVENTS:
            refuse(f"{_BLOCKED_EVENTS[event]} ({event})")
        if event == "import" and args and args[0].split(".")[0] in _BLOCKED_MODULES:
            refuse(f"importing {args[0]} is disabled")
        if event == "open":
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS
            )
            if writing and not inside(path):
                refuse(f"writing outside the work directory is disabled ({path!r})")
        elif event in _PATH_EVENTS:
            for path in args[:2] if event in {"os.rename", "os.symlink", "os.link"} else args[:1]:
                if not inside(path):
                    refuse(
                        f"changing files outside the work directory is disabled ({event} {path!r})"
                    )

    return hook


def _show(value: object) -> None:
    if value is not None:
        print(repr(value))


def _compile(tree: ast.Module):  # noqa: ANN202
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        call = ast.Call(
            func=ast.Name(id="__mas_show__", ctx=ast.Load()), args=[last.value], keywords=[]
        )
        tree.body[-1] = ast.copy_location(ast.Expr(call), last)
        ast.fix_missing_locations(tree)
    return compile(tree, CODE_NAME, "exec")


def _print_error(exc: BaseException) -> None:
    te = traceback.TracebackException.from_exception(exc)
    # Show frames from the first line of the model's code onward, without the runner's
    # own frames (the audit hook) or importlib internals: they would only confuse it.
    frames = list(te.stack)
    for i, f in enumerate(frames):
        if f.filename == CODE_NAME:
            frames = frames[i:]
            break
    here = os.path.abspath(__file__)
    frames = [
        f for f in frames if f.filename != here and not f.filename.startswith("<frozen importlib")
    ]
    te.stack = traceback.StackSummary.from_list(frames)
    sys.stderr.write("".join(te.format()))


def _preload(tree: ast.Module) -> None:
    """Import heavy libraries the code uses before the audit hook goes in.

    numpy imports ctypes while it initialises, which the hook refuses. Importing
    it first (only when the code imports it) lets numpy load; the code itself
    still can't import ctypes or open a library with it.
    """
    wanted = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            wanted.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            wanted.add(node.module.split(".")[0])
    for name in sorted(wanted & PRELOAD):
        # A failure here is left for the code's own import statement to report.
        with contextlib.suppress(Exception):
            __import__(name)


def _flush() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except OSError as exc:
            if exc.errno == errno.EFBIG:
                return EXIT_OUTPUT_LIMIT
            raise
    return EXIT_OK


def main() -> int:
    if sys.path and os.path.dirname(os.path.abspath(__file__)) == os.path.abspath(sys.path[0]):
        sys.path.pop(0)
    try:
        workdir, code_file, limits_json = sys.argv[1:4]
        limits = json.loads(limits_json)
        with open(code_file, encoding="utf-8") as f:
            source = f.read()
        os.chdir(workdir)
        _set_limits(limits)
    except Exception as exc:  # a parent bug, not the model's
        sys.stderr.write(f"sandbox setup failed: {type(exc).__name__}: {exc}\n")
        return EXIT_SETUP

    linecache.cache[CODE_NAME] = (len(source), None, source.splitlines(True), CODE_NAME)
    try:
        tree = ast.parse(source, CODE_NAME, "exec")
    except SyntaxError as exc:
        sys.stderr.write("".join(traceback.format_exception_only(type(exc), exc)))
        return EXIT_ERROR
    _preload(tree)
    code = _compile(tree)
    for name in _BLOCKED_MODULES:
        sys.modules.pop(name, None)
    sys.addaudithook(_make_hook(workdir))

    namespace = {"__name__": "__main__", "__builtins__": builtins, "__mas_show__": _show}
    status = EXIT_OK
    try:
        exec(code, namespace)
    except SystemExit as exc:
        # exit() and exit(0) are a normal end; any other exit is reported as an error, so a
        # model's exit(3) can't be mistaken for one of the runner's own status codes.
        if exc.code not in (None, 0):
            status = EXIT_ERROR
            sys.stderr.write(f"SystemExit: {exc.code}\n")
    except MemoryError:
        status = EXIT_MEMORY
        sys.stderr.write("MemoryError: the code ran out of memory\n")
    except SandboxViolation as exc:
        status = EXIT_BLOCKED
        _print_error(exc)
    except OSError as exc:
        if exc.errno == errno.EFBIG:
            status = EXIT_OUTPUT_LIMIT
        else:
            status = EXIT_ERROR
            _print_error(exc)
    except BaseException as exc:  # the model's code failed; show it the traceback
        status = EXIT_ERROR
        _print_error(exc)
    if status == EXIT_ERROR and _refusals:
        # The code failed after a refusal it may have wrapped (urllib turns the refused
        # socket into a URLError); report the refusal as the cause.
        status = EXIT_BLOCKED
    flushed = _flush()
    return flushed or status


if __name__ == "__main__":
    # os._exit skips interpreter teardown, so a failing flush at shutdown can't change
    # the status, and atexit handlers registered by the code don't run.
    code = main()
    os._exit(code)
