"""Run a submitted program: a Python file that defines `run(robot, instruction)`.

The program runs in a child process (see program_child.py) and drives the episode through
the same tool calls as a chat model. This process owns the AgentSession; the child gets
tool results and the instruction, nothing else.
"""

import json
import math
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ternfield.agent import AgentSession
from ternfield.agent_spec import tool_specs
from ternfield.program_check import ALLOWED_IMPORTS, FRAME_ATTRIBUTES, check_program

CHILD = Path(__file__).with_name("program_child.py")
DEFAULT_TIMEOUT = 60.0
MEMORY_LIMIT = 1 << 30  # bytes of address space
STDERR_LENGTH = 2000
PROGRAM_ERROR_LENGTH = 300
MAX_LINE = 1 << 20  # bytes in one message from the child
EXIT_GRACE = 2.0  # seconds a child gets to exit once the episode is over
CHILD_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"}


def load_program(path: str) -> str:
    """The checked source. Any failure here is a configuration error (ValueError)."""
    try:
        source = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from None
    check_program(source, Path(path).name)
    return source


class _Child:
    """The child process and the time the program has left."""

    def __init__(self, timeout: float, workdir: str, stderr_file, script: Path = CHILD, env: dict = CHILD_ENV):
        self.remaining = timeout
        self.buffer = b""
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            cwd=workdir,
            env=env,
            close_fds=True,
            start_new_session=True,
        )

    def send(self, message: dict) -> None:
        try:
            self.process.stdin.write((json.dumps(message) + "\n").encode())
            self.process.stdin.flush()
        except OSError:
            pass  # the child is gone; the next receive reports how it ended

    def receive(self) -> dict:
        """The child's next message. Only the time spent waiting here counts against the program."""
        fd = self.process.stdout.fileno()
        while b"\n" not in self.buffer:
            if len(self.buffer) > MAX_LINE:
                return {"error": "the program sent an oversized message"}
            started = time.monotonic()
            ready, _, _ = select.select([fd], [], [], max(self.remaining, 0.0))
            self.remaining -= time.monotonic() - started
            if not ready:
                return {"error": "timed out"}
            chunk = os.read(fd, 65536)
            if not chunk:
                return {"error": self._exit_description()}
            self.buffer += chunk
        line, _, self.buffer = self.buffer.partition(b"\n")
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):  # deep nesting is one more malformed message
            message = None
        return message if isinstance(message, dict) else {"error": "the program process sent a malformed message"}

    def _exit_description(self) -> str:
        try:
            code = self.process.wait(EXIT_GRACE)
        except subprocess.TimeoutExpired:
            return "the program process closed its output"
        if code < 0:
            name = signal.Signals(-code).name
            hint = " (CPU time limit)" if name in ("SIGXCPU", "SIGKILL") else ""
            return f"the program process was killed by {name}{hint}"
        return f"the program process exited with code {code}"

    def stop(self) -> None:
        """Let a child that is finishing exit; kill it, and anything it started, otherwise."""
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(min(EXIT_GRACE, max(self.remaining, 0.0)))
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()
        self.process.stdout.close()


def _job(source: str, session: AgentSession, timeout: float) -> dict:
    specs = tool_specs(session.task)
    return {
        "source": source,
        "instruction": session.scene.instruction,
        "tools": [{"name": spec["name"], "parameters": list(spec["parameters"]["properties"])} for spec in specs],
        "allowed_imports": list(ALLOWED_IMPORTS),
        "forbidden_attributes": list(FRAME_ATTRIBUTES),
        # A busy program meets the wall-clock limit first; the CPU limit stops what outlives this process.
        "limits": {"cpu_seconds": math.ceil(timeout) + 1, "memory_bytes": MEMORY_LIMIT},
    }


def run_program(
    session: AgentSession, source: str, timeout: float = DEFAULT_TIMEOUT, stderr_length: int | None = STDERR_LENGTH
) -> tuple[str | None, str]:
    """Drive the episode with the program until the episode is over or the program stops.

    The wall time the program takes between getting a result and making its next call is
    charged with `session.think`, like the latency of a chat model; starting the child and
    loading the program are not charged.

    Returns the program's error, if it stopped an episode that was still running by raising,
    crashing or running out of time, and the end of what it wrote to standard error (all of it with
    `stderr_length` None).
    """
    error = None
    with tempfile.TemporaryDirectory(prefix="tt1-program-") as workdir, tempfile.TemporaryFile() as stderr_file:
        child = _Child(timeout, workdir, stderr_file)
        try:
            child.send(_job(source, session, timeout))
            waiting_since = None  # when the program got what it is now computing on; None until run() starts
            while not session.done:
                message = child.receive()
                if "started" in message:
                    waiting_since = time.perf_counter()
                    continue
                if waiting_since is not None and "error" not in message:
                    session.think(round(time.perf_counter() - waiting_since, 3))
                if "call" in message:
                    child.send(session.call(str(message["call"]), message.get("args")))
                    waiting_since = time.perf_counter()
                elif "error" in message:
                    error = str(message["error"])
                    if error == "timed out":
                        error = f"timed out: the program used more than {timeout:g} s of its own time"
                    break
                else:
                    session.call("finish", {})
        finally:
            child.stop()
        stderr_file.seek(0)
        stderr = stderr_file.read().decode(errors="replace")
    return error, stderr if stderr_length is None else stderr[-stderr_length:]


def program_result(session: AgentSession, program_error: str | None) -> dict:
    """The episode result. A program that stopped a running episode ends it as a `program_error` failure."""
    if program_error is None:
        return {**session.result(), "program_error": None}
    session.end_reason = "program_error"
    message = program_error[:PROGRAM_ERROR_LENGTH]
    return {**session.result(), "failure_category": "program_error", "program_error": message}
