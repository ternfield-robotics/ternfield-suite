"""G1, the tool `run_code`: the parent's end of the child interpreter (code_child.py). The process handling, with
the time the child spends computing counted and limited, is the programmer arm's (`controllers/program.py`)."""

import json
import math
import os
import select
import tempfile
import time
from pathlib import Path

import numpy

from ternfield.controllers import program
from ternfield.program_check import FRAME_ATTRIBUTES

CHILD = Path(__file__).with_name("code_child.py")
HELPERS = Path(program.__file__).with_name("program_child.py")
# What the code may import, and the system text lists: the parts of the standard library that only compute, and numpy.
ALLOWED_IMPORTS = (
    "math", "json", "itertools", "functools", "collections", "collections.abc", "dataclasses", "typing", "random",
    "statistics", "numpy", "numpy.linalg", "numpy.random", "numpy.fft",
)  # fmt: skip
# Loaded before the system is closed because the libraries above import them only when first used. The parts of
# numpy are here because numpy itself fetches them on first use: percentile, median, quantile and unique load
# numpy.ma, and failed with ModuleNotFoundError until it was loaded here.
PRELOADED = (
    "warnings", "copy", "enum", "re", "reprlib", "weakref",
    "numpy.ma", "numpy.polynomial", "numpy.strings", "numpy.char", "numpy.rec", "numpy.exceptions", "numpy.dtypes",
)  # fmt: skip
STARTUP_LIMIT_S = 30.0
MEMORY_LIMIT = 1 << 30  # bytes of address space
ENV = {**program.CHILD_ENV, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


class Interpreter(program._Child):
    """One child interpreter, alive for an episode. `remaining` is the computing time the present run has left."""

    def __init__(self, job: dict, cpu_seconds: float):
        self._workdir = tempfile.TemporaryDirectory(prefix="tt3-code-")
        self._stderr = tempfile.TemporaryFile()
        super().__init__(STARTUP_LIMIT_S, self._workdir.name, self._stderr, CHILD, ENV)
        self.send(
            {
                **job,
                "helpers": str(HELPERS),
                "library_paths": [str(Path(numpy.__file__).parents[1])],
                "allowed_imports": list(ALLOWED_IMPORTS),
                "preloaded": list(PRELOADED),
                "forbidden_attributes": list(FRAME_ATTRIBUTES),
                "limits": {**job["limits"], "cpu_seconds": math.ceil(cpu_seconds), "memory_bytes": MEMORY_LIMIT},
            }
        )
        if "ready" not in self.receive():
            self.stop()
            raise RuntimeError(f"the code sandbox did not start: {self.stderr_tail()}")

    def send(self, message: dict, payload: bytes = b"") -> None:
        """Write a message and what follows it. A child that does not read it runs out of its time here, so that
        code which gets past the proxy cannot hold this process up."""
        data = (json.dumps(message) + "\n").encode() + payload
        fd = self.process.stdin.fileno()
        os.set_blocking(fd, False)
        try:
            while data and self.remaining > 0:
                started = time.monotonic()
                _, ready, _ = select.select([], [fd], [], self.remaining)
                self.remaining -= time.monotonic() - started
                if ready:
                    data = data[os.write(fd, data[: select.PIPE_BUF]) :]
        except OSError:
            pass  # the child is gone; the next receive reports how it ended

    def receive_timed(self) -> tuple[float, dict]:
        """The child's next message and the seconds it computed before sending it."""
        before = self.remaining
        message = self.receive()
        return round(before - self.remaining, 3), message

    def receive_bytes(self, count: int) -> bytes | None:
        """`count` raw bytes that follow a message; None if the child does not deliver them."""
        fd = self.process.stdout.fileno()
        while len(self.buffer) < count:
            started = time.monotonic()
            ready, _, _ = select.select([fd], [], [], max(self.remaining, 0.0))
            self.remaining -= time.monotonic() - started
            chunk = os.read(fd, 1 << 20) if ready else b""
            if not chunk:
                return None
            self.buffer += chunk
        data, self.buffer = self.buffer[:count], self.buffer[count:]
        return data

    def stderr_tail(self, length: int = 500) -> str:
        self._stderr.seek(0)
        return self._stderr.read().decode(errors="replace")[-length:]

    def stop(self) -> None:
        self.remaining = 0.0  # no grace: the child never ends by itself
        super().stop()
        self._stderr.close()
        self._workdir.cleanup()
