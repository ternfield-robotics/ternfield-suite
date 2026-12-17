"""Helpers shared by the adapter tests: the server as a process of its own, and what the suite says for the job."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

TASK, SLOT = "shop_press_start", 0
SUITE_SIDE = Path(__file__).with_name("suite_side.py")
PASSED_ON = ("MUJOCO_GL", "LD_LIBRARY_PATH", "TERNFIELD_ASSETS")  # what a server process needs of the environment


@pytest.fixture
def anyio_backend():
    return "asyncio"


def server_arguments(out_dir: Path, *more: str) -> list[str]:
    return ["-m", "ternfield_mcp", "--task", TASK, "--slot", str(SLOT), "--out", str(out_dir), *more]


def server_environment() -> dict:
    return {name: os.environ[name] for name in PASSED_ON if name in os.environ}


def connect(out_dir: Path) -> Client:
    """A client of a fresh server for the job, started over stdio; enter it with `async with`."""
    return Client(
        StdioServerParameters(command=sys.executable, args=server_arguments(out_dir), env=server_environment())
    )


def suite_side(what: str) -> dict:
    """What `suite_side.py` prints for the job; the process has ended before a server is started."""
    done = subprocess.run(
        [sys.executable, str(SUITE_SIDE), what, TASK, str(SLOT)], capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


@pytest.fixture(scope="session")
def manual_mode() -> dict:
    """The suite's own manual mode for the job: its tools, its texts, the keys of a get_state result."""
    return suite_side("expected")


def result_json(result) -> dict:
    """The suite's result in a tool result: its first block."""
    return json.loads(result.content[0].text)
