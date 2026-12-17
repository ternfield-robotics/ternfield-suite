"""Write one job of the general robot interface on one seed slot as a task directory in the Harbor format.

python make_task.py shop_press_start 0 out/shop_press_start-0

The task's container holds the suite and starts the MCP server of `adapters/mcp` over stdio for the agent."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from ternfield_mcp.attempt import Attempt
from ternfield_mcp.instruction import instruction

from ternfield import VERSION
from ternfield.tasks import TASKS

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).with_name("templates")
SUITE_FILES = ("ternfield", "adapters/mcp", "pyproject.toml", "README.md", "LICENSE")  # what the image installs
SERVER_NAME = "ternfield"
RECORDS_DIR = "/logs/ternfield"  # where the server writes in the container; tests/test.sh reads it
# The agent's wall-clock limit. The cell's clock stops an attempt at the job's time limit, and think time is
# charged at scale 1, so thinking and moving together last at most that long; the simulator's own computing is
# not charged and comes on top (it ran about ten times faster than the cell's clock where this was written).
TIMEOUT_FACTOR, TIMEOUT_EXTRA_S = 2.0, 300.0
PREFACE = (
    f"The robot calls named below, and `finish`, are the tools of the MCP server `{SERVER_NAME}`. "
    "The text below is the job as the Ternfield suite gives it."
)


def agent_timeout_s(task: str) -> float:
    return TIMEOUT_FACTOR * TASKS[task].time_limit_s + TIMEOUT_EXTRA_S


def job_text(task: str, slot: int) -> str:
    """What `python -m ternfield_mcp --print-instruction` prints for the job."""
    with tempfile.TemporaryDirectory() as unused:
        attempt = Attempt(task, slot, "public", None, Path(unused))
        text = instruction(attempt.session)
        attempt.close()
    return text


def copy_suite(target: Path) -> None:
    """The files of the suite that git tracks and the image needs, as the working tree has them."""
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--", *SUITE_FILES], capture_output=True, text=True, check=True
    )
    for name in listed.stdout.splitlines():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target / name)


def fill(template: str, values: dict) -> str:
    text = (TEMPLATES / template).read_text()
    for key, value in values.items():
        text = text.replace(f"@{key}@", str(value))
    return text


def make_task(task: str, slot: int, out_dir: Path, with_suite: bool = True) -> None:
    spec = TASKS[task]
    values = {
        "TASK": task,
        "SLOT": slot,
        "NAME": f"{task.replace('_', '-')}-slot-{slot}",
        "TASK_VERSION": spec.version,
        "SUITE_VERSION": VERSION,
        "TOOL_BUDGET": spec.tool_budget,
        "TIME_LIMIT_S": f"{spec.time_limit_s:g}",
        "AGENT_TIMEOUT_S": f"{agent_timeout_s(task):.1f}",
        "SERVER_NAME": SERVER_NAME,
        "RECORDS_DIR": RECORDS_DIR,
    }
    for folder in ("environment", "tests"):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
    (out_dir / "instruction.md").write_text(f"{PREFACE}\n\n{job_text(task, slot)}\n")
    (out_dir / "task.toml").write_text(fill("task.toml", values))
    (out_dir / "environment" / "Dockerfile").write_text(fill("Dockerfile", values))
    test = out_dir / "tests" / "test.sh"
    test.write_text(fill("test.sh", values))
    test.chmod(0o755)
    if with_suite:
        copy_suite(out_dir / "environment" / "suite")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=sorted(TASKS))
    p.add_argument("slot", type=int, help="the public seed slot")
    p.add_argument("out_dir", type=Path)
    p.add_argument(
        "--no-suite", action="store_true", help="leave environment/suite out: the image cannot be built then"
    )
    args = p.parse_args()
    make_task(args.task, args.slot, args.out_dir, with_suite=not args.no_suite)


if __name__ == "__main__":
    main()
