"""The workbench of a program-writing session: the program file, its versions and the tools that write, edit and read
it. `ternfield.develop_general` builds its session on this."""

import hashlib
import json
from pathlib import Path

from ternfield.families import ToolError

REPORT_NAME = "develop.json"
TRANSCRIPT_NAME = "transcript.jsonl"
TRIALS_NAME = "trials.jsonl"
PROGRAMS_DIR = "programs"
FINAL_NAME = "final_program.py"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _append(path: Path, entry: dict) -> None:
    with open(path, "a") as file:
        file.write(json.dumps(entry) + "\n")


def _error(text: str) -> dict:
    return {"status": "error", "error": text}


class Workbench:
    """The program file and the trials of one session, and the tools on the file. Every program version is written
    to the session's directory as it happens. `ternfield.develop_general.Bench` adds the trials."""

    tool_names: tuple[str, ...] = ()  # set by the session that uses the workbench
    refusal = staticmethod(lambda source: None)  # the static check's message for a program text, None for one that may run

    def __init__(self, task: str, seeds: list[int], max_trials: int, timeout: float, out: Path):
        self.task, self.seeds, self.max_trials, self.timeout, self.out = task, seeds, max_trials, timeout, out
        self.source = ""
        self.versions: list[str] = []  # SHA-256 of every distinct program text, in order
        self.trials: list[dict] = []
        self.submitted = False
        (out / PROGRAMS_DIR).mkdir(parents=True)
        (out / FINAL_NAME).write_text("")

    @property
    def trials_left(self) -> int:
        return self.max_trials - len(self.trials)

    def call(self, name: str, arguments) -> dict:
        if name not in self.tool_names:
            return _error(f"unknown tool {name!r}; the tools are {', '.join(self.tool_names)}")
        if not isinstance(arguments, dict):
            return _error("the arguments must be a JSON object")
        try:
            return getattr(self, f"_{name}")(arguments)
        except ToolError as error:
            return _error(str(error))

    def _set_program(self, source: str) -> dict:
        self.source = source
        digest = _sha256(source)
        if digest not in self.versions:
            self.versions.append(digest)
            (self.out / PROGRAMS_DIR / f"{len(self.versions):03d}.py").write_text(source)
        (self.out / FINAL_NAME).write_text(source)
        return {"status": "ok", "lines": len(source.splitlines()), "check": self.refusal(source) or "ok"}

    def _write_program(self, args: dict) -> dict:
        if set(args) != {"source"} or not isinstance(args["source"], str):
            raise ToolError("write_program takes one argument, source, a string")
        return self._set_program(args["source"])

    def _edit_program(self, args: dict) -> dict:
        if set(args) != {"old", "new"} or not all(isinstance(value, str) for value in args.values()):
            raise ToolError("edit_program takes two arguments, old and new, both strings")
        found = self.source.count(args["old"]) if args["old"] else 0
        if found != 1:
            where = "is not in the program" if found == 0 else f"is in the program {found} times"
            raise ToolError(f"`old` {where}; nothing was changed")
        return self._set_program(self.source.replace(args["old"], args["new"]))

    def _read_program(self, args: dict) -> dict:
        lines = self.source.splitlines()
        first, last = args.get("first_line", 1), args.get("last_line", len(lines))
        if set(args) - {"first_line", "last_line"} or type(first) is not int or type(last) is not int or first < 1:
            raise ToolError("read_program takes first_line and last_line, whole numbers from 1, both optional")
        numbered = [f"{number:>4}  {line}" for number, line in enumerate(lines, start=1)][first - 1 : last]
        return {"status": "ok", "lines": len(lines), "program": "\n".join(numbered)}

    def _submit(self, args: dict) -> dict:
        self.submitted = True
        return {"status": "ok"}


def _arguments(raw):
    try:
        return json.loads(raw or "{}")
    except (TypeError, ValueError):
        return None
