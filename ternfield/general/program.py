"""G1, a program written beforehand: one Python file that defines `run(robot, instruction)` runs alone on a job,
with nobody there (`--mode program`). It is the mode `code` without the model: the file runs once, as one run_code
call in the same sandbox with the same `robot`, `print` and `show`, on the same clock, and when `run` returns,
raises or is stopped the job is ended with finish and judged as it stands. Because the run is recorded as a
run_code call, a replay and its film need nothing of their own."""

import ast
import hashlib
from pathlib import Path

from . import code
from .interpreter import ALLOWED_IMPORTS

SHOW_LIMIT = code.PROGRAM_TERMS.shown
REPORT_LIMIT = 2000
REPORT_NAME = "report_of_run_"  # the module-level name that holds what `run` returned
# What follows the file in the one run_code call, and the call that reads the report from the interpreter afterwards.
CALL = "\n\ninstruction_of_job_ = {instruction!r}\n{name} = run(robot, instruction_of_job_)\n"
READ_REPORT = f"print({REPORT_NAME}[:{REPORT_LIMIT}] if type({REPORT_NAME}) is str else '', end='')"
READ_REPORT_S = 5.0
STOPPED_COMPUTING = (
    f"the program computed for more than {code.COMPUTE_LIMIT_S:g} s between two robot calls; it was stopped"
)


class ProgramRefused(ValueError):
    """The file cannot be run as a program; the message says why."""


def check(source: str, filename: str = "program.py") -> None:
    """Raise ProgramRefused unless the source parses, defines `run(robot, instruction)` at module level and
    imports only what the sandbox lets it import. Everything else is left to the sandbox, as in the mode `code`."""
    try:
        tree = ast.parse(source, filename)
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "lineno", None)
        raise ProgramRefused(f"{filename}, line {line}: does not parse: {getattr(error, 'msg', error)}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = ["." * node.level + (node.module or "")]
        else:
            continue
        for module in modules:
            if module not in ALLOWED_IMPORTS:
                allowed = ", ".join(ALLOWED_IMPORTS)
                raise ProgramRefused(
                    f"{filename}, line {node.lineno}: import of {module!r} is not allowed (allowed: {allowed})"
                )
    runs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
    if not runs or len(runs[-1].args.posonlyargs + runs[-1].args.args) != 2:
        raise ProgramRefused(f"{filename}: does not define run(robot, instruction)")


def refusal(source: str) -> str | None:
    """The check's message for a file that may not be run; None for one that may."""
    try:
        check(source)
    except ProgramRefused as error:
        return str(error)
    return None


def load(path: str) -> str:
    """The checked source of a program file. Any failure here is a configuration error (ValueError)."""
    try:
        source = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from None
    check(source, Path(path).name)
    return source


def sha256(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def _report(interpreter) -> str:
    """What `run` returned, if it is a text: read from the interpreter, which is still there after a run that ended
    by itself. Not a run_code call of the job: the clock stands and nothing is recorded but the text."""
    interpreter.remaining = READ_REPORT_S
    interpreter.send({"code": READ_REPORT})
    message = interpreter.receive()
    return str(message.get("stdout", ""))[:REPORT_LIMIT] if message.get("done") is True else ""


def _error(result: dict) -> str | None:
    if result["status"] == "ok":
        return None
    return STOPPED_COMPUTING if result["status"] == "timeout" else result.get("error", result["status"])


def run(session, source: str) -> dict:
    """Run the checked program on the session's job to its end; the session is left for the caller to read and to
    close. Returns what the run's record
    adds to the session's result: `program_error` (None when `run` returned), `program_stdout`, `program_report`,
    and under `images` what the program passed to `show`, as PNG by name, with `shown` (name and caption of each)
    and `not_shown` (how many more it passed)."""
    call = CALL.format(name=REPORT_NAME, instruction=session.scene.instruction)
    result = session.call(code.TOOL, {"code": source + call})
    report = _report(session.code.interpreter) if result["status"] == "ok" else ""
    if not session.done:
        session.call("finish", {"message": report})
    return {
        "program_error": _error(result),
        "program_stdout": result.get("stdout", ""),
        "program_report": report,
        "images": result.get("images", {}),
        "shown": result.get("shown", []),
        "not_shown": int(result["not_shown"].split()[0]) if "not_shown" in result else 0,  # "N more: ..."
    }
