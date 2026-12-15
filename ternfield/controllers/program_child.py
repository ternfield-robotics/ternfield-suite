"""Child process that runs a submitted program. Started as `python -I -S program_child.py`.

It never imports ternfield and is told neither the seed nor the scene. Standard input and
output carry one JSON line per message: first the job from the parent (program source,
instruction, tools, limits), then a tool call from here and its result back, as often as
the program calls a tool, and last `{"done": true}` or `{"error": "..."}` from here.
`{"started": true}` goes out just before `run()` is called, so that the parent can time the program.
Whatever the program prints goes to standard error.
"""

import builtins
import importlib
import json
import linecache
import os
import resource
import sys
import traceback
import types

REMOVED_BUILTINS = (
    "open",
    "eval",
    "exec",
    "compile",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "help",
)
PROGRAM_NAME = "program.py"
FILE_SIZE_LIMIT = 1 << 20  # bytes the program may write to standard error


class EpisodeOver(Exception):
    """Raised by every robot call made after the episode has ended."""


def _public_view(module: types.ModuleType) -> types.SimpleNamespace:
    """The module's public names without the modules it imported itself (os, sys and the like)."""
    public = {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    }
    return types.SimpleNamespace(**public)


def _limited_import(allowed: list[str]):
    def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in allowed:
            raise ImportError(f"import of {name!r} is not allowed")
        return _public_view(importlib.import_module(name))

    return limited_import


def _guarded(function, forbidden: list[str]):
    def guarded(obj, name, *rest):
        if isinstance(name, str) and (name.startswith("__") or name in forbidden):
            raise AttributeError(f"{function.__name__} on {name!r} is not allowed")
        return function(obj, name, *rest)

    return guarded


def _program_builtins(allowed_imports: list[str], forbidden_attributes: list[str]) -> dict:
    names = {name: value for name, value in vars(builtins).items() if name not in REMOVED_BUILTINS}
    names["__import__"] = _limited_import(allowed_imports)
    for function in (getattr, setattr, delattr, hasattr):
        names[function.__name__] = _guarded(function, forbidden_attributes)
    return names


def _make_robot(tools: list[dict], channel_in, channel_out):
    """An object with one method per tool; each sends the call to the parent and returns its result."""
    state = {"over": False}

    def call(self, name, /, **arguments):
        if state["over"]:
            raise EpisodeOver("the episode is over")
        sent = {key: value for key, value in arguments.items() if value is not None}
        channel_out.write(json.dumps({"call": name, "args": sent}) + "\n")
        channel_out.flush()
        line = channel_in.readline()
        if not line:
            raise SystemExit(1)
        result = json.loads(line)
        state["over"] = bool(result.get("episode_over")) or result.get("status") == "episode_over"
        return result

    def method(tool: dict):
        def tool_method(self, *args, **kwargs):
            if len(args) > len(tool["parameters"]):
                raise TypeError(f"{tool['name']}() takes at most {len(tool['parameters'])} positional arguments")
            return call(self, tool["name"], **dict(zip(tool["parameters"], args)), **kwargs)

        tool_method.__name__ = tool["name"]
        return tool_method

    members = {tool["name"]: method(tool) for tool in tools}
    members.update(call=call, EpisodeOver=EpisodeOver, __slots__=())
    return type("Robot", (), members)()


def _apply_limits(limits: dict) -> None:
    cpu = limits["cpu_seconds"]
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_AS, (limits["memory_bytes"], limits["memory_bytes"]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE_LIMIT, FILE_SIZE_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _print_program_traceback(error: BaseException) -> None:
    """The traceback with the program's own frames only; this runner's frames and path stay out of it."""
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == PROGRAM_NAME]
    lines = traceback.format_list(frames) + traceback.format_exception_only(error)
    sys.stderr.write("Traceback (most recent call last):\n" + "".join(lines))


def main() -> None:
    # The protocol keeps its own handles; the program's print() must not end up in it.
    channel_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
    channel_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    job = json.loads(channel_in.readline())
    for name in job["allowed_imports"]:
        importlib.import_module(name)
    _apply_limits(job["limits"])
    robot = _make_robot(job["tools"], channel_in, channel_out)
    program_builtins = _program_builtins(job["allowed_imports"], job["forbidden_attributes"])
    namespace = {"__name__": "program", "__builtins__": program_builtins}
    source = job["source"]
    linecache.cache[PROGRAM_NAME] = (len(source), None, source.splitlines(True), PROGRAM_NAME)
    try:
        exec(compile(source, PROGRAM_NAME, "exec"), namespace)
        channel_out.write(json.dumps({"started": True}) + "\n")
        channel_out.flush()
        namespace["run"](robot, job["instruction"])
    except EpisodeOver:
        message = {"done": True}
    except BaseException as error:
        _print_program_traceback(error)
        message = {"error": f"{type(error).__name__}: {error}"}
    else:
        message = {"done": True}
    sys.stderr.flush()
    channel_out.write(json.dumps(message) + "\n")
    channel_out.flush()


if __name__ == "__main__":
    main()
