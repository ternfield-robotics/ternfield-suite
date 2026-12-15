"""Static check of a submitted program before it is run: allowed imports and no escape hatches.

This keeps honest programs honest and catches accidents. It is not a security boundary.
"""

import ast

ALLOWED_IMPORTS = ("math", "random", "itertools", "functools", "collections", "dataclasses", "typing", "json")
FORBIDDEN_NAMES = (
    "__import__",
    "eval",
    "exec",
    "open",
    "compile",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "help",
    "exit",
    "quit",
    "__builtins__",
)
ATTRIBUTE_FUNCTIONS = ("getattr", "setattr", "delattr", "hasattr")
# Attributes that lead from a generator, coroutine or traceback to the frames of the runner.
FRAME_ATTRIBUTES = ("gi_frame", "cr_frame", "ag_frame", "tb_frame", "f_back", "f_globals", "f_builtins", "f_locals")
# Members of allowed modules that evaluate strings as code.
EVALUATING_MEMBERS = ("get_type_hints", "ForwardRef", "evaluate_forward_ref", "_eval_type")
# Modules that the allowed modules happen to carry as attributes (random._os, dataclasses.sys and the like).
CARRIED_MODULES = ("os", "_os", "sys", "_sys", "builtins", "inspect", "importlib", "codecs", "types", "modules")


class ProgramRefused(ValueError):
    """The program may not be run; the message names the line."""


def _problem(node: ast.AST) -> str | None:
    if isinstance(node, ast.Import):
        modules = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        modules = ["." * node.level + (node.module or "")]
    else:
        modules = []
    for module in modules:
        if module.split(".")[0] not in ALLOWED_IMPORTS:
            return f"import of {module!r} is not allowed (allowed: {', '.join(ALLOWED_IMPORTS)})"
    if isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name in EVALUATING_MEMBERS + CARRIED_MODULES or alias.name == "*":
                return f"import of {alias.name!r} from {node.module!r} is not allowed"
    if isinstance(node, ast.Attribute) and node.attr in EVALUATING_MEMBERS + CARRIED_MODULES:
        return f"attribute {node.attr!r} is not allowed"
    if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
        return f"use of {node.id!r} is not allowed"
    if isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
        return f"name {node.id!r} starts with a double underscore"
    if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
        return f"attribute {node.attr!r} starts with a double underscore"
    if isinstance(node, ast.Attribute) and node.attr in FRAME_ATTRIBUTES:
        return f"attribute {node.attr!r} is not allowed"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ATTRIBUTE_FUNCTIONS:
        # Names computed at run time are checked by the child's own getattr and friends.
        name = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
        if isinstance(name, str) and (name.startswith("__") or name in FRAME_ATTRIBUTES):
            return f"{node.func.id} on {name!r} is not allowed"
    return None


def check_program(source: str, filename: str = "program") -> None:
    """Raise ProgramRefused unless the source parses, passes the rules above and defines `run`."""
    try:
        tree = ast.parse(source, filename)
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "lineno", None)
        raise ProgramRefused(f"{filename}, line {line}: does not parse: {getattr(error, 'msg', error)}") from None
    problems = [(node.lineno, problem) for node in ast.walk(tree) if (problem := _problem(node))]
    if problems:
        line, problem = min(problems)
        raise ProgramRefused(f"{filename}, line {line}: {problem}")
    if not any(isinstance(node, ast.FunctionDef) and node.name == "run" for node in tree.body):
        raise ProgramRefused(f"{filename}: does not define run(robot, instruction)")
