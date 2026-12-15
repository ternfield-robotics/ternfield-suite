"""The static check of submitted source: allowed imports, forbidden names and attributes."""

import pytest

from ternfield.program_check import ProgramRefused, check_program


@pytest.mark.parametrize(
    "line",
    [
        "import os",
        "from subprocess import run as start",
        "import time",
        "import numpy",
        "from . import sibling",
        "data = open('/etc/passwd').read()",
        "load = __import__",
        "eval('1')",
        "exec('x = 1')",
        "compile('1', 'f', 'eval')",
        "names = globals()",
        "cls = (1).__class__",
        "cls = getattr(1, '__class__')",
        "frame = (i for i in ()).gi_frame",
        "import random\nenv = random._os.environ if 0 else __builtins__",
        "import random\nenv = random._os.environ",
        "import dataclasses\nmods = dataclasses.sys.modules",
        "from dataclasses import sys",
        "from typing import get_type_hints",
        "import typing\nhints = typing.get_type_hints(run)",
        "from math import *",
    ],
)
def test_static_check_refuses(line):
    source = f"def run(robot, instruction):\n    pass\n\n{line}\n"
    with pytest.raises(ProgramRefused, match=r"line [45]: "):
        check_program(source, "p.py")


def test_static_check_needs_run_and_source_that_parses():
    with pytest.raises(ProgramRefused, match="does not define run"):
        check_program("import math\n", "p.py")
    with pytest.raises(ProgramRefused, match="line 1: does not parse"):
        check_program("def run(:\n", "p.py")
