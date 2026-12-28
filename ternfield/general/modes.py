"""G1: the three modes of a run. A mode says how the model drives the robot: from Python it writes (`run_code`),
by calling each of the robot's calls as a tool of its own, or both. It knows nothing of a robot or a job: the
robot's calls are those of `tools` or `dual_tools`, and what the system text says for a mode is in `mode_text`."""

from dataclasses import dataclass

RUN_CODE = "run_code"
FINISH = "finish"


@dataclass(frozen=True)
class Mode:
    name: str  # what --mode takes and what a run records as its `policy_type`
    code: bool  # run_code is offered: the model's Python makes the robot's calls
    direct: bool  # every robot call is offered as a tool of its name

    def offers(self, tool: str) -> bool:
        """Whether a run in this mode is offered the tool `tool` of a robot on the general interface."""
        if tool == FINISH:
            return True
        return self.code if tool == RUN_CODE else self.direct


CODE = Mode("code", code=True, direct=False)
MANUAL = Mode("manual", code=False, direct=True)
FULL = Mode("full", code=True, direct=True)
MODES = (CODE, MANUAL, FULL)
NAMES = tuple(mode.name for mode in MODES)
# Not a mode a model works in: a program written beforehand runs alone (`program.py`). Its one run is recorded and
# replayed as a run_code call, so it is offered what the mode `code` is offered.
PROGRAM = Mode("program", code=True, direct=False)
RUN_NAMES = (*NAMES, PROGRAM.name)  # what a run may record as its `policy_type`


def named(name: str) -> Mode:
    for mode in (*MODES, PROGRAM):
        if mode.name == name:
            return mode
    raise ValueError(f"mode must be one of {', '.join(RUN_NAMES)}, not {name!r}")
