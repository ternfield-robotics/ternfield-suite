"""pick: the tools are the general interface's, with nothing added (ternfield/general): the robot's calls for the
three cameras and the robot, `run_code` and `finish`; a run is offered those of its mode."""

from ternfield.general import cameras, code, modes, text

from . import layout as L

CAMERAS = cameras.NAMES
TOOL_SPECS = code.specs(CAMERAS)
SYSTEM_TEXT = {mode.name: text.system_text(mode, L.BASE_FRAME, L.CAMERAS, CAMERAS) for mode in modes.MODES}  # by the run's mode


def call_tool(session, name: str, args: dict) -> dict:
    return code.call(session, name, args, CAMERAS)
