"""fridge: the tools are the two-arm robot's general interface with nothing added (ternfield/general):
the robot's calls for the four cameras and the robot, `run_code` and `finish`; a run is offered those of its mode."""

from ternfield.general import code, dual_text, dual_tools, modes

from . import views

CAMERAS = views.CAMERAS
TOOL_SPECS = code.specs(CAMERAS, dual_tools)
SYSTEM_TEXT = {  # by the run's mode
    mode.name: dual_text.system_text(mode, views.ROBOT_FRAME, views.FIXED, CAMERAS) for mode in modes.MODES
}


def call_tool(session, name: str, args: dict) -> dict:
    return code.call(session, name, args, CAMERAS, dual_tools)
