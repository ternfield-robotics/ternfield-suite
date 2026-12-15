"""fry: the tools are the general interface's, with nothing added (ternfield/general): the robot's calls for the
cameras and the robot, `run_code` and `finish`; a run is offered those of its mode. What the system text says
about the workplace is what its installer knows from data sheets and a tape measure (`layout.WORKPLACE`)."""

from ternfield.general import cameras, code, modes, text

from . import layout as L

CAMERAS = (cameras.NAMES[0], *(camera.name for camera in L.CAMERAS))
TOOL_SPECS = code.specs(CAMERAS)
SYSTEM_TEXT = {
    mode.name: text.system_text(mode, f"{L.BASE_FRAME} {L.WORKPLACE}", L.CAMERAS, CAMERAS) for mode in modes.MODES
}  # by the run's mode


def call_tool(session, name: str, args: dict) -> dict:
    return code.call(session, name, args, CAMERAS)
