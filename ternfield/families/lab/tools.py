"""lab: the tools are the general interface's, with nothing added (ternfield/general): the robot's calls for the
three cameras and the robot, `run_code` and `finish`; a run is offered those of its mode. What the system text says
about the workplace is what its installer knows from data sheets and a tape measure (`layout.WORKPLACE`)."""

from ternfield.general import cameras, code, modes, text

from . import layout as L

CAMERAS = cameras.NAMES
TOOL_SPECS = code.specs(CAMERAS)
# By the run's mode: the text of the family's jobs, and that of the job whose text does not name the tubes' content.
SYSTEM_TEXT, SYSTEM_TEXT_PLAIN = (
    {mode.name: text.system_text(mode, f"{L.BASE_FRAME} {workplace}", L.CAMERAS, CAMERAS) for mode in modes.MODES}
    for workplace in (L.WORKPLACE, L.WORKPLACE_PLAIN)
)


def call_tool(session, name: str, args: dict) -> dict:
    return code.call(session, name, args, CAMERAS)
