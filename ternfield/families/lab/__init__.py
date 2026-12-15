"""lab: jobs at a clinic's specimen-processing bench given in plain words to a robot that has only the general
interface (ternfield/general): load a six-place bench centrifuge so that it is balanced, shut the lid, press
START. Described in docs/families/lab.md."""

from ternfield.families import OBSERVATION_MODES, CellProfile, Family
from ternfield.general import modes
from ternfield.general.env import DRIVE_SPEED
from ternfield.general.tools import ACTUATION_TOOLS

from . import cell, controllers, human_time, judge, scene, tasks, tools, video
from . import layout as L

CELL = CellProfile(
    build_model=scene.build_model,
    tcp_site="tcp",
    home_arm=L.START_ARM,
    max_joint_speed=DRIVE_SPEED,
    system_prompt=dict.fromkeys(
        OBSERVATION_MODES, tools.SYSTEM_TEXT[modes.MANUAL.name]
    ),  # sent by no run: see policy_prompt
    policy_prompt=tools.SYSTEM_TEXT,
    task_prompt={tasks.SPIN_BATCH_PLAIN: tools.SYSTEM_TEXT_PLAIN},
    cameras=tools.CAMERAS,
    image_size=(640, 480),
    video=video.Film,
)

FAMILY = Family(
    name=tasks.FAMILY,
    tasks=tasks.TASKS,
    sample=tasks.sample,
    build=None,  # the cell profile builds the whole model
    start=cell.start,
    on_step=cell.on_step,
    make_judge=lambda scene, sim: judge.LabJudge(scene, sim),
    base_tools=(),
    tool_specs=tools.TOOL_SPECS,
    call_tool=tools.call_tool,
    actuation_tools=ACTUATION_TOOLS,
    prompt={"state": "", "vision": ""},
    controllers=controllers.CONTROLLERS,
    human_time=human_time.HUMAN_TIME,
    cell=CELL,
    general=True,
)
