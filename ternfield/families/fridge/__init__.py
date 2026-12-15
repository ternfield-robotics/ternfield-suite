"""fridge: restocking a display cooler whose glass door closes by itself, given in plain words to a two-arm robot
on a lift that has only the general interface (ternfield/general): its own state, four cameras, pose and joint
moves for each arm, the two grippers and the lift. Lanes are named by their shelf labels. Described in
docs/families/fridge.md."""

from ternfield.families import OBSERVATION_MODES, CellProfile, Family
from ternfield.general import dual_env, dual_model, dual_tools, modes

from . import cell, controllers, human_time, judge, scene, tasks, tools, video

CELL = CellProfile(
    build_model=scene.build_model,
    tcp_site="left_tcp",
    home_arm=dual_env.HOME,
    max_joint_speed=dual_env.DRIVE_SPEED,
    system_prompt=dict.fromkeys(OBSERVATION_MODES, tools.SYSTEM_TEXT[modes.MANUAL.name]),  # sent by no run: see policy_prompt
    policy_prompt=tools.SYSTEM_TEXT,
    cameras=tools.CAMERAS,
    image_size=(640, 480),
    video=video.Film,
    drives=dual_model.DRIVES,
)

FAMILY = Family(
    name=tasks.FAMILY,
    tasks=tasks.TASKS,
    sample=tasks.sample,
    build=None,  # the cell profile builds the whole model
    start=cell.start,
    on_step=cell.on_step,
    make_judge=judge.FridgeJudge,
    base_tools=(),
    tool_specs=tools.TOOL_SPECS,
    call_tool=tools.call_tool,
    actuation_tools=dual_tools.ACTUATION_TOOLS,
    prompt={"state": "", "vision": ""},
    controllers=controllers.CONTROLLERS,
    human_time=human_time.HUMAN_TIME,
    cell=CELL,
    general=True,
)
