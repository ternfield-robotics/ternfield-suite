"""Model-agnostic tool descriptions and system prompts for the agent interface."""

from ternfield import families
from ternfield.agent import IMAGE_SIZE, MAX_TRAVEL, MAX_WAIT_S, WORKSPACE_HIGH, WORKSPACE_LOW
from ternfield.sim import MAX_OPENING

_BOX = ", ".join(
    f"{axis} from {low:.3f} to {high:.3f}" for axis, low, high in zip("xyz", WORKSPACE_LOW, WORKSPACE_HIGH)
)

TOOL_SPECS = [
    {
        "name": "observe",
        "description": (
            "Return the current observation of the robot and the scene, stamped with the simulated time `time_s`. "
            "The call itself takes no simulated time."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "move_tcp",
        "description": (
            "Move the gripper's tool centre point (TCP, the pinch point between the fingertips) in a straight line "
            "to an absolute position in the table frame, gripper pointing straight down. Goals outside the workspace "
            f"box are clamped to it and one call travels at most {MAX_TRAVEL:.2f} m. Returns the achieved TCP pose and "
            "a status: 'ok', 'clamped' (the goal was changed to respect a limit and then reached), 'blocked' (the arm "
            "stopped short of the goal), 'timeout' (still moving when the call ran out of time) or 'unreachable' "
            "(the arm cannot take that pose; nothing moved)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "Goal x in metres."},
                "y": {"type": "number", "description": "Goal y in metres."},
                "z": {"type": "number", "description": "Goal z in metres (height above the table surface)."},
                "yaw": {
                    "type": "number",
                    "description": (
                        "Gripper rotation about the vertical axis in radians, from -pi/2 to pi/2. At 0 the fingers "
                        "open and close along the y axis; positive yaw turns the gripper counter-clockwise seen "
                        "from above. Omit to keep the last commanded yaw."
                    ),
                },
            },
            "required": ["x", "y", "z"],
        },
    },
    {
        "name": "set_gripper",
        "description": (
            "Set the distance between the two finger pads and wait for the fingers to stop. Returns the achieved "
            "opening and the name of the block held between the fingers, if any."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "opening_m": {"type": "number", "description": f"Pad separation in metres, 0 to {MAX_OPENING}."},
            },
            "required": ["opening_m"],
        },
    },
    {
        "name": "wait",
        "description": (
            "Hold the arm and the gripper where they are and let simulated time pass, for example until a moving "
            "object arrives. Returns the simulated time afterwards."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {"type": "number", "description": f"Seconds to wait, above 0 and at most {MAX_WAIT_S:g}."},
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "finish",
        "description": "Declare the task done. Ends the episode; the result is judged on the final state.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]

_COMMON = f"""You control a 6-axis robot arm with a two-finger parallel gripper, mounted on a table, through tool \
calls. Each episode gives you one instruction to carry out.

Frame and units: all positions are in metres in the table frame. Its origin is on the table surface directly under \
the arm base; +x points away from the base across the table, +y to the arm's left, +z up. Angles are in radians. \
The TCP is the pinch point between the fingertips; the fingertips reach about 0.015 m below it.

Limits: move_tcp accepts goals inside the workspace box ({_BOX}) and clamps anything outside. One move_tcp call \
travels at most {MAX_TRAVEL:.2f} m. The gripper opens to at most {MAX_OPENING} m. The arm cannot reach every pose \
in the box: far from the base combined with high z is out of reach, and the wrist can only turn the gripper \
about 2 rad either way from the direction pointing from the base to the TCP.

Budget: every tool call counts, including observe, wait and invalid calls. The budget and, for a task with moving \
objects, the time limit are given in the first message; every observation repeats them. \
The episode ends when you call finish, when the budget is used up, when a \
time limit runs out, or as soon as the task is complete. The task only counts as complete if the final state stays \
valid for a short hold time with the robot standing still, and for tasks that involve placing a block the gripper \
must no longer touch it. A block counts as in a tray or on a platform only when it rests on that surface, not on \
another block.

Clock: there is one clock, the simulated time in seconds since the start of the episode. Every tool result carries \
it as time_s. move_tcp, set_gripper and wait take as much simulated time as the motion or the wait takes; observe \
takes none. Most tasks are static: objects stay where they are unless the robot moves them or the instruction \
says otherwise, and the clock only runs while a tool \
executes. Some tasks are dynamic: objects move on their own, and the world keeps moving while a tool executes and \
also while you are thinking. The time you take to produce a reply is measured, and the world advances by that \
time multiplied by the think time scale given with the instruction (normally 1) before the tool calls of that \
reply are carried out, so an observation is already old when you act on it. The tool calls of one reply are \
carried out one after the other without that delay between them. A dynamic task has a \
time limit in simulated seconds, given with the instruction and in every observation as time_limit_s; the episode \
ends when it runs out."""

_STATE = """

Observations: observe returns the instruction, the TCP position and yaw, the gripper opening, the name of the block \
currently held (or null), and for every block its name, colour, size (edge lengths along its own x, y, z), centre \
position and yaw. Where the task has one, it also returns the goal zone (kind, colour, centre, half width, height of \
its surface; a list `zones` when there are several) or the reach markers (colour and position of each, and the \
tolerance within which the TCP must end up at the one the instruction names), the tool calls used and allowed, and \
time_s. In a dynamic task every block also has its velocity in m/s."""

_BELT = """ In a task with a moving carrier, `belt` gives its direction along y (+1 or -1), its speed in m/s, and \
exit_y, the y coordinate at which a block riding on it leaves the workspace; a block has to be taken off the \
carrier before its centre passes exit_y."""

_VISION = f"""

Observations: observe returns the instruction, the TCP position and yaw, the gripper opening, the tool calls used \
and allowed, time_s (and time_limit_s in a dynamic task), and two {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} PNG images: \
'overhead' from a fixed camera above the far side of the table looking back at the arm, and 'wrist' from a camera \
on the gripper looking down past the fingers. No object \
positions are given. For each camera you get pinhole intrinsics (fx, fy, cx, cy in pixels; image origin top-left, \
u right, v down) and extrinsics: the camera position in the table frame and a rotation matrix whose columns are the \
camera's right, up and backward axes in the table frame (the camera looks along its negative z axis)."""

SYSTEM_PROMPT = {"state": _COMMON + _STATE + _BELT, "vision": _COMMON + _VISION + _BELT}


def tool_specs(task: str, mode=None) -> list[dict]:
    """The tools of a task: `TOOL_SPECS`, or for a registered family the base tools it offers and its own; for a
    family on the general interface, those the run's `mode` offers."""
    family = families.of_task(task)
    if family is None:
        return TOOL_SPECS
    if family.general:
        return [spec for spec in family.extra_specs if spec["name"] in family.offered_tools(mode)]
    described = {} if family.cell is None else family.cell.tool_descriptions
    base = [spec for spec in TOOL_SPECS if spec["name"] in family.base_tools]
    base = [{**spec, "description": described.get(spec["name"], spec["description"])} for spec in base]
    return base + list(family.extra_specs)


def family_prompt(task: str | None, observation_mode: str) -> str:
    """What a registered family appends to the system prompt, as a paragraph of its own; empty for other tasks."""
    family = None if task is None else families.of_task(task)
    return "" if family is None or family.general else "\n\n" + family.prompt_text(observation_mode)


def base_prompt(task: str | None, observation_mode: str, mode=None) -> str:
    """The system prompt before a family's paragraph: the desk arm's, or that of the family's own cell, which may
    have one for each mode of a run (`general.modes`)."""
    family = None if task is None else families.of_task(task)
    if family is None or family.cell is None:
        return SYSTEM_PROMPT[observation_mode]
    if mode is None:
        return family.cell.system_prompt[observation_mode]
    return family.cell.task_prompt.get(task, family.cell.policy_prompt)[mode.name]


def system_prompt(task: str, observation_mode: str) -> str:
    return base_prompt(task, observation_mode) + family_prompt(task, observation_mode)


MEASURED_CLOCK = (
    "The time you take to produce a reply is measured, and the world advances by that time multiplied by the think "
    "time scale given with the instruction (normally 1) before the tool calls of that reply are carried out, so an "
    "observation is already old when you act on it."
)
TOKEN_RATE_CLOCK = (
    "In this run thinking is charged by the length of your reply and not by how long it took: before the tool calls "
    "of a reply are carried out, the world advances by {delay:g} seconds plus 1 second for every {rate:g} output "
    "tokens of that reply, reasoning tokens included, so an observation is already old when you act on it."
)


def token_rate_prompt(
    observation_mode: str, tokens_per_s: float, first_token_delay_s: float, task: str | None = None
) -> str:
    """The system prompt of a run on the token-rate clock: the sentence on measured reply time gives way to the rule."""
    prompt = base_prompt(task, observation_mode)
    if prompt.count(MEASURED_CLOCK) != 1:
        raise ValueError("the system prompt no longer holds the sentence on measured reply time")
    return prompt.replace(MEASURED_CLOCK, TOKEN_RATE_CLOCK.format(delay=first_token_delay_s, rate=tokens_per_s))
