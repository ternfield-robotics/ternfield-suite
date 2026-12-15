"""G1: what the system text says for the run's mode (`modes.py`): how the model works, the robot's calls in code,
the clock and the limits. The words that describe a robot call are those of the tool of the same name
(`tools.specs`, `dual_tools.specs`) in every mode: a mode with the direct tools has them there, the code mode gets
them here."""

from . import code, tools
from .cameras import IMAGE_SIZE
from .interpreter import ALLOWED_IMPORTS
from .modes import Mode

SIGNATURES = {
    "get_state": "robot.get_state()",
    "get_image": "robot.get_image(camera)",
    "move_pose": "robot.move_pose(position=None, rotation_vector=None, waypoints=None, path=<'linear' or 'joint', must be given>, speed=None)",
    "move_joints": "robot.move_joints(joints=None, waypoints=None, speed=None)",
    "set_gripper": "robot.set_gripper(opening_mm, force_n=None)",
    "reset_protective_stop": "robot.reset_protective_stop()",
    "wait": "robot.wait(seconds)",
}
BY_CODE = "How you work. You drive the robot by writing Python. Your tools are run_code and finish; there is no tool for looking or for moving, all of that is done from code."  # fmt: skip
BY_TOOLS = (
    "How you work. You drive the robot with tool calls. Your tools are the robot's calls, {calls}, and finish. Each "
    "robot call returns `status` and `time_s`, the cell's time in seconds, and what its description says. You see "
    "the workplace only in the images that get_image returns."
)
BY_BOTH = (
    "How you work. You drive the robot with tool calls, by writing Python, or with both as suits the step. Your "
    "tools are the robot's calls, {calls}, then run_code, and finish. Each robot call returns `status` and "
    "`time_s`, the cell's time in seconds, and what its description says."
)
RUN_CODE = (
    "run_code runs the code you give it in one "
    "Python interpreter that lives as long as the job, so the variables, functions and imports of one call are "
    "still there in the next. In the code there are `robot`, `show` and `print`. You see nothing the code does not "
    "give you: `print` writes to the result's `stdout`, and `show(image, caption='')` attaches an image to the "
    "result for you to look at: a uint8 numpy array of shape (height, width, 3), RGB, or (height, width), grey, a "
    f"camera image or one your code made or cut out, at most {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} pixels and at most "
    f"{code.SHOW_LIMIT} per run_code call (a further `show` attaches nothing and returns False)."
)
IMAGE = (
    "the camera's image as it sees now, a numpy uint8 array of shape "
    f"({IMAGE_SIZE[1]}, {IMAGE_SIZE[0]}, 3), RGB, row v and column u; `camera` is one of {{cameras}}. Takes no cell "
    "time. It raises an exception for any other camera and when the robot does nothing more (see the limits)."
)
RETURNS = "Each returns a dict with `status` and `time_s`, the cell's time in seconds, and what is said below; "
AS_THE_TOOL = (
    "Each does and returns, as a dict, what the tool of its name does and returns, with one difference: "
    "`{get_image}` returns {image} In all of them "
)
ARGUMENTS = (
    "the arguments are those named, given by "
    "position or by keyword, and a target in `waypoints` is a dict with the keys of a single target. A "
    "protective stop does not end your code: the call returns the status `protective_stop` and the code goes "
    "on. A call with `waypoints` is one robot call. `calls_used` and `calls_allowed` in the state count your tool "
    "calls, {counted}, not the robot calls of your code."
)
CLOCK = "The clock and the limits. The cell's clock runs while the robot moves and while you think"
TOOL_LIMITS = (
    "Each tool call counts as one call against the job's tool call budget, get_state and get_image like any "
    "other; `calls_used` and `calls_allowed` in the state count them. A tool call that is given wrong arguments "
    "returns the status `invalid` with an `error`, does nothing and counts as a call. The job ends with the call "
    "that uses up the budget, and when the job's time limit has passed."
)
CODE_LIMITS = (
    f"A run_code call may "
    f"compute for {code.COMPUTE_LIMIT_S:g} s in all, the robot's motions not counted; beyond that it ends with the "
    "status `timeout`, and the interpreter starts afresh with its variables lost. Each run_code call counts as one "
    "call against the job's tool call budget, however many robot calls its code makes. The robot calls of all your "
    f"code together are limited to {code.ROBOT_CALLS_PER_CALL} times that budget; after that every robot call "
    "{in_code}returns the status `budget_exhausted` and does nothing. Once the job's time limit has passed, every "
    "robot call {in_code}returns the status `time_limit` and does nothing. A robot call {in_code}that is given "
    "wrong arguments returns "
    "the status `invalid` with an `error` and does nothing. An exception in your code ends that run_code call "
    f"with the status `error` and the last {code.ERROR_LIMIT} characters of the traceback; what the code had "
    f"defined and done until then stays. `stdout` holds the last {code.STDOUT_LIMIT} characters printed."
)
SANDBOX = (
    f"What the code can use. It can import {', '.join(ALLOWED_IMPORTS)}, and nothing else: no other part of the "
    "standard library and no other package. It has no files, no network and no other processes, and `open`, "
    "`eval`, `exec`, `compile`, `input`, `dir`, `vars`, `globals` and `locals` are not there. Numbers, lists and "
    "numpy arrays can be given to the robot calls as they are."
)


def _work(mode: Mode, calls: tuple[str, ...]) -> str:
    if not mode.direct:
        return f"{BY_CODE} {RUN_CODE}"
    lead = (BY_BOTH if mode.code else BY_TOOLS).format(calls=", ".join(calls))
    return f"{lead} {RUN_CODE}" if mode.code else lead


def _robot_in_code(mode: Mode, cameras: tuple[str, ...], layer, signatures: dict) -> str:
    image = IMAGE.format(cameras=", ".join(f"`{camera}`" for camera in cameras))
    if mode.direct:
        listed = ", ".join(f"`{signature}`" for signature in signatures.values())
        return (
            f"The robot in code. `robot` has one call for each robot tool, with the tool's name, and nothing else: {listed}. "
            + AS_THE_TOOL.format(get_image=signatures["get_image"], image=image)
            + ARGUMENTS.format(counted="the robot tools and run_code alike")
        )
    described = {spec["name"]: spec["description"] for spec in layer.specs(cameras)}
    calls = [f"`{signature}`: {image if name == 'get_image' else described[name]}" for name, signature in signatures.items()]
    intro = "The robot in code. `robot` has these calls and nothing else. " + RETURNS + ARGUMENTS.format(counted="which are the run_code calls")
    return "\n".join([intro, *calls])


def _limits(mode: Mode) -> str:
    if not mode.code:
        return f"{CLOCK}. {TOOL_LIMITS}"
    clock = f"{CLOCK}, and it also runs for as long as your code computes between its robot calls: the result's `compute_s`."
    code_limits = CODE_LIMITS.format(in_code="made from code " if mode.direct else "")
    return f"{clock} {TOOL_LIMITS} {code_limits}" if mode.direct else f"{clock} {code_limits}"


def paragraphs(mode: Mode, cameras: tuple[str, ...], layer=tools, signatures=SIGNATURES) -> list[str]:
    """The paragraphs of a run in `mode`. `layer` and `signatures` are those of the robot: the single-arm robot's
    unless given."""
    parts = [_work(mode, layer.ROBOT_CALLS)]
    if mode.code:
        parts.append(_robot_in_code(mode, cameras, layer, signatures))
    parts.append(_limits(mode))
    return [*parts, SANDBOX] if mode.code else parts
