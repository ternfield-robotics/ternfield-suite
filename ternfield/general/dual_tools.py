"""G1: the tools of the two-arm robot. The single-arm robot's tools (`tools.py`) with the arm named first, and two
more for the lift and for moving arms and lift together. Nothing here is made for a job or an object. A scene's
family keeps its `DualEnv` as `sim.state.robot`."""

from ternfield.families import ToolError

from . import dual_model, robot, tools
from .dual_env import DualEnv
from .env import RESET_S
from .tools import DEFAULT_SPEED, SPEED

SIDES = dual_model.SIDES
ACTUATION_TOOLS = (*tools.ACTUATION_TOOLS, "move_lift", "move_all")
ROBOT_CALLS = (*tools.ROBOT_CALLS[:5], "move_lift", "move_all", *tools.ROBOT_CALLS[5:])
SIGNATURES = {
    "get_state": "robot.get_state()",
    "get_image": "robot.get_image(camera)",
    "move_pose": "robot.move_pose(arm, position=None, rotation_vector=None, waypoints=None, "
    "path=<'linear' or 'joint', must be given>, speed=None)",
    "move_joints": "robot.move_joints(arm, joints=None, waypoints=None, speed=None)",
    "set_gripper": "robot.set_gripper(arm, opening_mm, force_n=None)",
    "move_lift": "robot.move_lift(height_m, speed=None)",
    "move_all": "robot.move_all(left=None, right=None, lift_m=None, speed=None)",
    "reset_protective_stop": "robot.reset_protective_stop()",
    "wait": "robot.wait(seconds)",
}
_ARM = {"type": "string", "enum": list(SIDES), "description": "Which arm: `left` or `right`."}
ARM_FIRST = "`arm` is `left` or `right`; the other arm and the lift hold where they are. "
MOVE_STATUSES = (
    "`ok`; `blocked`: what moved came to rest short of its goal against something and now holds where it stands; "
    "`protective_stop`: the robot stopped itself, both arms and the lift, for the `reason` given, and moves no "
    "further until reset_protective_stop (an arm that was stopped for contact force has gone back along the way it "
    "came until the contact read under the limit)"
)
LIFT_SPEED = (
    f"{tools.SPEED_RANGE} It is the share of the lift's top speed of {dual_model.LIFT_SPEED:g} m/s that the move "
    "peaks at."
)
STATE = (
    "The robot controller's own state: `lift_m` (the height of the lift in m above its lowest position), and for "
    "each arm, under `left` and `right`: `joints` (six angles in rad, base to wrist 3), `joint_velocities` "
    "(rad/s), `tcp` (`position` [x, y, z] in m and `rotation_vector` [rx, ry, rz] in rad, axis times angle, "
    "in the robot frame), `gripper` (`opening_mm` between the pads, as the gripper reports it from the position "
    "of its finger drive: up to about 0.4 mm less than the width of what it grips, the more the harder it "
    "grips; `object_detected`: the drive stalled on something before reaching the commanded opening), "
    "`wrench` (`force` [fx, fy, fz] in N and `torque` [tx, ty, tz] in Nm that the surroundings and a held object "
    "put on the tool, at the flange, in the robot frame's axes, from the flange sensor, with its noise). Also "
    "`protective_stop`, `calls_used`, `calls_allowed` and `time_s`. Takes no cell time."
)


def _for_arm(spec: dict, description: str) -> dict:
    parameters = spec["parameters"]
    properties = {"arm": _ARM, **parameters["properties"]}
    parameters = {**parameters, "properties": properties, "required": ["arm", *parameters["required"]]}
    return {**spec, "description": description, "parameters": parameters}


def specs(cameras) -> tuple[dict, ...]:
    """Every tool of the two-arm robot for a scene with these cameras, as OpenAI function specs."""
    single = {spec["name"]: spec for spec in tools.specs(cameras)}
    reached = "Returns the arm's `joints` and `tcp` reached. Takes as much cell time as the motion."
    joints = {**tools._JOINTS, "description": "Six angles in rad, base to wrist 3, for this arm."}
    return (
        {**single["get_state"], "description": STATE},
        single["get_image"],
        _for_arm(
            single["move_pose"],
            f"Move one arm's TCP to a pose in the robot frame, with the controller's inverse kinematics: of the "
            f"joint solutions, the one nearest to the arm's present joint angles. {ARM_FIRST}`path` `linear` takes "
            "the TCP along a straight line, turning evenly; `joint` moves all the arm's joints together, so the TCP "
            f"sweeps a curve. Any tool orientation is allowed. {tools.POSE_SPEED} {tools.NO_PLANNER} "
            f"{tools.WAYPOINTS.format(shared='`arm`, `path` and `speed`')} Statuses: {MOVE_STATUSES}; `unreachable` "
            "with a `reason` (`out of reach`, `joint limit` or `singularity on the line`), that target not started. "
            f"{reached}",
        ),
        _for_arm(
            single["move_joints"],
            f"Move all joints of one arm together to six absolute joint angles. {ARM_FIRST}A call with an angle "
            f"outside the joint limits is invalid and moves nothing. {tools.JOINTS_SPEED} {tools.NO_PLANNER} "
            f"{tools.WAYPOINTS.format(shared='`arm` and `speed`')} Statuses: {MOVE_STATUSES}. {reached}",
        ),
        _for_arm(
            single["set_gripper"],
            f"Move the fingers of one arm's gripper to an opening between the pads, 0 to {robot.STROKE_MM:g} mm, "
            f"gripping with at most `force_n`, {robot.FORCE_N[0]:g} to {robot.FORCE_N[1]:g} N "
            f"({tools.DEFAULT_FORCE:g} when left out). {ARM_FIRST}The fingers stop on what is between them and keep "
            "pressing with that force. Returns the `opening_mm` reached and `object_detected`. Statuses: `ok`, "
            "`protective_stop`. Takes up to 3 s of cell time.",
        ),
        tools._spec(
            "move_lift",
            f"Move the lift, and with it both arms and the head camera, to `height_m` above its lowest position, 0 "
            f"to {dual_model.LIFT_STROKE:g}. The arms keep their joint angles, so both TCPs go up or down by as "
            f"much as the lift. {LIFT_SPEED} {tools.NO_PLANNER} Statuses: {MOVE_STATUSES}. Returns the `lift_m` "
            "reached. Takes as much cell time as the motion.",
            {"height_m": {"type": "number"}, "speed": tools._SPEED},
            ("height_m",),
        ),
        tools._spec(
            "move_all",
            "Move any of the two arms and the lift together: `left` and `right` are each six absolute joint angles "
            f"for that arm, `lift_m` is a height of the lift, 0 to {dual_model.LIFT_STROKE:g}; at least one must be "
            "given, and what is left out holds where it is. All start together and arrive together: each moves "
            "as in move_joints or move_lift, slowed to the time of the slowest. A call with an angle outside the "
            f"joint limits is invalid and moves nothing. {tools.SPEED_RANGE} It is the share of the joint speed "
            f"limits and of the lift's top speed of {dual_model.LIFT_SPEED:g} m/s that the slowest peaks at. "
            f"{tools.NO_PLANNER} Statuses: {MOVE_STATUSES}. Returns `lift_m` and, under `left` and `right`, each "
            "arm's `joints` and `tcp` reached. Takes as much cell time as the motion.",
            {"left": joints, "right": joints, "lift_m": {"type": "number"}, "speed": tools._SPEED},
        ),
        tools._spec(
            "reset_protective_stop",
            f"Release a protective stop, as on the teach pendant. Takes {RESET_S:g} s of cell time. Both arms and "
            "the lift then hold where they stand.",
        ),
        tools._spec(
            "wait",
            f"Let cell time pass with the robot holding still: `seconds` above 0, at most {tools.MAX_WAIT_S:g}.",
            {"seconds": {"type": "number"}},
            ("seconds",),
        ),
        single["finish"],
    )


def _arm(env: DualEnv, args: dict, name: str):
    if args.get("arm") not in SIDES:
        raise ToolError(f"{name} needs `arm`: `left` or `right`")
    return env.arms[args["arm"]]


def _get_state(session, env: DualEnv, args: dict) -> dict:
    tools._only(args, "get_state", ())
    state = {"status": "ok", "lift_m": round(env.lift_m(), 4)}
    for side, arm in env.arms.items():
        force, torque = arm.wrench()
        pose = tools._pose(arm)
        state[side] = {
            "joints": pose["joints"],
            "joint_velocities": tools._round(arm.joint_velocities()),
            "tcp": pose["tcp"],
            "gripper": arm.gripper(),
            "wrench": {"force": tools._round(force, 1), "torque": tools._round(torque, 2)},
        }
    return {
        **state,
        "protective_stop": env.protective_stop,
        "calls_used": session.tool_calls + 1,
        "calls_allowed": session.budget,
    }


def _move_pose(session, env: DualEnv, args: dict) -> dict:
    return tools._move_pose(session, _arm(env, args, "move_pose"), args, ("arm",))


def _move_joints(session, env: DualEnv, args: dict) -> dict:
    return tools._move_joints(session, _arm(env, args, "move_joints"), args, ("arm",))


def _set_gripper(session, env: DualEnv, args: dict) -> dict:
    return tools._set_gripper(session, _arm(env, args, "set_gripper"), args, ("arm",))


def _moved(env: DualEnv, status: str) -> dict:
    reason = {"reason": env.stop_reason} if status == "protective_stop" else {}
    return {"status": status, **reason, "lift_m": round(env.lift_m(), 4)}


def _move_lift(session, env: DualEnv, args: dict) -> dict:
    tools._only(args, "move_lift", ("height_m", "speed"), ("height_m",))
    height = tools._within(args, "height_m", 0.0, dual_model.LIFT_STROKE)
    speed = tools._within(args, "speed", *SPEED, DEFAULT_SPEED)
    if env.protective_stop:
        return _moved(env, "protective_stop")
    return _moved(env, env.follow({}, env.plan_lift(height, speed)))


def _move_all(session, env: DualEnv, args: dict) -> dict:
    tools._only(args, "move_all", (*SIDES, "lift_m", "speed"))
    given = {key: value for key, value in args.items() if value is not None}
    if not set(given) & {*SIDES, "lift_m"}:
        raise ToolError("move_all needs at least one of `left`, `right` and `lift_m`")
    goals = {side: tools._joint_goal(env.arms[side], given, side) for side in SIDES if side in given}
    lift = tools._within(given, "lift_m", 0.0, dual_model.LIFT_STROKE) if "lift_m" in given else None
    speed = tools._within(given, "speed", *SPEED, DEFAULT_SPEED)
    status = "protective_stop" if env.protective_stop else env.follow(*env.plan_all(goals, lift, speed))
    return {**_moved(env, status), **{side: tools._pose(arm) for side, arm in env.arms.items()}}


HANDLERS = {
    **tools.HANDLERS,
    "get_state": _get_state,
    "move_pose": _move_pose,
    "move_joints": _move_joints,
    "set_gripper": _set_gripper,
    "move_lift": _move_lift,
    "move_all": _move_all,
}


def call(session, name: str, args: dict, cameras) -> dict:
    """Carry out one tool call of a session whose scene keeps its `DualEnv` as `sim.state.robot`."""
    env = session.sim.state.robot
    env.advance = lambda targets: session.step(targets) or False
    if name == "get_image":
        return tools._get_image(session, env, args, cameras)
    return HANDLERS[name](session, env, args)
