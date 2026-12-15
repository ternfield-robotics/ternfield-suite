"""G1: the tools a model gets, each a thin wrapper over `G1Env`. Nothing here is made for a job, a machine or an
object: the tools read the robot's own state and cameras and move the arm and the gripper. A scene's family keeps
its `G1Env` as `sim.state.robot`."""

import io
import math

from PIL import Image

from ternfield.families import ToolError

from . import robot
from .cameras import IMAGE_SIZE, MAX_IMAGES_PER_REPLY
from .env import DEFAULT_FORCE, RESET_S, G1Env

ACTUATION_TOOLS = ("move_pose", "move_joints", "set_gripper")
ROBOT_CALLS = ("get_state", "get_image", "move_pose", "move_joints", "set_gripper", "reset_protective_stop", "wait")
SPEED = (0.05, 1.0)
DEFAULT_SPEED = 0.5
PATHS = ("linear", "joint")
PATH_CHOICES = ": " + " or ".join(f"`{path}`" for path in PATHS)
MAX_WAIT_S = 60.0
MAX_WAYPOINTS = 8
MOVE_STATUSES = (
    "`ok`; `blocked`: the arm came to rest short of the goal against something and now holds where it stands; "
    "`protective_stop`: the arm stopped itself, for the `reason` given, and moves no further until "
    "reset_protective_stop (after a stop for contact force it has gone back along the way it came until the "
    "contact read under the limit)"
)
WAYPOINTS = (
    f"Instead of one target, `waypoints` may give 1 to {MAX_WAYPOINTS} targets, gone to in order with the same "
    "{shared}; the arm stops at the first that is not `ok`, and the result's `waypoints_completed` says how many were "
    "reached. Such a call counts as one call."
)
NO_PLANNER = (
    "The controller does the inverse kinematics and the interpolation and nothing more: it plans no way round "
    "anything and avoids no collision."
)
SPEED_RANGE = f"`speed` is a number from {SPEED[0]} to {SPEED[1]}, {DEFAULT_SPEED} when left out; outside that range the call is invalid."
POSE_SPEED = (
    f"{SPEED_RANGE} It is the share of the speed limits the move peaks at: on a `linear` path of "
    f"{robot.TCP_SPEED:g} m/s of the TCP and {math.degrees(robot.TCP_TURN_SPEED):.0f} degrees per second of turning, on "
    "a `joint` path of the joint speed limits."
)
JOINTS_SPEED = f"{SPEED_RANGE} It is the share of the joint speed limits the move peaks at."
REACHED = "Returns the `joints` and `tcp` reached. Takes as much cell time as the motion."


def _spec(name: str, description: str, properties: dict | None = None, required: tuple = ()) -> dict:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required)},
    }


def _numbers(count: int, description: str) -> dict:
    return {"type": "array", "items": {"type": "number"}, "minItems": count, "maxItems": count, "description": description}


_POSITION = _numbers(3, "[x, y, z] of the TCP in m.")
_ROTATION = _numbers(3, "[rx, ry, rz] in rad: the tool frame's orientation as axis times angle.")
_JOINTS = _numbers(6, "Six angles in rad, base to wrist 3.")
_SPEED = {"type": "number", "description": f"Share of the speed limits, {SPEED[0]} to {SPEED[1]}; {DEFAULT_SPEED} when left out."}


def specs(cameras) -> tuple[dict, ...]:
    """The robot's calls and finish for a scene with these cameras, as OpenAI function specs."""
    return (
        _spec(
            "get_state",
            "The robot controller's own state: `joints` (six angles in rad, base to wrist 3), `joint_velocities` "
            "(rad/s), `tcp` (`position` [x, y, z] in m and `rotation_vector` [rx, ry, rz] in rad, axis times angle, "
            "in the base frame), `gripper` (`opening_mm` between the pads, as the gripper reports it from the position "
            "of its finger drive: up to about 0.4 mm less than the width of what it grips, the more the harder it "
            "grips; `object_detected`: the drive stalled on something before reaching the commanded opening), "
            "`wrench` (`force` [fx, fy, fz] in N and `torque` "
            "[tx, ty, tz] in Nm that the surroundings and a held object put on the tool, at the flange, in base "
            "axes, from the flange sensor, with its noise), `protective_stop`, `calls_used`, `calls_allowed` "
            "and `time_s`. Takes no cell time.",
        ),
        _spec(
            "get_image",
            f"One {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} colour image from a camera, as it sees now. At most "
            f"{MAX_IMAGES_PER_REPLY} images per reply; a further call in the same reply returns the status "
            "`image_limit` and no image. Takes no cell time.",
            {"camera": {"type": "string", "enum": list(cameras)}},
            ("camera",),
        ),
        _spec(
            "move_pose",
            "Move the TCP to a pose in the base frame, with the controller's inverse kinematics: of the joint "
            "solutions, the one nearest to the present joint angles. `path` `linear` takes the TCP along a straight "
            "line, turning evenly; `joint` moves all joints together, so the TCP sweeps a curve. Any tool orientation "
            f"is allowed. {POSE_SPEED} {NO_PLANNER} {WAYPOINTS.format(shared='`path` and `speed`')} Statuses: {MOVE_STATUSES}; "
            "`unreachable` with a `reason` (`out of reach`, `joint limit` or `singularity on the line`), that target "
            f"not started. {REACHED}",
            {
                "position": _POSITION,
                "rotation_vector": _ROTATION,
                "waypoints": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_WAYPOINTS,
                    "items": {
                        "type": "object",
                        "properties": {"position": _POSITION, "rotation_vector": _ROTATION},
                        "required": ["position", "rotation_vector"],
                        "additionalProperties": False,
                    },
                },
                "path": {"type": "string", "enum": list(PATHS)},
                "speed": _SPEED,
            },
            ("path",),
        ),
        _spec(
            "move_joints",
            "Move all joints together to six absolute joint angles. A call with an angle outside the joint limits is "
            f"invalid and moves nothing. {JOINTS_SPEED} {NO_PLANNER} {WAYPOINTS.format(shared='`speed`')} Statuses: {MOVE_STATUSES}. "
            f"{REACHED}",
            {
                "joints": _JOINTS,
                "waypoints": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_WAYPOINTS,
                    "items": {
                        "type": "object",
                        "properties": {"joints": _JOINTS},
                        "required": ["joints"],
                        "additionalProperties": False,
                    },
                },
                "speed": _SPEED,
            },
        ),
        _spec(
            "set_gripper",
            f"Move the fingers to an opening between the pads, 0 to {robot.STROKE_MM:g} mm, gripping with at most "
            f"`force_n`, {robot.FORCE_N[0]:g} to {robot.FORCE_N[1]:g} N ({DEFAULT_FORCE:g} when left out). The fingers "
            "stop on what is between them and keep pressing with that force. Returns the `opening_mm` reached and "
            "`object_detected`. Statuses: `ok`, `protective_stop`. Takes up to 3 s of cell time.",
            {"opening_mm": {"type": "number"}, "force_n": {"type": "number"}},
            ("opening_mm",),
        ),
        _spec(
            "reset_protective_stop",
            f"Release a protective stop, as on the teach pendant. Takes {RESET_S:g} s of cell time. The arm then holds "
            "where it stands.",
        ),
        _spec(
            "wait",
            f"Let cell time pass with the robot holding still: `seconds` above 0, at most {MAX_WAIT_S:g}.",
            {"seconds": {"type": "number"}},
            ("seconds",),
        ),
        _spec(
            "finish",
            "End the job. `message` is free text for the person who gave the job. Nothing can be done after it.",
            {"message": {"type": "string"}},
            ("message",),
        ),
    )


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _vector(args: dict, key: str, count: int) -> list[float]:
    value = args.get(key)
    if not isinstance(value, list) or len(value) != count or not all(_number(v) for v in value):
        raise ToolError(f"{key} must be a list of {count} numbers")
    return [float(v) for v in value]


def _within(args: dict, key: str, low: float, high: float, default: float | None = None) -> float:
    value = args.get(key, default)
    if not _number(value) or not low <= value <= high:
        raise ToolError(f"{key} must be a number from {low:g} to {high:g}")
    return float(value)


def _only(args: dict, name: str, allowed: tuple, required: tuple = (), choices: str = "") -> None:
    """Refuse a call with an unknown or a missing argument, and say which one it is."""
    unknown = [key for key in args if key not in allowed]
    if unknown:
        named = ", ".join(f"`{key}`" for key in unknown)
        raise ToolError(f"{name} does not take {named}; it takes {', '.join(allowed) or 'no arguments'}")
    missing = [key for key in required if key not in args]
    if missing:
        raise ToolError(f"{name} needs {', '.join(f'`{key}`' for key in missing)}{choices}")


def png(image) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _round(values, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def _pose(env: G1Env) -> dict:
    position, vector = env.tcp()
    return {"joints": _round(env.joints()), "tcp": {"position": _round(position), "rotation_vector": _round(vector)}}


def _get_state(session, env: G1Env, args: dict) -> dict:
    _only(args, "get_state", ())
    force, torque = env.wrench()
    pose = _pose(env)
    return {
        "status": "ok",
        "joints": pose["joints"],
        "joint_velocities": _round(env.joint_velocities()),
        "tcp": pose["tcp"],
        "gripper": env.gripper(),
        "wrench": {"force": _round(force, 1), "torque": _round(torque, 2)},
        "protective_stop": env.protective_stop,
        "calls_used": session.tool_calls + 1,
        "calls_allowed": session.budget,
    }


def _get_image(session, env, args: dict, cameras) -> dict:
    _only(args, "get_image", ("camera",), ("camera",))
    camera = args["camera"]
    if camera not in cameras:
        raise ToolError(f"camera must be one of {', '.join(cameras)}")
    if session.reply_images >= MAX_IMAGES_PER_REPLY:
        return {"status": "image_limit", "error": f"at most {MAX_IMAGES_PER_REPLY} images per reply; ask again in your next reply"}
    session.reply_images += 1
    return {"status": "ok", "camera": camera, "images": {camera: png(env.sim.render(camera, *IMAGE_SIZE))}}


def _targets(args: dict, name: str, single: tuple, check) -> tuple[list, bool]:
    """The targets of a move, checked: the one given by `single` keys, or the list under `waypoints`."""
    if "waypoints" not in args:
        return [check(args)], False
    points = args["waypoints"]
    if any(key in args for key in single):
        raise ToolError(f"{name} takes either waypoints or {' and '.join(single)}, not both")
    if not isinstance(points, list) or not 1 <= len(points) <= MAX_WAYPOINTS:
        raise ToolError(f"waypoints must be a list of 1 to {MAX_WAYPOINTS} targets")
    for point in points:
        if not isinstance(point, dict) or set(point) != set(single):
            raise ToolError(f"each waypoint must be an object with {' and '.join(single)} and nothing else")
    return [check(point) for point in points], True


def _run(env: G1Env, plans, listed: bool) -> dict:
    """Follow one path after the other, each planned from where the one before ended, to the first fault."""
    done, status, extra = 0, "ok", {}
    for plan in plans:
        if env.protective_stop:
            status = "protective_stop"
            break
        path, reason = plan()
        if path is None:
            status, extra = "unreachable", {"reason": reason}
            break
        status = env.follow(path)
        if status != "ok":
            break
        done += 1
    if status == "protective_stop":
        extra = {"reason": env.stop_reason}
    return {"status": status, **extra, **({"waypoints_completed": done} if listed else {}), **_pose(env)}


def _joint_goal(env: G1Env, point: dict, key: str = "joints") -> list[float]:
    goal = _vector(point, key, robot.N)
    if not env.arm.within_limits(goal):
        raise ToolError(f"{key} outside the joint limits; nothing moved")
    return goal


def _move_joints(session, env: G1Env, args: dict, first: tuple = ()) -> dict:
    """`first` names the arguments a robot with more than one arm puts before these; they are checked there."""
    _only(args, "move_joints", (*first, "joints", "waypoints", "speed"), first)
    goals, listed = _targets(args, "move_joints", ("joints",), lambda point: _joint_goal(env, point))
    speed = _within(args, "speed", *SPEED, DEFAULT_SPEED)
    return _run(env, [lambda goal=goal: (env.plan_joints(goal, speed), "") for goal in goals], listed)


def _pose_goal(point: dict):
    return robot.pose_matrix(_vector(point, "position", 3), _vector(point, "rotation_vector", 3))


def _plan_pose(env: G1Env, pose, path: str, speed: float):
    if path == "linear":
        return env.plan_line(pose, speed)
    goal = env.solve(pose)
    return (None, env.unreachable_reason(pose)) if goal is None else (env.plan_joints(goal, speed), "")


def _move_pose(session, env: G1Env, args: dict, first: tuple = ()) -> dict:
    allowed = (*first, "position", "rotation_vector", "waypoints", "path", "speed")
    _only(args, "move_pose", allowed, (*first, "path"), PATH_CHOICES)
    poses, listed = _targets(args, "move_pose", ("position", "rotation_vector"), _pose_goal)
    speed = _within(args, "speed", *SPEED, DEFAULT_SPEED)
    if args["path"] not in PATHS:
        raise ToolError(f"path must be one of {', '.join(PATHS)}")
    return _run(env, [lambda pose=pose: _plan_pose(env, pose, args["path"], speed) for pose in poses], listed)


def _set_gripper(session, env: G1Env, args: dict, first: tuple = ()) -> dict:
    _only(args, "set_gripper", (*first, "opening_mm", "force_n"), (*first, "opening_mm"))
    opening = _within(args, "opening_mm", 0.0, robot.STROKE_MM)
    force = _within(args, "force_n", *robot.FORCE_N, DEFAULT_FORCE)
    if env.protective_stop:
        return {"status": "protective_stop", **env.gripper()}
    return {"status": env.set_gripper(opening, force), **env.gripper()}


def _reset(session, env: G1Env, args: dict) -> dict:
    _only(args, "reset_protective_stop", ())
    env.reset_protective_stop()
    return {"status": "ok", "protective_stop": env.protective_stop}


def _wait(session, env: G1Env, args: dict) -> dict:
    _only(args, "wait", ("seconds",), ("seconds",))
    seconds = _within(args, "seconds", 0.0, MAX_WAIT_S)
    if seconds == 0:
        raise ToolError("seconds must be above 0")
    env.wait(seconds)
    return {"status": "ok"}


def _finish(session, env: G1Env, args: dict) -> dict:
    if set(args) != {"message"} or not isinstance(args["message"], str):
        raise ToolError("finish takes one argument, message, a string")
    return {"status": "ok"}


HANDLERS = {
    "get_state": _get_state,
    "move_pose": _move_pose,
    "move_joints": _move_joints,
    "set_gripper": _set_gripper,
    "reset_protective_stop": _reset,
    "wait": _wait,
    "finish": _finish,
}


def call(session, name: str, args: dict, cameras) -> dict:
    """Carry out one G1 tool call of a session whose scene keeps its `G1Env` as `sim.state.robot`."""
    env = session.sim.state.robot
    env.advance = lambda targets: session.step(targets) or False
    if name == "get_image":
        return _get_image(session, env, args, cameras)
    return HANDLERS[name](session, env, args)
