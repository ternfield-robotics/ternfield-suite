"""Scripted controllers for belt_pick and belt_stream, driven through the agent tools.

One decision is one group: observe, think, then act without another look. The
reference predicts where the named cube will be once it has thought and moved,
waits above that spot with the fingers either side of the cube's lane, comes
down, and closes when the cube is between the pads. Every tool result carries
the simulated time, which is what it times the descent and the grasp by. The
naive variant goes to where the cube was when it looked.

On a stream the same attempt is made for one cube after another: of the cubes
it is to take, the one furthest along the belt that can still be caught. When
there is none it waits and looks again; it is not told when cubes arrive.
"""

import math

from ternfield.agent import MAX_WAIT_S, WORKSPACE_HIGH, AgentSession
from ternfield.controllers.reference import (
    GRASP_MARGIN,
    _travel,
    carry_and_release,
    grip,
    roles,
)
from ternfield.motion import MIN_DURATION, TCP_SPEED, YAW_SPEED

HOVER_CLEARANCE = 0.03  # fingertips above the cube tops while waiting
FINGERTIP_DROP = 0.015  # the pads reach this far below the TCP
PAD_CLEARANCE = 0.003  # fingertips above the carrier at the grasp
GRIPPER_TIME = 0.7  # allowance for one set_gripper call
SETTLE_TIME = 0.5  # allowance for the arm to come to rest after a move
CLOSE_LEAD = 0.12  # seconds between telling the fingers to close and their grip on the cube
SLACK = 0.2
MIN_WAIT = 0.02
SCAN_STEP = 0.005  # spacing of the candidate grasp points along the lane
# Fingers almost across the lane, a little inside the yaw limit of pi/2.
LANE_YAW = 1.4
EXIT_MARGIN_S = 0.3  # do not try for a grasp that would come later than this before the window closes
IDLE_WAIT_S = MAX_WAIT_S  # belt_stream: between two looks when there is no cube to go for


def _move_time(start, goal, yaw_change: float = 0.0) -> float:
    """Upper estimate of how long the move_tcp calls from `start` to `goal` take; the first one also turns."""
    chunks = len(_travel(start, goal, None)[0])
    length = math.dist(start, goal) / chunks
    first = max(length / TCP_SPEED, abs(yaw_change) / YAW_SPEED, MIN_DURATION)
    return first + (chunks - 1) * max(length / TCP_SPEED, MIN_DURATION) + chunks * SETTLE_TIME


def _wait_until(session: AgentSession, now: float, until: float) -> float:
    """Wait in calls of at most MAX_WAIT_S; returns the simulated time afterwards."""
    while until - now >= MIN_WAIT and not session.done:
        now = session.wait(min(until - now, MAX_WAIT_S))["time_s"]
    return now


def _run_steps(session: AgentSession, steps: list[dict]) -> dict:
    result = {}
    for step in steps:
        result = session.call(step["tool"], step["args"])
        if session.done:
            break
    return result


def _riding(view: dict, cube: dict) -> bool:
    return abs(cube["velocity"][1]) >= view["belt"]["speed_m_s"] / 2


def _grasp_pose(view: dict, cube: dict, think_s: float, predict: bool) -> tuple[float, list[float], float] | None:
    """When and where to close on the cube: (time, hover position, yaw); None if the window will be over.

    With `predict` it is the first point along the lane that the arm can be ready at, after
    thinking and moving, before the cube gets there.
    """
    here = view["tcp"]["xyz"]
    x, y, z = cube["xyz"]
    hover_z = z + cube["size"][2] / 2 + HOVER_CLEARANCE + FINGERTIP_DROP
    if not predict:
        return view["time_s"], [x, y, hover_z], math.copysign(LANE_YAW, y)
    belt = view["belt"]
    speed = abs(cube["velocity"][1])
    descent = _move_time([0, 0, hover_z], [0, 0, z])
    last = belt["direction"] * (belt["exit_y"] - y) - speed * EXIT_MARGIN_S
    for ahead in [i * SCAN_STEP for i in range(int(max(last, 0) / SCAN_STEP) + 1)]:
        grasp_y = y + belt["direction"] * ahead
        yaw = math.copysign(LANE_YAW, grasp_y)
        if abs(grasp_y) > WORKSPACE_HIGH[1]:
            continue  # a cube of a stream is seen before it is in the range of move_tcp
        ready = GRIPPER_TIME + _move_time(here, [x, grasp_y, hover_z], yaw - view["tcp"]["yaw"]) + descent
        if think_s + ready + CLOSE_LEAD + SLACK <= ahead / speed:
            return view["time_s"] + ahead / speed, [x, grasp_y, hover_z], yaw
    return None


def _attempt(session: AgentSession, view: dict, cube: dict, pose: tuple, predict: bool) -> None:
    """One decision carried out: go for the cube at `pose` and, if the fingers hold it, put it in the tray."""
    grasp_time, hover, yaw = pose
    belt_top_z = cube["xyz"][2] - cube["size"][2] / 2
    grasp_z = max(cube["xyz"][2], belt_top_z + FINGERTIP_DROP + PAD_CLEARANCE)
    opening = cube["size"][0] + GRASP_MARGIN
    result = _run_steps(session, [grip(opening), *_travel(view["tcp"]["xyz"], hover, yaw)[0]])
    if session.done:
        return
    down = _travel(hover, [hover[0], hover[1], grasp_z], yaw)[0]
    if predict:
        descent = _move_time(hover, [hover[0], hover[1], grasp_z])
        _wait_until(session, result["time_s"], grasp_time - CLOSE_LEAD - descent)
        result = _run_steps(session, down)
        if not session.done:
            _wait_until(session, result["time_s"], grasp_time - CLOSE_LEAD)
    else:
        _run_steps(session, down)
    if session.done or session.call("set_gripper", {"opening_m": 0.0}).get("holding") != cube["name"]:
        return
    zone = view["zone"]
    place = [*zone["centre_xy"], zone["surface_z"] + cube["size"][2] / 2]
    _run_steps(session, carry_and_release([hover[0], hover[1], grasp_z], yaw, place, opening))


def run(session: AgentSession, think_s: float = 0.0, predict: bool = True, wrong_object: bool = False) -> None:
    """Observe, think, act; again after a miss. `wrong_object` goes for the cube the instruction does not name."""
    while not session.done:
        view = session.observe()
        session.think(think_s)
        if session.done:
            return
        named = roles(view)[0]
        cube = next(b for b in view["blocks"] if (b["colour"] != named) == wrong_object)
        if view["holding"] == cube["name"]:
            here = view["tcp"]["xyz"]
            zone = view["zone"]
            place = [*zone["centre_xy"], zone["surface_z"] + cube["size"][2] / 2]
            _run_steps(session, carry_and_release(here, view["tcp"]["yaw"], place, cube["size"][0] + GRASP_MARGIN))
            continue
        pose = _grasp_pose(view, cube, think_s, predict) if _riding(view, cube) else None
        if pose is None:
            session.finish()  # off the carrier or past catching: this controller has no plan for that
        else:
            _attempt(session, view, cube, pose, predict)


def run_stream(session: AgentSession, think_s: float = 0.0, takes: str = "wanted") -> None:
    """Observe, think, take one cube or wait; again until the stream is over.

    `takes` says which cubes go in the tray: the "wanted" colours, the "unwanted" ones, or "all".
    """
    while not session.done:
        view = session.observe()
        session.think(think_s)
        if session.done:
            return
        wanted = view["stream"]["wanted_colours"]
        direction = view["belt"]["direction"]
        mine = [c for c in view["blocks"] if takes == "all" or (c["colour"] in wanted) == (takes == "wanted")]
        riding = sorted((c for c in mine if _riding(view, c)), key=lambda c: -direction * c["xyz"][1])
        poses = ((cube, _grasp_pose(view, cube, think_s, True)) for cube in riding)
        cube, pose = next(((cube, pose) for cube, pose in poses if pose is not None), (None, None))
        if cube is None:
            session.wait(IDLE_WAIT_S)
        else:
            _attempt(session, view, cube, pose, True)
