"""shop: the reference of a run in the mode `code`, for the two jobs with one act and for the belt jobs. Like the
reference it stands for a person who can see: where the button, the handle or the blank is it reads from the
simulator, outside the code, and writes into the code as numbers. Everything the robot does is then done by
run_code calls, as a model's would be: one that defines a helper and looks, one that uses the helper to do the job.
A belt job takes three: the blank is looked at before and after the first, which gives its speed; the second meets
it by the clock and lifts it; the third sets it down where a look at the lifted blank says. It proves that code
driving `robot` is enough for the jobs, and that such a run is recorded and replays."""

import json
import math

import numpy as np

from ternfield.agent import AgentSession
from ternfield.cells import mill_layout as C
from ternfield.general import modes, robot

from . import belt as B
from . import controllers
from . import layout as L
from .controllers import FAST, FRONT, PRESS_PAST, SLOW, STAND_OFF, STEADY, TIP, Operator, _list, _turned
from .tasks import BELT_TASKS

PREPARE = '''import numpy as np

FRONT = {front}

def go(position, speed):
    """A straight move of the TCP with the tool pointing at the machine; stops the code if it does not arrive."""
    result = robot.move_pose(position=np.asarray(position), rotation_vector=FRONT, path="linear", speed=speed)
    if result["status"] != "ok":
        raise RuntimeError(f"move to {{position}}: {{result}}")
    return result

show(robot.get_image("{camera}"), "before")
print(robot.get_state()["tcp"])
'''
PRESS = """face = np.array({place})
before = face - [{stand_off}, 0.0, 0.0]
robot.set_gripper(0.0, 100.0)
go(before, {fast})
go(face + [{press}, 0.0, 0.0], {slow})
go(before, {steady})
"""
SLIDE = """handle = np.array({place})
slide = np.array([0.0, {slide}, 0.0])
before = handle - [{stand_off}, 0.0, 0.0]
robot.set_gripper({open_mm})
go(before, {fast})
go(handle, {steady})
print(robot.set_gripper(30.0, 60.0))
go(handle + slide, {steady})
robot.set_gripper({open_mm})
go(before + slide, {steady})
"""


def _press_start(op: Operator) -> str:
    place = _list(op.place_of("body", "button_start"))
    return PRESS.format(place=place, stand_off=STAND_OFF + TIP, press=PRESS_PAST - TIP, fast=FAST, slow=SLOW, steady=STEADY)


def _open_door(op: Operator) -> str:
    place = _list(op.place_of("geom", "door_handle"))
    slide = round(C.DOOR_TRAVEL - float(op.sim.data.joint("door_slide").qpos[0]), 5)
    return SLIDE.format(place=place, slide=slide, stand_off=STAND_OFF, open_mm=robot.STROKE_MM, fast=FAST, steady=STEADY)


BELT_LOOK = """import json
import numpy as np

def go(position, speed):
    result = robot.move_pose(position=np.asarray(position), rotation_vector=TURN, path="linear", speed=speed)
    if result["status"] != "ok":
        raise RuntimeError(f"move to {{position}}: {{result}}")
    return result

robot.set_gripper({open_mm})
robot.wait({look_s})
show(robot.get_image("{camera}"), "the belt")
"""
BELT_MEET = """TURN = {turn}
over, grip = np.array({over}), np.array({grip})
go([{entry_x}, over[1], over[2]], 1.0)
spare = {under_at} - go(over, 1.0)["time_s"]
if spare < 0.0:
    raise RuntimeError("the blank passed before the gripper was over it")
if spare >= 0.02:
    robot.wait(spare)
go(grip, {plunge})
robot.set_gripper({grip_mm}, {grip_n})
go(grip + [0.0, 0.0, {clear}], {steady})
state = robot.get_state()
if not state["gripper"]["object_detected"]:
    raise RuntimeError("the blank is not in the grip")
print(json.dumps(state["tcp"]["position"]))
"""
BELT_SET_DOWN = """TURN = {turn}
low = np.array({low})
go(low + [0.0, 0.0, {clear}], {fast})
go(low, {slow})
robot.set_gripper({open_mm})
go(low + [0.0, 0.0, {clear}], {steady})
"""


def _take_blank(op: Operator) -> None:
    """The belt job in three run_code calls; the numbers are those of `controllers._take_blank`."""
    K, place = controllers, op.session.scene.extra
    first = op.place_of("body", B.BLANK)
    op.call("run_code", {"code": BELT_LOOK.format(open_mm=robot.STROKE_MM, look_s=K.LOOK_S, camera="cam_right")})
    seen = op.place_of("body", B.BLANK)
    velocity = (seen - first) / op.now
    over = seen + velocity * K.REACH_S + [0.0, 0.0, C.BILLET[2] / 2 + K.HOVER]
    grip = over + velocity * K.PLUNGE_S - [0.0, 0.0, K.HOVER + K.GRIP_BELOW_TOP]
    turn = _turned(op._yaw(B.BLANK) % math.pi)
    meet = BELT_MEET.format(
        turn=_list(robot.rotation_vector(turn)), over=_list(over), grip=_list(grip), entry_x=K.BELT_ENTRY_X,
        under_at=round(op.now + K.REACH_S, 3), plunge=K.PLUNGE_SPEED, grip_mm=K.GRIP_MM, grip_n=K.GRIP_N,
        clear=K.CLEAR, steady=STEADY,
    )  # fmt: skip
    tcp = np.array(json.loads(op.call("run_code", {"code": meet})["stdout"].strip().splitlines()[-1]))
    in_hand = turn.T @ (op.place_of("body", B.BLANK) - tcp)
    twist = (op._yaw(B.BLANK) - math.atan2(turn[1, 0], turn[0, 0]) + math.pi / 2) % math.pi - math.pi / 2
    x, y = next(pocket for k, pocket in enumerate(place.raw_tray.pockets()) if k not in place.raw_taken)
    down = _turned(place.raw_tray.yaw - twist)
    middle = np.array([x, y, C.POCKET_Z + C.BILLET[2] / 2 + K.SET_DOWN_ABOVE]) - L.BASE
    set_down = BELT_SET_DOWN.format(
        turn=_list(robot.rotation_vector(down)), low=_list(middle - down @ in_hand), clear=K.CLEAR, fast=FAST,
        slow=SLOW, steady=STEADY, open_mm=robot.STROKE_MM,
    )  # fmt: skip
    op.call("run_code", {"code": set_down})


def _one_act(op: Operator) -> None:
    prepare = PREPARE.format(front=_list(robot.rotation_vector(FRONT)), camera=op.session.sim.cell.cameras[0])
    op.call("run_code", {"code": prepare})
    op.call("run_code", {"code": CODE[op.session.task](op)})


CODE = {"shop_press_start": _press_start, "shop_open_door": _open_door}
JOBS = {**{task: _one_act for task in CODE}, **{task: _take_blank for task in BELT_TASKS}}


def run_reference(session: AgentSession, think_s: float = 0.0) -> None:
    if session.mode is not modes.CODE:
        controllers.run_reference(session, think_s)
        return
    if session.task not in JOBS:
        raise ValueError(f"the code reference does {', '.join(JOBS)} only")
    op = Operator(session, think_s)
    try:
        JOBS[session.task](op)
        message = "Done."
    except controllers.Failed as error:
        message = f"Stopped: {error}"
    if not session.done:
        session.think(think_s)
        session.call("finish", {"message": message})


CONTROLLERS = {**controllers.CONTROLLERS, "reference": run_reference}
