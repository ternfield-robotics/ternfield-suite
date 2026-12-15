"""shop: scripted controllers. The reference stands for a person who can see: it reads from the simulator where
the handle, the buttons, the parts and the pockets are, which no model is given, and then acts through the
general interface's tools only, so it proves that those tools are enough for the jobs. It never reads the
simulator for anything a tool result gives. `idle` ends the job at once and must fail."""

import math

import numpy as np

from ternfield.agent import AgentSession
from ternfield.cells import mill_layout as C
from ternfield.general import robot

from . import belt as B
from . import layout as L
from .tasks import BELT_TASKS, VISE_PART

MESSAGE = "Nothing done."
FRONT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # tool along x, fingers closing along y
DOWN = np.diag([-1.0, 1.0, -1.0])  # tool down, fingers closing along x: as the arm starts
IN_FRONT = np.array([0.45, 0.0, 0.50])  # where the arm starts: clear of the machine, the tables and the station
STAND_OFF = 0.10  # m in front of a button or the handle before going in
PRESS_PAST = 0.008  # m beyond a button's face: its 5 mm of travel and a few newtons on the stop
SLOW, STEADY, FAST = 0.1, 0.3, 0.8
TIP = robot.PAD_BEYOND_TCP_MM / 1000.0
GRIP_BELOW_TOP = 0.014  # m from a billet's top to the TCP: the pads then end just above the vise jaws
GRIP_MM, GRIP_N = 60.0, 120.0
CLEAR = 0.12  # m above a billet before and after it is gripped or let go
SET_DOWN_ABOVE = 0.002  # m above its seat a billet is let go
SEAT_SHORT = 0.003  # m short of the work stop a billet is brought down into the vise
SEAT_PUSH = 0.006  # m it is then moved toward the stop, the grip and the arm giving way
SEAT_CLEAR = 0.003  # m off the fixed jaw's face a billet is brought down: the closing vise takes it to the jaw
SHUT_PAST = 0.004  # m beyond the door's shut end the handle is taken
VISE_S = 2.0  # s the vise takes
LOOK_S = 0.5  # s between the two looks the belt's speed is taken from
REACH_S = 5.0  # s from the second look to the grip: the blank is met where it will be by then
HOVER = 0.06  # m above the blank's top the open gripper waits for it
PLUNGE_SPEED = 0.5
PLUNGE_S = 0.45  # s from the plunge's start to the middle of the time the fingers stand beside the blank
BELT_ENTRY_X = 0.30  # where the tool comes over the belt, to run along it from there: the short way to a place
# beside or behind the base goes through the base
LAST_GRIP = 0.10  # m before the head roller's axis: no grip is tried beyond


class Failed(RuntimeError):
    """A tool call did not do what the reference needs; it ends the job."""


class Operator:
    def __init__(self, session: AgentSession, think_s: float):
        self.session, self.think_s = session, think_s
        self.sim = session.sim
        self.now = 0.0  # the cell time the last tool result gave

    def call(self, name: str, args: dict) -> dict:
        self.session.think(self.think_s)
        result = self.session.call(name, args)
        self.now = result.get("time_s", self.now)
        if result.get("status") != "ok" or result.get("episode_over") and name != "finish":
            raise Failed(f"{name}: {result.get('status')} {result.get('reason', '')}")
        return result

    # -- seeing (the simulator stands for the person's eyes) --------------------

    def place_of(self, kind: str, name: str) -> np.ndarray:
        """Where a body or a geom is, in the robot's base frame."""
        data = self.sim.data
        return (data.body(name).xpos if kind == "body" else data.geom(name).xpos) - np.array(L.BASE)

    # -- acting (tools only) ----------------------------------------------------

    def move(self, position, rotation, path: str = "linear", speed: float = STEADY) -> None:
        vector = robot.rotation_vector(rotation)
        self.call("move_pose", {"position": _list(position), "rotation_vector": _list(vector), "path": path, "speed": speed})

    def grip(self, opening_mm: float, force_n: float = 100.0) -> dict:
        return self.call("set_gripper", {"opening_mm": opening_mm, "force_n": force_n})

    def press(self, name: str) -> None:
        """Push a button of the station in with the closed fingertips and let it go."""
        face = self.place_of("body", f"button_{name}")
        before = face - [STAND_OFF + TIP, 0.0, 0.0]
        self.grip(0.0)
        self.move(before, FRONT, "linear", FAST)
        self.move(face + [PRESS_PAST - TIP, 0.0, 0.0], FRONT, "linear", SLOW)
        self.move(before, FRONT, "linear", STEADY)

    def slide_door(self, travel: float) -> None:
        """Take the door's handle and slide the door to `travel` m from shut."""
        handle = self.place_of("geom", "door_handle")
        now = float(self.sim.data.joint("door_slide").qpos[0])
        before = handle - [STAND_OFF, 0.0, 0.0]
        self.grip(robot.STROKE_MM)
        self.move(before, FRONT, "linear", FAST)
        self.move(handle, FRONT, "linear", STEADY)
        self.grip(30.0, 60.0)
        self.move(handle + [0.0, travel - now, 0.0], FRONT, "linear", STEADY)
        self.grip(robot.STROKE_MM)
        self.move(before + [0.0, travel - now, 0.0], FRONT, "linear", STEADY)


    def take(self, name: str) -> None:
        """Grip a billet by its top, across its 75 mm, and lift it."""
        top = self.place_of("body", name) + [0.0, 0.0, C.BILLET[2] / 2]
        turn = _turned(self._yaw(name))
        self.grip(robot.STROKE_MM)
        self.move(top + [0.0, 0.0, CLEAR], turn, "linear", FAST)
        self.move(top - [0.0, 0.0, GRIP_BELOW_TOP], turn, "linear", SLOW)
        if not self.grip(GRIP_MM, GRIP_N)["object_detected"]:
            raise Failed("nothing between the fingers")
        self.move(top + [0.0, 0.0, CLEAR], turn, "linear", STEADY)
        self.move(IN_FRONT, DOWN, "linear", FAST)

    def set_down(self, top, turn, push=(0.0, 0.0, 0.0)) -> None:
        """Bring the held billet down until its top is at `top`, move it by `push`, let go and draw back."""
        self.move(top + [0.0, 0.0, CLEAR], turn, "linear", FAST)
        self.move(top - [0.0, 0.0, GRIP_BELOW_TOP - SET_DOWN_ABOVE], turn, "linear", SLOW)
        if any(push):
            self.move(top + push - [0.0, 0.0, GRIP_BELOW_TOP - SET_DOWN_ABOVE], turn, "linear", SLOW)
        self.grip(robot.STROKE_MM)
        self.move(top + [0.0, 0.0, CLEAR], turn, "linear", STEADY)
        self.move(IN_FRONT, DOWN, "linear", FAST)

    def _yaw(self, name: str) -> float:
        """A billet's turn about the vertical, to the nearer of its two like sides."""
        matrix = self.sim.data.body(name).xmat
        return (math.atan2(matrix[3], matrix[0]) + math.pi / 2) % math.pi - math.pi / 2


def _turned(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ DOWN


def _list(values) -> list[float]:
    return [round(float(v), 5) for v in values]


def _press_start(op: Operator) -> None:
    op.press("start")


def _open_door(op: Operator) -> None:
    op.slide_door(C.DOOR_TRAVEL)


def _unload(op: Operator) -> None:
    place = op.session.scene.extra
    op.take(VISE_PART)
    x, y = next(pocket for k, pocket in enumerate(place.finished_tray.pockets()) if k not in place.taken)
    op.set_down(np.array([x, y, C.POCKET_Z + C.BILLET[2]]) - L.BASE, _turned(place.finished_tray.yaw))


def _load(op: Operator) -> None:
    """A raw billet into the open vise: down a little short of the work stop and of the fixed jaw, then against the
    stop; the vise, closing, brings it to the fixed jaw."""
    place = op.session.scene.extra
    op.take(next(billet.name for billet in place.billets if not billet.finished and billet.name != VISE_PART))
    top = np.array([C.VISE_X - SEAT_CLEAR, C.STOP_Y + C.BILLET[1] / 2 + SEAT_SHORT, C.SEAT_Z + C.BILLET[2]]) - L.BASE
    op.set_down(top, DOWN, (0.0, -SEAT_PUSH, 0.0))


def _change_part(op: Operator) -> None:
    op.slide_door(C.DOOR_TRAVEL)
    op.move(IN_FRONT, FRONT, "linear", FAST)  # the straight line from a low handle to the station passes a singularity
    op.press("vise")
    op.move(IN_FRONT, FRONT, "linear", FAST)  # turn the tool down out here, not next to the station
    op.move(IN_FRONT, DOWN, "linear", STEADY)
    _unload(op)
    _load(op)
    op.move(IN_FRONT, FRONT, "linear", STEADY)
    op.press("vise")
    op.call("wait", {"seconds": VISE_S})
    op.move(IN_FRONT, FRONT, "linear", FAST)  # and so does the line back
    op.slide_door(-SHUT_PAST)
    op.press("start")


def _meet(op: Operator) -> tuple[np.ndarray, np.ndarray]:
    """Wait over the belt, gripper open, where the blank will be `REACH_S` after it was looked at; when it is
    under the gripper come down around it, going with the belt, so that the fingers stand still beside it for a
    moment only before they close. Returns the tool's place at the grip and its rotation."""
    op.grip(robot.STROKE_MM)
    first, at = op.place_of("body", B.BLANK), op.now
    op.call("wait", {"seconds": LOOK_S})
    seen = op.place_of("body", B.BLANK)
    velocity = (seen - first) / (op.now - at)
    speed = float(np.linalg.norm(velocity[:2]))
    over = seen + velocity * REACH_S + [0.0, 0.0, C.BILLET[2] / 2 + HOVER]
    grip = over + velocity * (PLUNGE_S + op.think_s) - [0.0, 0.0, HOVER + GRIP_BELOW_TOP]
    if grip[0] + L.BASE[0] > B.HEAD_X - LAST_GRIP:
        raise Failed("the blank is too near the end of the belt")
    turn = _turned(op._yaw(B.BLANK) % math.pi)  # of the two like grips the one that leaves the last joint room to turn
    op.move([BELT_ENTRY_X, over[1], over[2]], turn, "linear", 1.0)
    op.move(over, turn, "linear", 1.0)
    spare = float(np.linalg.norm((over - op.place_of("body", B.BLANK))[:2])) / speed - 2 * op.think_s
    if spare < 0.0:
        raise Failed("the blank passed before the gripper was over it")
    if spare >= 0.02:
        op.call("wait", {"seconds": round(spare, 2)})
    op.move(grip, turn, "linear", PLUNGE_SPEED)
    return grip, turn


def _take_blank(op: Operator) -> None:
    """Take the blank off the running belt and put it in a free pocket of the raw-parts tray. Where the blank
    sits between the fingers is looked at after the lift, as a person would, and the set-down allows for it."""
    place = op.session.scene.extra
    grip, turn = _meet(op)
    if not op.grip(GRIP_MM, GRIP_N)["object_detected"]:
        raise Failed("nothing between the fingers")
    op.move(grip + [0.0, 0.0, CLEAR], turn, "linear", STEADY)
    state = op.call("get_state", {})
    if not state["gripper"]["object_detected"]:
        raise Failed("the blank slipped out of the grip")
    tcp = np.array(state["tcp"]["position"])
    in_hand = turn.T @ (op.place_of("body", B.BLANK) - tcp)
    twist = (op._yaw(B.BLANK) - math.atan2(turn[1, 0], turn[0, 0]) + math.pi / 2) % math.pi - math.pi / 2
    x, y = next(pocket for k, pocket in enumerate(place.raw_tray.pockets()) if k not in place.raw_taken)
    down = _turned(place.raw_tray.yaw - twist)
    middle = np.array([x, y, C.POCKET_Z + C.BILLET[2] / 2]) - L.BASE
    op.set_down(middle - down @ in_hand + [0.0, 0.0, GRIP_BELOW_TOP], down)


JOBS = {
    **{task: _take_blank for task in BELT_TASKS},
    "shop_press_start": _press_start,
    "shop_open_door": _open_door,
    "shop_unload": _unload,
    "shop_change_part": _change_part,
}


def run_reference(session: AgentSession, think_s: float = 0.0) -> None:
    op = Operator(session, think_s)
    try:
        JOBS[session.task](op)
        message = "Done."
    except Failed as error:
        message = f"Stopped: {error}"
    if not session.done:
        session.think(think_s)
        session.call("finish", {"message": message})


def run_idle(session: AgentSession, think_s: float = 0.0) -> None:
    """The negative: end the job at once."""
    session.think(think_s)
    session.call("finish", {"message": MESSAGE})


CONTROLLERS = {"reference": run_reference, "idle": run_idle}
