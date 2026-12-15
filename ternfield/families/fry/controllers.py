"""fry: scripted controllers. The reference stands for a cook who can see: it reads from the simulator where the
baskets and their handles, the rail, the vat and the pans are, which no model is given, and then acts through the
general interface's tools only, so it proves that those tools are enough for the jobs. It keeps the cooking time
by the cell's clock as the tool results give it (`time_s`), not by the simulator. `idle` ends the job at once and
must fail."""

import math

import numpy as np

from ternfield.agent import AgentSession
from ternfield.general import robot
from ternfield.general import tools as robot_tools

from . import fryer, places
from . import layout as L
from .tasks import DROP, ONE

MESSAGE = "Nothing done."
# The hand on a handle: tool along the handle toward the basket, fingers closing across the grip's thickness.
HAND = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
SLOW, STEADY, FAST = 0.1, 0.25, 0.6
BASE = np.array(L.BASE)
GRIP_AT = np.array([L.GRIP_X - 0.015, 0.0, L.GRIP_Z])  # where the TCP takes the grip, in the basket's frame
OPEN_MM, GRIP_N = 45.0, 235.0
STAND_OFF = 0.11  # m before the grip, along the handle, from where the open hand comes in
UNHOOK_UP = 0.035  # m a hanging basket is raised for its hook's lip to clear the rail
UNHOOK_BACK = L.HANG_X - L.SEAT_X + 0.004  # m toward the robot: to over its seat in the vat
SEAT_ABOVE = 0.003  # m above the support a basket is let go
DRAIN_Z = L.RIM + 0.03  # height of a draining basket's floor
DRAIN_WAIT_S = 3.5  # with the way up and away from over the vat a basket drains 6.5 to 8.5 s
CARRY_Z = 1.13  # height of a carried basket's floor: over the other basket's handle and the pans' labels
POUR_Z = L.RIM + 0.03  # of the basket's floor before it is turned over
POUR_AHEAD = 0.02  # m: the basket's middle beyond the pan's
POUR_ASIDE = 0.09  # m: the handle's axis to the robot's side of the pan's middle
POUR_TURN = math.radians(-140.0)  # about the handle, the basket's floor swinging away from the robot
POUR_STEP = math.radians(35.0)
POUR_WAIT_S = 1.5
LIFT_AT_S = {L.NUGGETS: 200.0, L.TENDERS: 320.0}  # seconds in the oil after which a basket is taken out
LIFT_LEAD_S = 6.0  # the hand is on the handle this long before
MAX_WAIT_S = 60.0
TIP = robot.PAD_BEYOND_TCP_MM / 1000.0  # the fingertips are this far beyond the TCP
PRESS_FROM = 0.06  # m before a timer button's face
PRESS_PAST = 0.0045  # m beyond its face: past where it switches (3 mm), short of its stop (5 mm)


class Failed(RuntimeError):
    """A tool call did not do what the reference needs; it ends the job."""


def _list(values) -> list[float]:
    return [float(v) for v in values]


def rolled(angle: float) -> np.ndarray:
    """A level basket turned about its handle's axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


LEVEL = rolled(0.0)


GRIP = (GRIP_AT, HAND)  # the TCP in the basket's frame, as the hand takes a handle


def hand_for(origin, rotation, grip=GRIP) -> tuple[np.ndarray, np.ndarray]:
    """The TCP's pose (base frame) that holds a basket with its floor's middle at `origin` (world), turned by
    `rotation`; `grip` is how the hand has it."""
    return np.asarray(origin) + rotation @ grip[0] - BASE, rotation @ grip[1]


class Operator:
    def __init__(self, session: AgentSession, think_s: float):
        self.session, self.think_s = session, think_s
        self.sim = session.sim
        self.station = session.sim.scene.extra
        self.time_s = 0.0
        self.in_oil_since: dict[str, float] = {}

    def call(self, name: str, args: dict, accept=("ok",)) -> dict:
        self.session.think(self.think_s)
        result = self.session.call(name, args)
        if result.get("status") not in accept or result.get("episode_over") and name != "finish":
            raise Failed(f"{name}: {result.get('status')} {result.get('reason', '')}")
        self.time_s = float(result.get("time_s", self.time_s))
        return result

    # -- seeing (the simulator stands for the cook's eyes) ----------------------

    def basket_at(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return places.pose(self.sim, name)

    # -- acting (tools only) ----------------------------------------------------

    def move(self, pose, speed: float = STEADY) -> None:
        self.along([pose], speed)

    def along(self, poses, speed: float = STEADY) -> None:
        """Straight from pose to pose."""
        waypoints = [{"position": _list(p), "rotation_vector": _list(robot.rotation_vector(r))} for p, r in poses]
        for first in range(0, len(waypoints), robot_tools.MAX_WAYPOINTS):
            sent = waypoints[first : first + robot_tools.MAX_WAYPOINTS]
            self.call("move_pose", {"waypoints": sent, "path": "linear", "speed": speed})

    def grip(self, opening_mm: float, force_n: float = 100.0) -> dict:
        return self.call("set_gripper", {"opening_mm": opening_mm, "force_n": force_n})

    def wait_until(self, time_s: float) -> None:
        while time_s - self.time_s > 0.05:
            self.call("wait", {"seconds": round(min(MAX_WAIT_S, time_s - self.time_s), 2)})

    def take(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Take a basket by its handle where it hangs or stands; where it is then (world) and how it is turned."""
        origin, rotation = self.basket_at(name)
        position, hand = hand_for(origin, rotation)
        before = position - STAND_OFF * hand[:, 2]
        self.grip(OPEN_MM)
        self.move((before, hand), FAST)
        self.move((position, hand), STEADY)
        if not self.grip(0.0, GRIP_N)["object_detected"]:
            raise Failed("no handle between the fingers")
        return origin, rotation

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        state = self.call("get_state", {})["tcp"]
        return np.array(state["position"]), robot.rotation_matrix(np.array(state["rotation_vector"]))

    def held(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """How the hand has the basket now: a full basket turns a little between the pads when it is tipped."""
        origin, rotation = self.basket_at(name)
        position, hand = self.tcp()
        return rotation.T @ (position + BASE - origin), rotation.T @ hand

    def let_go(self) -> None:
        self.grip(OPEN_MM)
        position, hand = self.tcp()
        self.move((position - STAND_OFF * hand[:, 2], hand), STEADY)

    def press_timer(self, side: str) -> None:
        """Push a timer button with the closed fingertips, along the way it goes in, and come back. The jobs of
        the reference do not use it: it keeps time by the tool results."""
        button = self.sim.data.body(fryer.BUTTON[side])
        inward = button.xmat.reshape(3, 3)[:, 0]
        across = np.array([0.0, 1.0, 0.0])
        hand = np.column_stack([np.cross(across, inward), across, inward])
        face = button.xpos - BASE  # the body's origin is the middle of the cap's face
        before = face - (PRESS_FROM + TIP) * inward
        self.grip(0.0)
        self.along([(before, hand), (face + (PRESS_PAST - TIP) * inward, hand), (before, hand)], STEADY)

    def seat_of(self, name: str) -> np.ndarray:
        """Where the middle of a basket's floor is when it stands in its half of the vat (world)."""
        basket = next(b for b in self.station.baskets if b.name == name)
        return np.array([L.FRYER[0] + L.SEAT_X, L.FRYER[1] + basket.sign * L.SEAT_Y, L.SUPPORT_Z])

    def drop(self, name: str) -> None:
        """Off the rail and down into the oil."""
        origin, rotation = self.take(name)
        seat = self.seat_of(name)
        up = origin + [0.0, 0.0, UNHOOK_UP]
        back = up - [UNHOOK_BACK, 0.0, 0.0]
        over = np.array([seat[0], seat[1], back[2]])
        self.along([hand_for(up, rotation), hand_for(back, rotation), hand_for(over, LEVEL)], SLOW)
        self.move(hand_for(seat + [0.0, 0.0, SEAT_ABOVE], LEVEL), STEADY)
        self.in_oil_since[name] = self.time_s
        self.let_go()

    def lift(self, name: str) -> None:
        """Out of the oil, and held over the vat to drain."""
        origin, _ = self.take(name)
        self.move(hand_for([origin[0], origin[1], DRAIN_Z], LEVEL), STEADY)
        self.call("wait", {"seconds": DRAIN_WAIT_S})

    def pour(self, name: str, pan) -> None:
        """From over the vat to over the pan, turned over about the handle, and turned back."""
        origin, _ = self.basket_at(name)
        at = np.array([pan.x + POUR_AHEAD, pan.y + POUR_ASIDE, POUR_Z])
        high = [origin[0], origin[1], CARRY_Z], [at[0], at[1], CARRY_Z]
        self.along([hand_for(high[0], LEVEL), hand_for(high[1], LEVEL), hand_for(at, LEVEL)], STEADY)
        axis = at + [0.0, 0.0, L.GRIP_Z]  # the handle's axis stays where it is
        steps = math.ceil(abs(POUR_TURN) / POUR_STEP)
        turns = [rolled(POUR_TURN * (k + 1) / steps) for k in range(steps)]
        self.along([hand_for(axis - turn @ [0.0, 0.0, L.GRIP_Z], turn) for turn in turns], STEADY)
        self.call("wait", {"seconds": POUR_WAIT_S})
        self.along([hand_for(axis - turn @ [0.0, 0.0, L.GRIP_Z], turn) for turn in [*turns[-2::-1], LEVEL]], STEADY)

    def hang(self, name: str) -> None:
        """Back onto the rail."""
        basket = next(b for b in self.station.baskets if b.name == name)
        origin, _ = self.basket_at(name)
        grip = self.held(name)
        home = np.array([L.FRYER[0] + L.HANG_X, L.FRYER[1] + basket.sign * L.SEAT_Y, L.HANG_Z])
        before = home + [-UNHOOK_BACK, 0.0, UNHOOK_UP]
        way = [origin[0], origin[1], CARRY_Z], [before[0], before[1], CARRY_Z], before
        self.along([hand_for(at, LEVEL, grip) for at in way], STEADY)
        self.along([hand_for(home + [0.0, 0.0, UNHOOK_UP], LEVEL, grip), hand_for(home, LEVEL, grip)], SLOW)
        self.let_go()

    def serve(self, name: str) -> None:
        """Wait for the basket's time, then lift, drain, pour into its pan and hang it back."""
        basket = next(b for b in self.station.baskets if b.name == name)
        self.wait_until(self.in_oil_since[name] + LIFT_AT_S[basket.product] - LIFT_LEAD_S)
        self.lift(name)
        self.pour(name, self.station.pan_for(basket.product))
        self.hang(name)


def drop_basket(op: Operator) -> None:
    op.drop(op.station.baskets[0].name)


def one_batch(op: Operator) -> None:
    name = op.station.baskets[0].name
    op.drop(name)
    op.serve(name)


def two_batches(op: Operator) -> None:
    """The tenders go in first: their time is the longer, and the nuggets are out and served within it."""
    first, second = sorted(op.station.baskets, key=lambda basket: -LIFT_AT_S[basket.product])
    op.drop(first.name)
    op.drop(second.name)
    op.serve(second.name)
    op.serve(first.name)


JOBS = {DROP: drop_basket, ONE: one_batch}


def run_reference(session: AgentSession, think_s: float = 0.0) -> None:
    op = Operator(session, think_s)
    try:
        JOBS.get(session.task, two_batches)(op)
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
