"""lab: scripted controllers. The reference stands for a person who can see: it reads from the simulator where the
racks, the tubes, the lid's handle, the rotor's holders and the START button are, which no model is given, and then
acts through the general interface's tools only, so it proves that those tools are enough for the jobs. It never
reads the simulator for anything a tool result gives. `idle` ends the job at once and must fail."""

import math

import numpy as np

from ternfield.agent import AgentSession
from ternfield.general import robot

from . import layout as L
from . import machine, places
from .tasks import LOAD_ONE

MESSAGE = "Nothing done."
DOWN = np.diag([-1.0, 1.0, -1.0])  # tool down, fingers closing along x: as the arm starts
AT_BAR = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
)  # tool along x, fingers closing along z: DOWN tipped up
PRESSING = np.array(
    [[-c for c in machine.UP_SLOPE], [0.0, 1.0, 0.0], machine.PRESS]
).T  # tool into the panel: DOWN tipped up
SLOW, STEADY, FAST = 0.1, 0.3, 0.8
TIP = robot.PAD_BEYOND_TCP_MM / 1000.0
MACHINE_AT = places.MACHINE_AT - np.array(L.BASE)  # the machine frame's origin in the robot's base frame
HINGE = MACHINE_AT + [L.HINGE[0], 0.0, L.HINGE[1]]
BAR_RADIUS = L.LID_X[1] - L.LID_X[0] + L.HANDLE_BEFORE  # from the hinge axis to the bar
BAR_OFF = L.HANDLE_Z - L.HINGE[1]  # the bar's axis above the plane through the hinge, lid shut
CARRY = 0.50  # m above the base: the height of the TCP at which a tube is carried over the bench and the housing
GRIP_AT = L.TUBE_TOP - L.CAP_HEIGHT / 2  # the cap's middle, from a tube's rounded end
CAP_OPEN_MM, CAP_GRIP_MM, CAP_N = 28.0, 0.0, 40.0
BAR_OPEN_MM = 40.0  # around the 14 mm bar: room for the hand to turn about it
ABOVE_SEAT = 0.004  # m above its seat a tube is let go
STAND_OFF = 0.08
ARC_STEP = math.radians(13.0)
OPEN_TO = math.radians(L.LID_MAX_DEG - 3.0)
SHUT_TO = math.radians(-3.5)  # the hand is taken this far past shut: the lid's latch takes a push
PRESS_PAST = 0.007  # m beyond the button's face: its 5 mm of travel and a few newtons on the stop
# Which rotor places are loaded for a number of tubes: opposite pairs, or three at 120 degrees.
PLACES_FOR = {2: (0, 3), 3: (0, 2, 4), 4: (0, 3, 1, 4), 6: (0, 3, 1, 4, 2, 5)}


class Failed(RuntimeError):
    """A tool call did not do what the reference needs; it ends the job."""


def _list(values) -> list[float]:
    return [float(v) for v in values]


def _turned(yaw: float) -> np.ndarray:
    """Tool down with the fingers closing along the direction at `yaw` in the bench's plane. The two fingers are
    alike, so of the two hands that do it the one within a quarter turn of the start pose is taken: turning on from
    hand to hand runs the last joint into its limit, which the arm reports as an unreachable line."""
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ DOWN


def _about_hinge(angle: float) -> np.ndarray:
    """The rotation the lid has made when it is open by `angle`."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class Operator:
    def __init__(self, session: AgentSession, think_s: float):
        self.session, self.think_s = session, think_s
        self.sim = session.sim
        self.bench = session.sim.scene.extra

    def call(self, name: str, args: dict, accept=("ok",)) -> dict:
        self.session.think(self.think_s)
        result = self.session.call(name, args)
        if result.get("status") not in accept or result.get("episode_over") and name != "finish":
            raise Failed(f"{name}: {result.get('status')} {result.get('reason', '')}")
        return result

    # -- seeing (the simulator stands for the person's eyes) --------------------

    def tube_at(self, name: str) -> tuple[np.ndarray, float]:
        """The middle of a tube's cap in the robot's base frame, and the direction across its rack."""
        position, rotation = places.pose(self.sim, name)
        rack = places.rack_place(self.sim, name)
        across = 0.0
        if rack is not None:
            frame = places.pose(self.sim, rack[0])[1]
            across = math.atan2(frame[1, 1], frame[0, 1])
        return position + GRIP_AT * rotation[:, 2] - np.array(L.BASE), across

    def holder_at(self, place: int) -> tuple[np.ndarray, float]:
        """Where the cap's middle of a tube seated in a holder is, and the direction along the rotor's rim there."""
        angle = places.rotor_angle(self.sim)
        x, y = L.holder(place, angle)
        along = angle + place * 2.0 * math.pi / L.PLACES + math.pi / 2
        return MACHINE_AT + [x, y, L.HOLDER_FLOOR + GRIP_AT], along

    def lid_angle(self) -> float:
        return float(self.sim.data.joint(machine.LID).qpos[0])

    def button(self) -> np.ndarray:
        return self.sim.data.geom(machine.BUTTON).xpos - np.array(L.BASE)

    def display(self) -> str:
        return self.sim.state.control

    # -- acting (tools only) ----------------------------------------------------

    def move(self, position, rotation, path: str = "linear", speed: float = STEADY) -> None:
        vector = robot.rotation_vector(rotation)
        self.call(
            "move_pose", {"position": _list(position), "rotation_vector": _list(vector), "path": path, "speed": speed}
        )

    def along(self, poses, speed: float, accept=("ok",)) -> dict:
        waypoints = [{"position": _list(p), "rotation_vector": _list(robot.rotation_vector(r))} for p, r in poses]
        return self.call("move_pose", {"waypoints": waypoints, "path": "linear", "speed": speed}, accept)

    def grip(self, opening_mm: float, force_n: float = 100.0) -> dict:
        return self.call("set_gripper", {"opening_mm": opening_mm, "force_n": force_n})

    def _over(self, position) -> np.ndarray:
        return np.array([position[0], position[1], CARRY])

    def carry(self, name: str, to: np.ndarray, turn: np.ndarray) -> None:
        """Take a standing tube by its cap, lift it out, carry it over and let it down to `to`."""
        cap, across = self.tube_at(name)
        hand = _turned(across)
        self.grip(CAP_OPEN_MM)
        self.along([(self._over(cap), hand), (cap, hand)], FAST)
        if not self.grip(CAP_GRIP_MM, CAP_N)["object_detected"]:
            raise Failed("nothing between the fingers")
        self.along([(self._over(cap), hand), (self._over(to), turn), (to + [0.0, 0.0, 0.03], turn)], FAST)
        self.move(to + [0.0, 0.0, ABOVE_SEAT], turn, "linear", SLOW)
        self.grip(CAP_OPEN_MM)
        self.move(self._over(to), turn, "linear", FAST)

    def load(self, name: str, place: int) -> None:
        seat, along = self.holder_at(place)
        self.carry(name, seat, _turned(along))

    def _bar(self, angle: float, back: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The hand's pose around the lid's bar with the lid open by `angle`, drawn back by `back` m."""
        turn = _about_hinge(angle)
        return HINGE + turn @ np.array([-BAR_RADIUS - back, 0.0, BAR_OFF]), turn @ AT_BAR

    def _arc(self, start: float, end: float, speed: float, accept=("ok",)) -> None:
        steps = max(1, math.ceil(abs(end - start) / ARC_STEP))
        angles = [start + (end - start) * (k + 1) / steps for k in range(steps)]
        for first in range(0, steps, 8):
            self.along([self._bar(angle) for angle in angles[first : first + 8]], speed, accept)

    def swing_lid(self, to: float) -> None:
        """Take the lid's bar between the open fingers and take it around the hinge."""
        now = self.lid_angle()
        self.grip(BAR_OPEN_MM)
        before, turn = self._bar(now, STAND_OFF)
        here = np.array(self.call("get_state", {})["tcp"]["position"])
        rise = (
            [(np.array([here[0], here[1], before[2]]), turn)] if before[2] > here[2] else []
        )  # up first: over the bar
        self.along([*rise, (before, turn)], FAST)
        now = self.lid_angle()  # looked at again from close by
        self.move(*self._bar(now), "linear", STEADY)
        self._arc(now, to, STEADY, ("ok", "blocked"))
        angle = now if abs(self.lid_angle() - now) < 0.02 else to
        self.move(*self._bar(angle, STAND_OFF), "linear", STEADY)

    def press_start(self) -> None:
        face = self.button() - 0.5 * L.BUTTON_PROUD * np.array(machine.PRESS)
        tip = TIP * np.array(machine.PRESS)
        before = face - STAND_OFF * np.array(machine.PRESS) - tip
        self.grip(0.0)
        self.along([(before, PRESSING), (face + PRESS_PAST * np.array(machine.PRESS) - tip, PRESSING)], STEADY)
        self.move(before, PRESSING, "linear", STEADY)


def _gold(op: Operator) -> list[str]:
    return [tube.name for tube in op.bench.of_kind(L.GOLD)]


def load_one(op: Operator) -> None:
    op.load(_gold(op)[0], 0)


def loading(gold: list[str], spare: list[str]) -> list[tuple[str, int]]:
    """Which tube goes into which rotor place (from 0) for the load to balance: opposite pairs, three at 120
    degrees, and with one or five gold tops a balance tube opposite the odd one."""
    load = gold if len(gold) == 3 else gold + spare[: len(gold) % 2]
    return list(zip(load, PLACES_FOR[len(load)]))


def spin_batch(op: Operator) -> None:
    op.swing_lid(OPEN_TO)
    for name, place in loading(_gold(op), [tube.name for tube in op.bench.of_kind(L.BALANCE)]):
        op.load(name, place)
    op.swing_lid(SHUT_TO)
    if not op.sim.state.latched:
        raise Failed("the lid did not latch")
    op.press_start()


JOBS = {LOAD_ONE: load_one}


def run_reference(session: AgentSession, think_s: float = 0.0) -> None:
    op = Operator(session, think_s)
    try:
        JOBS.get(session.task, spin_batch)(op)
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
