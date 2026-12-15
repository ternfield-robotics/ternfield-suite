"""shop: the verdict on a belt job. The judge watches the blank at every control period: how close the gripper came
to it, whether and where it was lifted off the belt, and how it left the belt otherwise. The attempt is over as soon
as the blank is in the bin or on the floor. It passes when the blank lies at rest in an empty pocket of the
raw-parts tray, by the test `shop_unload` uses for the finished tray, a moment after the job ends."""

import math

import numpy as np

from ternfield.cells import mill_layout as C
from ternfield.general import model
from ternfield.sim import Sim

from . import belt as B
from .judge import SETTLE_STEPS, _pose, placement

LIFTED = 0.015  # m the blank's middle is above where it rides, with a pad of each finger on it: taken off the belt
OFF_BELT = 0.015  # m its middle is below where it rides: it has left the carrying surface
DOWN = 0.15  # m below: in the bin or on its way to the floor
FLAT_Z = B.TOP + C.BILLET[2] / 2  # the middle of a blank that lies flat on the belt
CODES = ("blank_fell_off_end", "blank_knocked_off", "blank_on_belt", "blank_dropped", "part_not_in_tray", "part_not_seated")


def _touching(sim: Sim) -> set[int]:
    """The geoms of the gripper that touch the blank."""
    blank, on_hand = sim.model.body(B.BLANK).id, sim.state.robot._on_hand
    bodies = sim.model.geom_bodyid
    return {
        int(hand)
        for c in sim.data.contact[: sim.data.ncon]
        for hand, other in ((c.geom1, c.geom2), (c.geom2, c.geom1))
        if on_hand[hand] and bodies[other] == blank
    }


def _held(sim: Sim) -> bool:
    """The blank touches the gripper."""
    return bool(_touching(sim))


class BeltJudge:
    hold_steps = SETTLE_STEPS

    def __init__(self, scene, sim: Sim):
        self.place = scene.extra
        self._pads = [{sim.model.geom(model.GRIPPER_PREFIX + name).id for name in side} for side in model.PADS]
        self.start_x = float(sim.data.body(B.BLANK).xpos[0])
        self.closest = math.inf  # m between the tool centre point and the blank's middle
        self.lifted_at: float | None = None
        self.taken_x: float | None = None
        self.left: str | None = None  # how the blank left the belt without being lifted: "end" or "side"
        self.left_at: float | None = None
        self.down = False
        self.steps: int | None = None
        self.found: str | None = None  # the end state

    def _on_belt(self, x: float, y: float) -> bool:
        return B.TAIL_X <= x <= B.HEAD_X and abs(y - B.Y) <= B.WIDTH / 2

    def _watch(self, sim: Sim) -> None:
        (x, y, z), _ = _pose(sim, B.BLANK)
        tcp = sim.data.site(model.TCP_SITE).xpos
        self.closest = min(self.closest, float(np.linalg.norm(tcp - (x, y, z))))
        height = z - FLAT_Z
        if self.lifted_at is None and self.left is None:
            if height > LIFTED and self._gripped(sim):
                self.lifted_at, self.taken_x = sim.time, x
            elif height < -OFF_BELT:
                self.left, self.left_at = "end" if x > B.HEAD_X else "side", sim.time
        self.down = self.down or height < -DOWN

    def _gripped(self, sim: Sim) -> bool:
        """A pad of each finger is on the blank: a grasp, not a push from one side or from above."""
        touching = _touching(sim)
        return all(side & touching for side in self._pads)

    def _placement(self, sim: Sim) -> dict:
        return placement(sim, B.BLANK, self.place.raw_tray, self.place.raw_taken)

    def _end_state(self, sim: Sim) -> str:
        (x, y, z), _ = _pose(sim, B.BLANK)
        (bx, by), (sx, sy), height = B.BIN
        placed = self._placement(sim)
        if placed["in_tray"]:
            return "in_tray_pocket" if placed["seated"] else "on_tray_not_seated"
        if _held(sim):
            return "in_gripper"
        if abs(x - bx) < sx / 2 and abs(y - by) < sy / 2 and z < height:
            return "in_bin"
        if z < C.BILLET[1]:
            return "on_floor"
        if self._on_belt(x, y) and z - FLAT_Z > -OFF_BELT:
            return "on_belt"
        return "elsewhere"

    def closing(self, sim: Sim) -> None:
        self.steps = 0

    def update(self, sim: Sim) -> None:
        if self.found is not None:
            return
        self._watch(sim)
        if self.steps is not None:
            self.steps += 1
            if self.steps == self.hold_steps:
                self.found = self._end_state(sim)

    @property
    def over(self) -> bool:
        return self.down

    @property
    def succeeded(self) -> bool:
        return self.found == "in_tray_pocket"

    def satisfied(self, sim: Sim) -> bool:
        return False  # the job ends when the robot says so, when the blank is down, or at a limit

    def diagnosis(self, sim: Sim) -> str | None:
        state = self.found or self._end_state(sim)
        if state == "in_tray_pocket":
            return None
        if self.lifted_at is None:
            return {"end": "blank_fell_off_end", "side": "blank_knocked_off", None: "blank_on_belt"}[self.left]
        if state == "on_tray_not_seated":
            return "part_not_seated"
        return "part_not_in_tray" if state in ("in_gripper", "elsewhere") else "blank_dropped"

    def metrics(self, sim: Sim) -> dict:
        belt, diagnosis = self.place.belt, self.diagnosis(sim)
        return {
            "checks": {code: code == diagnosis for code in CODES},
            "belt_speed_mm_s": round(belt.speed * 1000.0, 2),
            "time_on_belt_s": round(B.time_on_belt(belt, self.start_x), 2),
            "lifted": self.lifted_at is not None,
            "lifted_at_s": None if self.lifted_at is None else round(self.lifted_at, 2),
            "taken_before_end_m": None if self.taken_x is None else round(B.HEAD_X - self.taken_x, 3),
            "left_belt": self.left,
            "left_belt_at_s": None if self.left_at is None else round(self.left_at, 2),
            "end_state": self.found or self._end_state(sim),
            "closest_gripper_mm": round(self.closest * 1000.0, 1),
            "protective_stop": sim.state.robot.protective_stop,
            **{key: value for key, value in self._placement(sim).items() if key not in ("in_tray", "seated")},
        }
