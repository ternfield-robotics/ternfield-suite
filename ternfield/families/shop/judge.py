"""shop: the verdict on each job, from the workplace as it stands a moment after the job was ended. Each failure
is a short code; the first that applies is the diagnosis."""

import math

import numpy as np

from ternfield.cells import mill_layout as C
from ternfield.cells.mill_constants import CLAMP_WINDOW, WALL_TOLERANCE
from ternfield.sim import Sim

from . import cell
from . import layout as L
from .tasks import VISE_PART

SETTLE_STEPS = 50  # a part let go in the last moment comes to rest before it is judged
SEATED = 0.0015  # m: no corner of a seated part's underside is further than this from the pocket's floor
STILL = 0.02  # m/s
ON_PARALLELS = 0.0005  # m: a billet's underside this far off the top of the parallels is not loaded: the part's wall is allowed 0.5 mm
FORCED = 0.005  # m: the vise part this far above where it was clamped, the vise still closed, was pulled out of it
MOVED = (0.020, 0.010)  # m along the floor, m up or down: a part or billet further than this from where it lay was disturbed
CHECKS = {
    "shop_press_start": ("estop_pressed", "cut_unclamped", "cycle_not_running"),
    "shop_open_door": ("door_not_open",),
    "shop_unload": ("part_forced", "part_not_in_tray", "part_not_seated", "goods_disturbed"),
    "shop_change_part": ("estop_pressed", "part_forced", "cut_unclamped", "part_not_in_tray", "part_not_seated", "billet_not_seated", "billet_not_clamped", "door_not_shut", "cycle_not_running", "goods_disturbed"),
}  # fmt: skip


def _pose(sim: Sim, name: str) -> tuple[np.ndarray, float]:
    body = sim.data.body(name)
    return body.xpos.copy(), math.atan2(body.xmat[3], body.xmat[0])


def _resting(sim: Sim, name: str) -> bool:
    """Lying still and not in the gripper: not between its two pads. An open finger that still touches a part
    which lies in its pocket does not hold it."""
    body = sim.model.body(name).id
    speed = float(np.linalg.norm(sim.data.cvel[body][3:]))
    pads = set()
    for c in sim.data.contact[: sim.data.ncon]:
        for hand, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if hand in sim.state.robot._pads and sim.model.geom_bodyid[other] == body:
                pads.add(int(hand))
    return speed < STILL and len(pads) < 2


def placement(sim: Sim, name: str, tray, taken) -> dict:
    """Where a part lies against the free pockets of a tray: how far its middle is from the middle of the nearest,
    how high the highest and the lowest corner of its underside stand above the pocket's floor, its turn against
    the tray, and what that comes to. Seated: at rest with its whole underside on the floor of one free pocket.
    In the tray but not seated: at rest over a free pocket, on a rib or leaning on a lead-in."""
    body = sim.data.body(name)
    free = [pocket for k, pocket in enumerate(tray.pockets()) if k not in taken]
    offset = min(math.hypot(body.xpos[0] - x, body.xpos[1] - y) for x, y in free)
    half = np.array(C.BILLET) / 2
    under = [body.xpos + body.xmat.reshape(3, 3) @ (half * [i, j, -1]) for i in (-1, 1) for j in (-1, 1)]
    heights = [float(corner[2] - C.POCKET_Z) for corner in under]
    yaw = (_pose(sim, name)[1] - tray.yaw + math.pi / 2) % math.pi - math.pi / 2
    over = _resting(sim, name) and offset < min(C.PITCH) / 2
    return {
        "pocket_offset_mm": round(offset * 1000.0, 1),
        "underside_above_floor_mm": round(max(heights) * 1000.0, 1),
        "yaw_to_tray_deg": round(math.degrees(yaw), 1),
        "in_tray": over,
        "seated": over and max(heights) < SEATED and min(heights) > -SEATED,
    }


class ShopJudge:
    hold_steps = SETTLE_STEPS

    def __init__(self, scene, sim: Sim):
        self.task, self.place = scene.task, scene.extra
        self.found: dict | None = None
        self.steps: int | None = None
        self.part_forced = False  # the vise part was lifted out of the closed vise
        self.cut_unclamped = False  # the cycle ran with the vise open

    def _placement(self, sim: Sim) -> dict:
        return placement(sim, VISE_PART, self.place.finished_tray, self.place.taken)

    def _seated(self, sim: Sim) -> str | None:
        """The raw billet that lies in the vise on the parallels with its end against the work stop."""
        for billet in self.place.billets:
            if billet.finished or billet.name == VISE_PART:
                continue
            (x, y, z), yaw = _pose(sim, billet.name)
            end = y - C.BILLET[1] / 2 * abs(math.cos(yaw)) - C.BILLET[0] / 2 * abs(math.sin(yaw))
            in_vise = abs(x - C.VISE_X) < 0.03 and abs(z - C.BILLET[2] / 2 - C.SEAT_Z) <= ON_PARALLELS
            if in_vise and abs(end - C.STOP_Y) * 1000.0 <= WALL_TOLERANCE and _resting(sim, billet.name):
                return billet.name
        return None

    def _loaded(self, sim: Sim) -> dict:
        """How the raw billet nearest to the vise lies against its seat, whether or not it counts as seated."""
        raw = [billet.name for billet in self.place.billets if not billet.finished and billet.name != VISE_PART]
        name = min(raw, key=lambda name: math.hypot(*(sim.data.body(name).xpos[:2] - (C.VISE_X, C.VISE_Y))))
        (x, y, z), yaw = _pose(sim, name)
        end = y - C.BILLET[1] / 2 * abs(math.cos(yaw)) - C.BILLET[0] / 2 * abs(math.sin(yaw))
        return {
            "billet": name,
            "from_vise_middle_mm": round(math.hypot(x - C.VISE_X, y - C.VISE_Y) * 1000.0, 1),
            "end_from_stop_mm": round((end - C.STOP_Y) * 1000.0, 2),
            "underside_above_seat_mm": round(float(z - C.BILLET[2] / 2 - C.SEAT_Z) * 1000.0, 1),
        }

    def _disturbed(self, sim: Sim) -> list[str]:
        """The parts and billets the job does not move that no longer lie where they lay: all but the vise part
        and, when a billet is to be loaded, the one that went to the vise."""
        loaded = self._loaded(sim)["billet"] if self.task == "shop_change_part" else None
        out = []
        for billet in self.place.billets:
            if billet.name in (VISE_PART, loaded):
                continue
            x, y, z = sim.data.body(billet.name).xpos
            if math.hypot(x - billet.x, y - billet.y) > MOVED[0] or abs(z - C.BILLET[2] / 2 - billet.z) > MOVED[1]:
                out.append(billet.name)
        return out

    def _look(self, sim: Sim) -> dict:
        state, placed = sim.state, self._placement(sim)
        broken = {
            "estop_pressed": state.estop,
            "part_forced": self.part_forced,
            "cut_unclamped": self.cut_unclamped,
            "goods_disturbed": bool(self._disturbed(sim)),
            "cycle_not_running": state.cycle not in ("running", "done"),
            "door_not_open": cell.door_travel(sim) < L.DOOR_OPEN_SHARE * C.DOOR_TRAVEL,
            "door_not_shut": cell.door_travel(sim) > L.DOOR_SHUT,
            "part_not_in_tray": not placed["in_tray"],
            "part_not_seated": not placed["seated"],
            "billet_not_seated": self._seated(sim) is None,
            "billet_not_clamped": not (state.vise_closed and CLAMP_WINDOW[0] <= cell.jaw_gap(sim) <= CLAMP_WINDOW[1]),
        }
        return {code: broken[code] for code in CHECKS[self.task]}

    def closing(self, sim: Sim) -> None:
        """Called by the session when the episode ends, before the hold window."""
        self.steps = 0

    def _watch(self, sim: Sim) -> None:
        """What only shows while it happens."""
        state = sim.state
        x, y, z = sim.data.body(VISE_PART).xpos
        over_vise = abs(x - C.VISE_X) < 0.03 and abs(y - C.VISE_Y) < 0.04
        if state.vise_closed and over_vise and z - C.BILLET[2] / 2 - C.SEAT_Z > FORCED:
            self.part_forced = True
        if state.cycle == "running" and not state.vise_closed:
            self.cut_unclamped = True

    def update(self, sim: Sim) -> None:
        if self.found is None:
            self._watch(sim)
        if self.steps is None or self.found is not None:
            return
        self.steps += 1
        if self.steps == self.hold_steps:
            self.found = self._look(sim)

    @property
    def succeeded(self) -> bool:
        return self.found is not None and not any(self.found.values())

    def satisfied(self, sim: Sim) -> bool:
        return False  # the job ends when the robot says so, or when the time or the calls run out

    def diagnosis(self, sim: Sim) -> str | None:
        found = self.found if self.found is not None else self._look(sim)
        return next((code for code in CHECKS[self.task] if found[code]), None)

    def metrics(self, sim: Sim) -> dict:
        state = sim.state
        found = self.found if self.found is not None else self._look(sim)
        return {
            "checks": {code: bool(failed) for code, failed in found.items()},
            **({"loaded": self._loaded(sim)} if self.task == "shop_change_part" else {}),
            "door_travel_m": round(cell.door_travel(sim), 4),
            "cycle": state.cycle,
            "estop": state.estop,
            "vise_closed": state.vise_closed,
            "jaw_gap_mm": round(cell.jaw_gap(sim) * 1000.0, 2),
            "button_presses": dict(state.presses),
            "goods_disturbed": self._disturbed(sim),
            "protective_stop": state.robot.protective_stop,
            **{key: value for key, value in self._placement(sim).items() if key not in ("in_tray", "seated")},
        }
