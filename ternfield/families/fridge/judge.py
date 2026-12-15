"""fridge: the verdict. The judge watches the door every control period (how long it is open, how long it is held
wide), notes how far it is open when the job is ended, and looks at the stock 2 s later. Each failure is a short
code; the first that applies is the diagnosis. Every number used here is in the instruction (tasks.py)."""

import math

from ternfield.sim import CONTROL_DT, Sim

from . import places as P
from .cell import door_angle
from .tasks import HOLD_DEG, HOLD_S, OPEN_DEG, SHUT_DEG, TILT_DEG

SETTLE_STEPS = 100  # control periods from the end of the job to the look: 2 s
REST_STEPS = 50  # control periods before the look over which a unit that counts must not have moved
CODES = ("door_not_held", "door_not_shut", "unit_on_floor", "stock_disturbed", "units_missing", "door_open_too_long")


class FridgeJudge:
    hold_steps = SETTLE_STEPS

    def __init__(self, scene, sim: Sim):
        self.cooler = scene.extra
        self.open_s = 0.0  # the door open by more than OPEN_DEG, in total
        self.held_s = 0.0  # the stretch the door now stands at HOLD_DEG or more
        self.longest_held_s = 0.0
        self.stops = 0
        self._stopped = False
        self.door_at_end: float | None = None
        self.steps: int | None = None
        self.before: dict[str, tuple] = {}
        self.found: dict | None = None

    def _watch(self, sim: Sim) -> None:
        angle = math.degrees(door_angle(sim))
        if angle > OPEN_DEG:
            self.open_s += CONTROL_DT
        self.held_s = self.held_s + CONTROL_DT if angle >= HOLD_DEG else 0.0
        self.longest_held_s = max(self.longest_held_s, self.held_s)
        stopped = sim.state.robot.protective_stop
        self.stops += stopped and not self._stopped
        self._stopped = stopped

    def _stands(self, sim: Sim, unit) -> tuple[int, int] | None:
        """The lane the unit counts in: upright, at rest, its whole foot in the lane."""
        position, rotation = P.pose(sim, unit.name)
        if P.tilt(rotation) >= math.radians(TILT_DEG):
            return None
        if unit.name in self.before and not P.stayed(self.before[unit.name], (position, rotation)):
            return None
        return P.lane(sim, self.cooler.cabinet, unit.name, unit.product)

    def _look(self, sim: Sim) -> dict:
        cooler = self.cooler
        stands = {unit.name: self._stands(sim, unit) for unit in cooler.units}
        new = [unit for unit in cooler.units if unit.lane is None]
        placed = {
            want.product: sum(
                unit.product == want.product and stands[unit.name] == (want.shelf, want.lane) for unit in new
            )
            for want in cooler.wants
        }
        tipped = sum(P.tilt(P.pose(sim, unit.name)[1]) >= math.radians(TILT_DEG) for unit in cooler.units)
        on_floor = sum(P.on_floor(sim, unit.name) for unit in cooler.units)
        door = door_angle(sim) if self.door_at_end is None else self.door_at_end
        limit = cooler.open_limit_s
        broken = {
            "door_not_held": cooler.hold and self.longest_held_s < HOLD_S,
            "door_not_shut": math.degrees(door) >= SHUT_DEG,
            "unit_on_floor": on_floor > 0,
            "stock_disturbed": any(unit.lane is not None and stands[unit.name] != unit.lane for unit in cooler.units),
            "units_missing": any(placed[want.product] < want.count for want in cooler.wants),
            "door_open_too_long": limit is not None and self.open_s > limit,
        }
        counts = {
            "units_placed": sum(min(placed[want.product], want.count) for want in cooler.wants),
            "units_wanted": sum(want.count for want in cooler.wants),
            "units_tipped": int(tipped),
            "units_on_floor": int(on_floor),
        }
        return {"broken": broken, "counts": counts, "door_deg": math.degrees(door)}

    def closing(self, sim: Sim) -> None:
        """Called by the session when the episode ends, before the hold window."""
        self.steps = 0
        self.door_at_end = door_angle(sim)

    def update(self, sim: Sim) -> None:
        if self.found is not None:
            return
        if self.steps is None:
            self._watch(sim)
            return
        self.steps += 1
        if self.steps == self.hold_steps - REST_STEPS:
            self.before = {unit.name: P.pose(sim, unit.name) for unit in self.cooler.units}
        if self.steps == self.hold_steps:
            self.found = self._look(sim)

    @property
    def succeeded(self) -> bool:
        return self.found is not None and not any(self.found["broken"].values())

    def satisfied(self, sim: Sim) -> bool:
        return False  # the job ends when the robot says so, or at a limit

    def _found(self, sim: Sim) -> dict:
        return self.found if self.found is not None else self._look(sim)

    def diagnosis(self, sim: Sim) -> str | None:
        broken = self._found(sim)["broken"]
        return next((code for code in CODES if broken[code]), None)

    def metrics(self, sim: Sim) -> dict:
        found = self._found(sim)
        return {
            "checks": {code: bool(failed) for code, failed in found["broken"].items()},
            **found["counts"],
            "door_open_s": round(self.open_s, 2),
            "door_open_limit_s": self.cooler.open_limit_s,
            "door_held_wide_s": round(self.longest_held_s, 2),
            "door_at_end_deg": round(found["door_deg"], 2),
            "protective_stops": int(self.stops),
            "protective_stop": sim.state.robot.protective_stop,
        }
