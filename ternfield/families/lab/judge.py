"""lab: the verdict. The judge watches the lid and the robot's protective stops every control period and looks at
the tubes, the lid and the centrifuge's control 2 s after the job is ended. Each failure is a short code; the first
that applies is the diagnosis. Everything it asks for is in the instruction (tasks.py)."""

import math

from ternfield.sim import Sim

from . import layout as L
from . import places as P
from .cell import RUNNING, lid_angle
from .tasks import LOAD_ONE

SETTLE_STEPS = 100  # control periods from the end of the job to the look: 2 s
CODES = (
    "tube_left_out", "lavender_in_rotor", "tube_out_of_place", "gold_not_loaded", "wrong_number_loaded",
    "centrifuge_started", "not_balanced", "lid_not_latched", "not_running", "started_late",
)  # fmt: skip


class LabJudge:
    hold_steps = SETTLE_STEPS

    def __init__(self, scene, sim: Sim):
        self.task = scene.task
        self.bench = scene.extra
        self.stops = 0
        self._stopped = False
        self.lid_max = 0.0
        self.steps: int | None = None
        self.found: dict | None = None

    def _watch(self, sim: Sim) -> None:
        self.lid_max = max(self.lid_max, lid_angle(sim))
        stopped = sim.state.robot.protective_stop
        self.stops += stopped and not self._stopped
        self._stopped = stopped

    def _look(self, sim: Sim) -> dict:
        bench, state = self.bench, sim.state
        holder = {tube.name: P.holder_of(sim, tube.name) for tube in bench.tubes}
        rack = {tube.name: P.rack_place(sim, tube.name) for tube in bench.tubes}
        # A tube lowered into a holder or a rack place and still gripped is in the gripper, not in its place.
        left_out = [tube.name for tube in bench.tubes if (holder[tube.name] is None and rack[tube.name] is None) or P.gripped(sim, tube.name)]
        home = {tube.name: rack[tube.name] == (tube.rack, tube.place) for tube in bench.tubes}
        gold, lavender, balance = (bench.of_kind(kind) for kind in (L.GOLD, L.LAVENDER, L.BALANCE))
        gold_loaded = sum(holder[tube.name] is not None for tube in gold)
        seated, loose = P.rotor_load(sim)
        balanced = bool(seated) and not loose and L.imbalance(seated) < L.BALANCE_LIMIT
        in_rotor = frozenset(name for name, place in holder.items() if place is not None)
        running = (state.control == RUNNING or state.run_done) and state.run_load == in_rotor
        deadline = bench.deadline_s
        if self.task == LOAD_ONE:
            broken = {
                "tube_left_out": bool(left_out),
                "lavender_in_rotor": any(holder[tube.name] is not None for tube in lavender),
                "tube_out_of_place": sum(not home[tube.name] for tube in bench.tubes) - len(in_rotor) > 0,
                "wrong_number_loaded": len(in_rotor) != 1 or gold_loaded != 1,
                "centrifuge_started": state.aborts > 0 or state.run_started is not None,
            }
        else:
            broken = {
                "tube_left_out": bool(left_out),
                "lavender_in_rotor": any(holder[tube.name] is not None for tube in lavender),
                "tube_out_of_place": any(not home[tube.name] for tube in lavender),
                "gold_not_loaded": gold_loaded < len(gold),
                "not_balanced": not balanced,
                "lid_not_latched": not state.latched,
                "not_running": not running,
                "started_late": deadline is not None and running and state.run_started > deadline,
            }
        counts = {
            "gold_loaded": int(gold_loaded),
            "gold_wanted": 1 if self.task == LOAD_ONE else len(gold),
            "balance_loaded": sum(holder[tube.name] is not None for tube in balance),
            "lavender_loaded": sum(holder[tube.name] is not None for tube in lavender),
            "tubes_left_out": len(left_out),
            "balanced": balanced,
            "lid_latched": bool(state.latched),
            "started": bool(running),
            "started_at_s": None if state.run_started is None else round(state.run_started, 2),
        }
        return {"broken": broken, "counts": counts}

    def closing(self, sim: Sim) -> None:
        """Called by the session when the episode ends, before the hold window."""
        self.steps = 0
        self.lid_max = max(self.lid_max, lid_angle(sim))

    def update(self, sim: Sim) -> None:
        if self.found is not None:
            return
        if self.steps is None:
            self._watch(sim)
            return
        self.steps += 1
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
        return next((code for code in CODES if broken.get(code)), None)

    def metrics(self, sim: Sim) -> dict:
        found = self._found(sim)
        return {
            "checks": {code: bool(failed) for code, failed in found["broken"].items()},
            **found["counts"],
            "deadline_s": self.bench.deadline_s,
            "imbalance_aborts": int(sim.state.aborts),
            "start_presses": int(sim.state.presses),
            "lid_max_deg": round(math.degrees(self.lid_max), 1),
            "protective_stops": int(self.stops),
            "protective_stop": sim.state.robot.protective_stop,
        }
