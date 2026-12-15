"""fry: the verdict. The judge counts the robot's protective stops every control period and looks at the pieces,
the baskets and the cell's record 2 s after the job is ended. Each failure is a short code; the first that applies
is the diagnosis. Everything it asks for is in the instruction (tasks.py). The fryer's timers are no part of it."""

import numpy as np

from ternfield.sim import CONTROL_DT, Sim

from . import cell
from . import layout as L
from . import places as P
from .tasks import DROP

SETTLE_STEPS = 100  # control periods from the end of the job to the look: 2 s
CODES = (
    "robot_in_oil", "piece_on_floor", "piece_spilled", "basket_not_in_vat", "basket_held", "piece_not_under_oil",
    "piece_wrong_pan", "piece_overcooked", "piece_undercooked", "basket_not_drained", "piece_not_in_pan",
    "basket_left_in_oil", "basket_not_put_back",
)  # fmt: skip


class FryJudge:
    hold_steps = SETTLE_STEPS

    def __init__(self, scene, sim: Sim):
        self.task = scene.task
        self.station = scene.extra
        self.stops = 0
        self._stopped = False
        self.steps: int | None = None
        self.found: dict | None = None

    def _watch(self, sim: Sim) -> None:
        stopped = sim.state.robot.protective_stop
        self.stops += stopped and not self._stopped
        self._stopped = stopped

    def _look(self, sim: Sim) -> dict:
        state = sim.state
        seconds = cell.cook_s(state)
        counts = dict.fromkeys(
            ("served", "in_pan", "undercooked", "overcooked", "wrong_pan", "on_floor", "left_in_basket", "loose_in_vat", "elsewhere"), 0
        )  # fmt: skip
        not_under_oil = 0
        not_drained = 0
        baskets = {}
        for basket in self.station.baskets:
            low, high = L.WINDOW_S[basket.product]
            own = self.station.pan_for(basket.product)
            cooked = []
            for piece in basket.pieces:
                at = P.pose(sim, piece.name)[0]
                cook = float(seconds[state.pieces[piece.name]])
                cooked.append(cook)
                pan = next((pan for pan in self.station.pans if P.in_pan(pan, at)), None)
                still = P.speed(sim, piece.name) < P.STILL
                if at[2] < P.FLOOR_BELOW:
                    counts["on_floor"] += 1
                elif P.in_basket(sim, basket.name, at):
                    counts["left_in_basket"] += 1
                    not_under_oil += not bool(P.under_oil(at))
                elif pan is not None and still:
                    counts["in_pan"] += 1
                    if pan is not own:
                        counts["wrong_pan"] += 1
                    elif cook < low:
                        counts["undercooked"] += 1
                    elif cook > high:
                        counts["overcooked"] += 1
                    else:
                        counts["served"] += 1
                elif bool(P.over_vat(at)) and at[2] < L.RIM:
                    counts["loose_in_vat"] += 1
                else:
                    counts["elsewhere"] += 1
            log = state.baskets[basket.name]
            drain = log.drain_steps * CONTROL_DT
            not_drained += log.lifted_at is not None and drain < L.DRAIN_S[0]
            baskets[basket.name] = {
                "product": basket.product,
                "dropped_at_s": None if log.dropped_at is None else round(log.dropped_at, 2),
                "lifted_at_s": None if log.lifted_at is None else round(log.lifted_at, 2),
                "cook_s_mean": round(float(np.mean(cooked)), 2),
                "drain_s": round(drain, 2),
                "basket_end": P.basket_place(sim, basket.name),
                "held": P.held(sim, basket.name),
            }
        wanted = sum(len(basket.pieces) for basket in self.station.baskets)
        ends = [entry["basket_end"] for entry in baskets.values()]
        spilled = counts["loose_in_vat"] + counts["elsewhere"] + counts["in_pan"]
        if self.task == DROP:
            broken = {
                "robot_in_oil": state.robot_oil_steps > 0,
                "piece_on_floor": counts["on_floor"] > 0,
                "piece_spilled": spilled > 0,
                "basket_held": any(entry["held"] for entry in baskets.values()),
                "basket_not_in_vat": any(end != P.IN_VAT for end in ends),
                "piece_not_under_oil": not_under_oil > 0,
            }
        else:
            broken = {
                "robot_in_oil": state.robot_oil_steps > 0,
                "piece_on_floor": counts["on_floor"] > 0,
                "piece_wrong_pan": counts["wrong_pan"] > 0,
                "piece_overcooked": counts["overcooked"] > 0,
                "piece_undercooked": counts["undercooked"] > 0,
                "basket_not_drained": not_drained > 0,
                "piece_not_in_pan": counts["served"] < wanted,
                "basket_left_in_oil": any(end == P.IN_VAT for end in ends),
                "basket_not_put_back": any(end not in (P.ON_RAIL, P.ON_FRYER) for end in ends),
            }
        return {"broken": broken, "counts": {**counts, "wanted": wanted}, "baskets": baskets}

    def closing(self, sim: Sim) -> None:
        """Called by the session when the episode ends, before the hold window."""
        self.steps = 0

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
            "baskets": found["baskets"],
            "timer_presses": {side: int(timer.presses) for side, timer in sim.state.timers.items()},
            "robot_in_oil_s": round(sim.state.robot_oil_steps * CONTROL_DT, 2),
            "protective_stops": int(self.stops),
            "protective_stop": sim.state.robot.protective_stop,
        }
