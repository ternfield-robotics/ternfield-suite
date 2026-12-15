"""pick: the verdict, from the station as it stands a moment after the job was ended. It passes when exactly the
ordered units lie at rest in the order carton and nothing else does, the gripper touches no package, and every
other package is where it may be: in the tote, or in the stream jobs on the belt or in the returns bin. Each
failure is a short code; the first that applies is the diagnosis. The judge watches every control period which
packages were lifted, and in the stream jobs how the ordered package left the belt; a stream attempt is over as
soon as the ordered package is in the bin or on the floor, and a dwell attempt as soon as the tote has stopped at
the next station with the ordered package still in it."""

from collections import Counter

from ternfield.general import model
from ternfield.sim import Sim

from . import belt as B
from . import places as P
from . import transfer as T

SETTLE_STEPS = 100  # control periods: what was let go in the last moment comes to rest before it is judged
REST_STEPS = 50  # control periods before the look over which a package in the carton must not have moved
LIFTED = 0.015  # m a package's middle is above where it lay, with a pad of each finger on it
OFF_BELT = 0.015  # m its middle is below where it rode: it has left the carrying surface
DOWN_Z = 0.40  # m above the floor: a package whose middle is lower is in the bin or on the floor
CODES = ("holding_package", "package_dropped", "item_not_inside_carton", "wrong_item_in_carton", "order_incomplete", "item_not_at_rest")  # fmt: skip
LEFT_BELT = {"end": "ordered_fell_off_end", "side": "ordered_knocked_off", None: "ordered_on_belt"}
STREAM_CODES = (*LEFT_BELT.values(), *CODES)
WITH_TOTE = "ordered_left_with_tote"  # the dwell jobs: the conveyor took the tote away with the ordered package in it
DWELL_CODES = (WITH_TOTE, *CODES)
ARRIVED = 0.01  # m short of the next station: the tote has as good as stopped there


class PickJudge:
    hold_steps = SETTLE_STEPS

    def __init__(self, scene, sim: Sim):
        self.station = scene.extra
        self.stream = self.station.belt is not None
        self._pads = [{sim.model.geom(model.GRIPPER_PREFIX + name).id for name in side} for side in model.PADS]
        self._body = {package.name: sim.model.body(package.name).id for package in self.station.packages}
        self._lay = {package.name: P.pose(sim, package.name)[0] for package in self.station.packages}
        self.lifted: dict[str, float] = {}  # package -> when it was first lifted
        ordered = [package.name for package in self.station.packages if package.code in self.station.ordered]
        self.dwell = self.station.dwell_s is not None
        self._ordered = ordered[0] if self.stream or self.dwell else None  # these jobs order one package
        self.left: str | None = None  # how the ordered package left the belt without being lifted: "end" or "side"
        self.left_at: float | None = None
        self.taken_x: float | None = None
        self.down = False
        self.steps: int | None = None
        self.found: dict | None = None
        self.before: dict[str, tuple] = {}  # package -> its pose REST_STEPS before the look

    def _watch(self, sim: Sim) -> None:
        touched = P.touched(sim)
        for name, body in self._body.items():
            if name not in self.lifted and all(side & touched.get(body, set()) for side in self._pads):
                position = sim.data.xpos[body]
                if position[2] - self._lay[name][2] > LIFTED:
                    self.lifted[name] = sim.time
                    if name == self._ordered:
                        self.taken_x = float(position[0])
        if self.dwell and not self.down and self._travel(sim) > T.TRAVEL - ARRIVED:
            ordered = next(package for package in self.station.packages if package.name == self._ordered)
            self.down = P.where(sim, self.station, ordered) == P.TOTE
        if self.stream:
            x, _, z = sim.data.xpos[self._body[self._ordered]]
            if self._ordered not in self.lifted and self.left is None and z - self._lay[self._ordered][2] < -OFF_BELT:
                self.left, self.left_at = "end" if x > B.HEAD_X else "side", sim.time
            self.down = self.down or z < DOWN_Z

    def _look(self, sim: Sim) -> dict:
        """The end state: how many units are where, and which failures apply."""
        station, touched = self.station, P.touched(sim)
        where = {package.name: P.where(sim, station, package) for package in station.packages}
        inside = Counter(package.code for package in station.packages if where[package.name] == P.CARTON)
        correct = sum(min(count, station.ordered.get(code, 0)) for code, count in inside.items())
        allowed = (P.CARTON, P.CARTON_EDGE, P.TOTE, P.BELT, P.BIN)
        counts = {
            "units_correct_in_carton": correct,
            "units_wrong_in_carton": sum(inside.values()) - correct,
            "packages_dropped": sum(place not in allowed for place in where.values()),
        }
        broken = {
            "holding_package": any(body in touched for body in self._body.values()),
            "package_dropped": counts["packages_dropped"] > 0,
            "item_not_inside_carton": P.CARTON_EDGE in where.values(),
            "wrong_item_in_carton": counts["units_wrong_in_carton"] > 0,
            "order_incomplete": correct < sum(station.ordered.values()),
            "item_not_at_rest": any(place == P.CARTON and not self._at_rest(sim, name) for name, place in where.items()),
        }
        return {"counts": counts, "broken": broken, "where": where, "tote_travel": self._travel(sim)}

    def _travel(self, sim: Sim) -> float:
        """m the conveyor has carried the tote from the pick position."""
        return P.tote_pose(sim, self.station).y - self.station.tote.y

    def remember(self, sim: Sim) -> None:
        """Note where every package is, to see at the look whether it has moved since."""
        self.before = {name: P.pose(sim, name) for name in self._body}

    def _at_rest(self, sim: Sim, name: str) -> bool:
        """It has not moved since `remember`. A speed read at one instant is not used: the contact of a carton that
        lies still on a floor now and then chatters for a few hundredths of a second without moving it."""
        if name not in self.before:
            return P.at_rest(sim, name)
        return P.stayed(self.before[name], P.pose(sim, name))

    def closing(self, sim: Sim) -> None:
        """Called by the session when the episode ends, before the hold window."""
        self.steps = 0

    def update(self, sim: Sim) -> None:
        if self.found is not None:
            return
        self._watch(sim)
        if self.steps is not None:
            self.steps += 1
            if self.steps == self.hold_steps - REST_STEPS:
                self.remember(sim)
            if self.steps == self.hold_steps:
                self.found = self._look(sim)

    @property
    def over(self) -> bool:
        return self.down  # the ordered package is out of the robot's reach for good

    @property
    def succeeded(self) -> bool:
        return self.found is not None and not any(self.found["broken"].values())

    def satisfied(self, sim: Sim) -> bool:
        return False  # the job ends when the robot says so, when the ordered package of a stream is down, or at a limit

    def _diagnosis(self, found: dict) -> str | None:
        broken = found["broken"]
        if self.stream and broken["order_incomplete"] and self._ordered not in self.lifted:
            return LEFT_BELT[self.left]
        if self.dwell and broken["order_incomplete"] and found["tote_travel"] > T.LEFT and found["where"][self._ordered] == P.TOTE:
            return WITH_TOTE
        return next((code for code in CODES if broken[code]), None)

    def diagnosis(self, sim: Sim) -> str | None:
        return self._diagnosis(self.found if self.found is not None else self._look(sim))

    def metrics(self, sim: Sim) -> dict:
        found = self.found if self.found is not None else self._look(sim)
        diagnosis = self._diagnosis(found)
        checks = {code: code == diagnosis for code in LEFT_BELT.values()} if self.stream else {}
        if self.dwell:
            checks = {WITH_TOTE: diagnosis == WITH_TOTE}
        result = {
            "checks": {**checks, **{code: bool(failed) for code, failed in found["broken"].items()}},
            **found["counts"],
            "packages_lifted": len(self.lifted),
            "packages_in": dict(Counter(found["where"].values())),
            "protective_stop": sim.state.robot.protective_stop,
        }
        if self.stream:
            belt, lifted_at = self.station.belt, self.lifted.get(self._ordered)
            result |= {
                "belt_speed_mm_s": round(belt.speed * 1000.0, 2),
                "time_on_belt_s": round(B.time_on_belt(belt, float(self._lay[self._ordered][0])), 2),
                "lifted_before_end": lifted_at is not None,
                "lifted_at_s": None if lifted_at is None else round(lifted_at, 2),
                "taken_before_end_m": None if self.taken_x is None else round(B.HEAD_X - self.taken_x, 3),
                "left_belt": self.left,
                "left_belt_at_s": None if self.left_at is None else round(self.left_at, 2),
            }
        if self.dwell:
            released_at, lifted_at = sim.state.transfer.released_at, self.lifted.get(self._ordered)
            result |= {
                "dwell_s": self.station.dwell_s,
                "tote_released_at_s": None if released_at is None else round(released_at, 2),
                "tote_travel_m": round(found["tote_travel"], 3),
                "lifted_at_s": None if lifted_at is None else round(lifted_at, 2),
                "lifted_before_release": lifted_at is not None and (released_at is None or lifted_at < released_at),
            }
        return result
