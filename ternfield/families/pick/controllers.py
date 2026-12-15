"""pick: scripted controllers. The reference stands for a person who can see and read: it takes from the simulator
which package is which and where each lies, which no model is given, and then acts through the general
interface's tools only, so it proves that those tools are enough for the jobs. It never reads the simulator for
anything a tool result gives. `idle` ends the job at once and must fail. `naive` picks the right packages and
lets each go over the middle of the carton without looking where the others lie: enough for a roomy carton, not
for the small one of `pick_pack`."""

import math

import numpy as np

from ternfield.agent import AgentSession
from ternfield.general import robot
from ternfield.general.tools import MAX_WAIT_S

from . import arm, arrange, grasp, packing
from . import belt as B
from . import layout as L
from . import places as P
from .catalogue import PRODUCTS
from .reach import Reach
from .shapes import surface_points
from .tasks import DWELL_TASKS, STREAM_TASKS

MESSAGE = "Nothing done."
STEADY, FAST = 0.4, 0.9
SQUEEZE_MM = 8.0  # the fingers are commanded this much narrower than the package
GRIP_N = 60.0
LOOK_S = 0.5  # s between the two looks the belt's speed is taken from
REACH_S = 5.0  # s from the second look to the grip, at least: the package is met where it will be by then
MEET_X = 0.0  # m: a package that is further up the belt is waited for here
WAIT_ABOVE_BELT = 0.20  # m: the tool waits this high, over the tallest package that rides on the belt
PLUNGE_SPEED = 0.5
PLUNGE_START_S = 0.18  # s a plunge takes beyond its length times PLUNGE_S_PER_M (measured)
PLUNGE_S_PER_M = 3.75  # s per metre of a straight move down at PLUNGE_SPEED (measured)
UNWIND = 2.0  # rad the last joint turns in one move when the arm goes back to its start: less than half a turn, so the way round is certain
REST_S, REST_TRIES = 0.5, 12  # a package let go is waited for until it lies still
NAIVE_ABOVE_RIM = 0.010  # m between the carton's rim and the underside of a package the naive controller lets go


class Failed(RuntimeError):
    """A tool call did not do what the reference needs; it ends the job."""


def _list(values) -> list[float]:
    return [round(float(v), 5) for v in values]


class Operator:
    def __init__(self, session: AgentSession, think_s: float):
        self.session, self.think_s = session, think_s
        self.sim, self.station = session.sim, session.scene.extra
        self.now = 0.0  # the cell time the last tool result gave
        self.reach = Reach(session.sim)

    def call(self, name: str, args: dict) -> dict:
        self.session.think(self.think_s)
        result = self.session.call(name, args)
        self.now = result.get("time_s", self.now)
        if result.get("status") != "ok" or result.get("episode_over") and name != "finish":
            raise Failed(f"{name}: {result.get('status')} {result.get('reason', '')}")
        return result

    # -- seeing (the simulator stands for the person's eyes) --------------------

    def solid(self, package) -> tuple:
        """A package as it lies now: product, position and rotation in the world."""
        return (PRODUCTS[package.code], *P.pose(self.sim, package.name))

    def where(self, package) -> str:
        return P.where(self.sim, self.station, package)

    # -- acting (tools only) ----------------------------------------------------

    def move(self, position, rotation, path: str = "linear", speed: float = STEADY) -> None:
        """Take the tool centre point to a place given in the world, turned as `rotation`."""
        position, vector = np.asarray(position) - L.BASE, robot.rotation_vector(rotation)
        self.call("move_pose", {"position": _list(position), "rotation_vector": _list(vector), "path": path, "speed": speed})

    def grip(self, opening_mm: float, force_n: float = GRIP_N) -> dict:
        return self.call("set_gripper", {"opening_mm": round(opening_mm, 1), "force_n": force_n})

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The joint angles and the tool's place and rotation in the world, as the robot reports them."""
        state = self.call("get_state", {})
        tcp = state["tcp"]
        return np.array(state["joints"]), np.array(tcp["position"]) + L.BASE, robot.rotation_matrix(np.array(tcp["rotation_vector"]))

    def way_down(self, joints, low, rotation, package) -> bool:
        """Whether the arm, now at `joints`, can go over a place at the carrying height and straight down to it
        clear of the containers' walls and of the packages other than the one it is about, folded as usual."""
        over = self.reach.joints([low[0], low[1], L.CARRY_Z], rotation, joints)
        down = None if over is None else self.reach.joints(low, rotation, over)
        return down is not None and arm.usual(over) and arm.usual(down) and self.reach.clear(down, package.name)

    def ready(self) -> None:
        """Go back to where the arm stood when the job was given, the last joint unwound: from there every
        ordered package in the tote can be reached."""
        joints, _, _ = self.state()
        turns = math.ceil(abs(joints[5] - L.START_ARM[5]) / UNWIND)
        for k in range(turns - 1, -1, -1):
            pose = robot.forward([*L.START_ARM[:5], L.START_ARM[5] + k / max(turns, 1) * (joints[5] - L.START_ARM[5])])
            self.move(pose[:3, 3] + L.BASE, pose[:3, :3], "joint", FAST)

    def way_to(self, package, walls):
        """A grip on the package that fits and that the arm can go down to, with the tool's rotation, or None."""
        others = [self.solid(other) for other in self.station.packages if other is not package]
        joints, _, _ = self.state()
        fitting = grasp.free_grips(*self.solid(package), others, walls)
        return next((found for found in fitting if self.way_down(joints, found[0].position, found[1], package)), None)

    def take(self, package, found) -> float:
        """Grip a package from above, at a grip `way_to` found, and lift it to the carrying height. Returns its
        width between the pads."""
        grip, turned = found
        above = [grip.position[0], grip.position[1], L.CARRY_Z]
        self.grip(grasp.opening(grip) * 1000.0)
        self.move(above, turned, "joint", FAST)
        self.move(grip.position, turned, "linear", STEADY)
        if not self.grip(grip.width * 1000.0 - SQUEEZE_MM)["object_detected"]:
            raise Failed("nothing between the fingers")
        self.move(above, turned, "linear", STEADY)
        return grip.width

    def put_in_carton(self, package, width: float) -> None:
        """Set the held package down in the order carton and wait until it lies still. A package may turn between
        the fingers on the way there, so the place is chosen again once the arm stands over the carton."""
        for speed in (FAST, STEADY):
            joints, in_hand = self.in_hand(package)
            inside = [self.solid(other) for other in self.station.packages if other is not package and self.where(other) == P.CARTON]
            found = packing.place(self.sim, self.station, package, in_hand, width, inside, lambda low, down: self.way_down(joints, low, down, package))
            if found is None:
                raise Failed("no room in the carton")
            low, down = found
            above = [low[0], low[1], L.CARRY_Z]
            self.move(above, down, "joint", speed)
        self.let_go(package, low, down, width + grasp.OPEN_BEYOND)

    def let_go(self, package, low, down, open_to: float) -> None:
        """From the carrying height over `low` go straight down to it, open the fingers, go up again and wait
        until the package lies still."""
        self.move(low, down, "linear", STEADY)
        self.grip(min(robot.STROKE_MM, open_to * 1000.0))
        self.move([low[0], low[1], L.CARRY_Z], down, "linear", STEADY)
        for _ in range(REST_TRIES):
            if P.at_rest(self.sim, package.name):
                return
            self.call("wait", {"seconds": REST_S})
        raise Failed("the package does not come to rest")

    def in_hand(self, package) -> tuple:
        """The joint angles, and the held package's position and rotation in the tool's frame."""
        joints, position, rotation = self.state()
        there, turned = P.pose(self.sim, package.name)
        return joints, (rotation.T @ (there - position), rotation.T @ turned)

    def put_at(self, package, width: float, slot: arrange.Slot, placed: list) -> None:
        """Set the held package down at its slot of the packing plan, either way round."""
        station = self.station
        for speed in (FAST, STEADY):
            joints, (offset, turned) = self.in_hand(package)
            found = None
            for about in (False, True):
                _, there, rotation = arrange.solid(station.carton, L.CARTON_FLOOR_Z, slot, slot.lift, about)
                closing = (rotation @ turned.T)[:2, 0]  # where the fingers' axis points with the package turned so
                down = grasp.tool_rotation(closing / np.linalg.norm(closing))
                low = there - down @ offset
                if grasp.fits(low, down, width + arrange.RELEASE_BEYOND, placed, (station.carton_walls(),)) and self.way_down(joints, low, down, package):
                    found = (low, down)
                    break
            if found is None:
                raise Failed("the planned place cannot be reached")
            low, down = found
            self.move([low[0], low[1], L.CARRY_Z], down, "joint", speed)
        self.let_go(package, low, down, width + arrange.RELEASE_BEYOND)

    def drop_over_carton(self, package) -> None:
        """Hold the package over the middle of the carton, its underside just above the rim, and let it go."""
        station = self.station
        joints, (offset, turned) = self.in_hand(package)
        product = PRODUCTS[package.code]
        for quarter in range(4):
            angle = station.carton.yaw + quarter * math.pi / 2
            down = grasp.tool_rotation((math.cos(angle), math.sin(angle)))
            lowest = float(surface_points(product, down @ offset, down @ turned)[:, 2].min())  # below the tool centre point
            low = np.array([station.carton.x, station.carton.y, station.carton_rim_z + NAIVE_ABOVE_RIM - lowest])
            if self.way_down(joints, low, down, package):
                self.move([low[0], low[1], L.CARRY_Z], down, "joint", FAST)
                self.let_go(package, low, down, robot.STROKE_MM / 1000.0)
                return
        raise Failed("the arm cannot stand over the carton")


def _take_one(op: Operator, wanted: dict[str, int]):
    """Take out of the tote the first package of a product still wanted that has a free grip. Returns the package
    and its width between the pads."""
    station = op.station
    for attempt in ("from here", "from the start"):
        units = [package for package in station.packages if wanted.get(package.code) and op.where(package) == P.TOTE]
        ways = ((package, op.way_to(package, (station.tote_walls(),))) for package in units)
        package, found = next((way for way in ways if way[1] is not None), (None, None))
        if package is not None or attempt == "from the start":
            break
        op.ready()
    if package is None:
        raise Failed("no ordered package can be gripped")
    return package, op.take(package, found)


def _pick_order(op: Operator) -> None:
    """Take the ordered units out of the tote one after another, each time the first that has a free grip."""
    wanted = dict(op.station.ordered)
    while any(wanted.values()):
        package, width = _take_one(op, wanted)
        op.put_in_carton(package, width)
        wanted[package.code] -= 1


def _pick_pack(op: Operator) -> None:
    """Work out an arrangement for the whole order first, then set the units down in its sequence."""
    station = op.station
    units = [code for code, count in station.order for _ in range(count)]
    slots = arrange.plan(units, station.carton, station.carton_walls(), L.CARTON_FLOOR_Z)
    if slots is None:
        raise Failed("no arrangement found")
    placed = []
    for slot in slots:
        package, width = _take_one(op, {slot.code: 1})
        op.put_at(package, width, slot, [op.solid(other) for other in placed])
        placed.append(package)


def _pick_naive(op: Operator) -> None:
    """Take the ordered units one after another and let each go over the middle of the carton."""
    wanted = dict(op.station.ordered)
    while any(wanted.values()):
        package, _ = _take_one(op, wanted)
        op.drop_over_carton(package)
        wanted[package.code] -= 1


def _pick_stream(op: Operator) -> None:
    """Take the ordered package off the moving belt and put it in the carton. The arm waits high over the belt
    where the package will come by, above everything that rides ahead of it, and comes straight down so that the
    open fingers arrive when the package is between them."""
    station = op.station
    package = next(package for package in station.packages if package.code in station.ordered)
    first, at = op.solid(package)[1], op.now
    op.call("wait", {"seconds": LOOK_S})
    product, seen, turned = op.solid(package)
    velocity = (seen - first) / (op.now - at)
    ahead = max(REACH_S * velocity[0], MEET_X - seen[0])  # m the package rides on before it is met
    carried = np.array([ahead, ahead * velocity[1] / velocity[0], 0.0])
    riding = [op.solid(other) for other in station.packages if other is not package]
    others = [(other, place + carried, rotation) for other, place, rotation in riding]
    joints, _, _ = op.state()
    ways = sorted(grasp.free_grips(product, seen + carried, turned, others), key=lambda way: abs(way[0].closing[0]))
    found = next((way for way in ways if op.way_down(joints, way[0].position, way[1], package)), None)
    if found is None:
        raise Failed("no free grip on the package")
    grip, down = found
    over = [grip.position[0], grip.position[1], B.TOP + WAIT_ABOVE_BELT]
    op.grip(grasp.opening(grip) * 1000.0)
    op.move([over[0], over[1], L.CARRY_Z], down, "joint", FAST)  # high, so that the forearm swings in over what rides on the belt
    op.move(over, down, "linear", FAST)
    plunge = PLUNGE_START_S + (over[2] - grip.position[2]) * PLUNGE_S_PER_M
    spare = (seen[0] + ahead - op.solid(package)[1][0]) / velocity[0] - plunge - 2 * op.think_s
    if spare < 0.0:
        raise Failed("the package passed before the gripper was over it")
    while spare >= 0.02:  # one wait is no longer than the tool allows
        op.call("wait", {"seconds": round(min(spare, MAX_WAIT_S), 2)})
        spare -= MAX_WAIT_S
    op.move(grip.position, down, "linear", PLUNGE_SPEED)
    if not op.grip(grip.width * 1000.0 - SQUEEZE_MM)["object_detected"]:
        raise Failed("nothing between the fingers")
    op.move([grip.position[0], grip.position[1], L.CARRY_Z], down, "linear", STEADY)
    op.ready()  # from over the belt the nearest way to the carton would fold the arm the other way round
    op.put_in_carton(package, grip.width)


JOBS = {
    "pick_one": _pick_order,
    "pick_order": _pick_order,
    "pick_pack": _pick_pack,
    **{task: _pick_stream for task in STREAM_TASKS},
    **{task: _pick_order for task in DWELL_TASKS},
}


def _run(session: AgentSession, think_s: float, job) -> None:
    op = Operator(session, think_s)
    try:
        job(op)
        message = "Done."
    except Failed as error:
        message = f"Stopped: {error}"
    if not session.done:
        session.think(think_s)
        session.call("finish", {"message": message})


def run_reference(session: AgentSession, think_s: float = 0.0) -> None:
    _run(session, think_s, JOBS[session.task])


def _no_tote_job(op: Operator) -> None:
    raise Failed("the naive controller only takes packages out of the tote")


def run_naive(session: AgentSession, think_s: float = 0.0) -> None:
    """The negative for `pick_pack`: the right packages, let go without an arrangement."""
    _run(session, think_s, _no_tote_job if session.task in STREAM_TASKS else _pick_naive)


def run_idle(session: AgentSession, think_s: float = 0.0) -> None:
    """The negative: end the job at once."""
    session.think(think_s)
    session.call("finish", {"message": MESSAGE})


CONTROLLERS = {"reference": run_reference, "idle": run_idle, "naive": run_naive}
