"""fridge: scripted controllers. The reference stands for a person who can see and read: it takes from the simulator
where the cooler, the cart and each unit stand and which lane carries which label, which no model is given, and
judges clearances on a copy of the cell (reach.py). It acts through the general interface's tools only, so it proves
that those tools are enough for the jobs. The right arm opens the door by its handle and holds it; the left arm
takes the units from the crate, front first, and stands them in the lane, back first. For each shelf the lift goes
to a height from which the left arm reaches both the crate and the lane, before the door is opened. `idle` ends the
job at once and must fail."""

import math

import numpy as np

from ternfield.agent import AgentSession
from ternfield.general import dual_env, dual_model, robot

from . import layout as L
from . import places as P
from . import reach as R
from .catalogue import CARTON, kind_of
from .scene import DOOR_JOINT
from .tasks import HOLD_S

MESSAGE = "Nothing done."
DONE = "Done."
LEFT, RIGHT = dual_model.SIDES
SLOW, STEADY, FAST = 0.12, 0.35, 0.8
OPEN_TO = math.radians(92.0)  # the door is pulled open to here
HELD_SHORT = math.radians(2.0)  # the pull ends up to this much short of it: plans count on the door standing there
ARC_STEP = math.radians(6.0)  # the door is pulled open in straight pieces this long
# The hand's direction on the handle, off square to the door: from the right while the door is shut, and along the
# open door's face from its free edge, where the right arm stands, so that the arm does not have to lie on the door.
SKEW_SHUT, SKEW_OPEN = math.radians(30.0), math.radians(-30.0)
HANDLE_BACK = 0.10  # m before the handle the open hand goes in from and backs out to
HANDLE_ENDS = 0.08  # m kept from the ends of the bar
HANDLE_UPS = (0.0, 0.15, -0.15, 0.30, -0.30)  # m above the shoulder the hand may take the bar, tried in turn
BACK_PIECES = 5  # the empty hand goes back around the shut door in so many straight pieces
SHUT_S = 4.0  # s waited for the door to shut once let go
GRIP_N = 60.0
OPEN_MM = robot.STROKE_MM
SQUEEZE_MM = 8.0  # the fingers are commanded this much narrower than what they take
LOOSE_MM = 14.0  # and opened this much wider to let it go
GRASP_LOW = 0.085  # m above a unit's foot the pads take it at the lowest: the wrist clears the crate's front wall
GRASP_OVER = 0.02  # m above a unit's middle it is taken: it hangs between the pads, the hand is over the crate's walls
CARRY_UP = 0.13  # m a unit is raised out of the crate, over its walls; the open hand comes down on it from there
ENTRY_UP = 0.02  # m a unit's foot is above the shelf on its way in, over the wire at the front
SET_DOWN = 0.003  # m above the shelf the foot is brought in the plan, clear of the shelf
PRESS = 0.005  # m further down the hand then goes, so that a unit that hangs askew in the pads comes to stand flat
PLAN_TRIES = 30  # ways with a unit to the shelf that are tried before a place counts as out of reach
ENTRY_OUT = 0.14  # m before a shelf's front edge the hand goes in from
SLOT_GAP = 0.008  # m between units in a lane
FACED = 0.02  # m the front unit stands behind the shelf's front edge
SKEWS = (0.0, math.radians(20.0), math.radians(-20.0))  # ways the hand may be turned on a unit, off the row's line
# Shapes the left arm is drawn into to turn about its base joint past the cooler's near corner, tried in turn: the
# hand's distance from the shoulder's axis (m), its height above the shoulder (m), and the tool's direction off the
# line from the axis to the hand (degrees). Found by mapping which level poses of the hand are clear all the way
# around (docs/families/fridge.md, "Reference").
TUCKS = tuple(
    (reach, height, math.radians(off))
    for off in (40.0, 60.0, 20.0)
    for reach in (0.30, 0.35)
    for height in (0.0, 0.2, -0.3, 0.3, 0.1, -0.1, -0.2, 0.4)
)
SINGULAR = 0.08  # sine of the elbow's or the wrist's angle below which pose targets are not sent
JOINT_PIECE = 0.5  # rad: a joint move is sent as poses this near, so each has one nearest solution
# The lift heights tried for each shelf, lowest shelf first: found by scanning where the left arm reaches the whole
# lane and the whole crate (docs/families/fridge.md, "Reference").
SHELF_LIFTS = ((0.1, 0.0, 0.2), (0.3, 0.1, 0.4), (0.5, 0.4, 0.6), (0.6, 0.7, 0.5))


class Failed(RuntimeError):
    """A tool call did not do what the reference needs, or it sees no way; it ends the job."""


def _list(values) -> list[float]:
    return [round(float(v), 5) for v in values]


def _yaw(pose: np.ndarray) -> float:
    return math.atan2(pose[1, 2], pose[0, 2])


def _turned(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _raised(pose: np.ndarray, up: float = 0.0, back: float = 0.0) -> np.ndarray:
    """The pose moved up and back along the tool's own axis."""
    moved = pose.copy()
    moved[:3, 3] += (0.0, 0.0, up) - back * pose[:3, 2]
    return moved


def _around(pose: np.ndarray) -> float:
    """The direction of the pose's place seen from the left shoulder's axis."""
    return math.atan2(*(pose[:2, 3] - dual_model.mount(LEFT, 0.0)[:2])[::-1])


def tuck_pose(lift: float, around: float, tuck: tuple) -> np.ndarray:
    """The level pose of the left hand drawn in to `tuck`, in the direction `around` from the shoulder's axis."""
    reach, height, off = tuck
    shoulder = dual_model.mount(LEFT, lift) + (0.0, 0.0, dual_model.ARM.d[0])
    return R.tool(shoulder + (reach * math.cos(around), reach * math.sin(around), height), around + off)


def _end(steps: list) -> np.ndarray:
    """The joint angles at the end of steps that `swings` gave."""
    kind, moves = steps[-1]
    return moves[-1][-1] if kind == "line" else moves[-1]


def _grasp_up(kind) -> float:
    return max(GRASP_LOW, kind.height / 2 + GRASP_OVER)


def slots(product: str, count: int) -> list[float]:
    """Where along a lane so many units stand, the back one first: a row faced up to the front of the shelf."""
    width = kind_of(product).width
    front = L.SHELF_X[0] + FACED + width / 2
    return [front + k * (width + SLOT_GAP) for k in range(count - 1, -1, -1)]


class Operator:
    def __init__(self, session: AgentSession, think_s: float):
        self.session, self.think_s = session, think_s
        self.sim, self.cooler = session.sim, session.scene.extra
        self.reach = R.Reach(session.sim)
        self.door_thought_open = False  # plans are made for the door open before it is
        self.pushed = ()  # units in the lane that give way: the row a unit is pushed against
        self.tucks = list(TUCKS)  # those that gave a way last are tried first: one unit's way is much like the next's
        self.fold_out = False  # whether a swing may end in a joint move: only once no lift gave a way without
        state = self.call("get_state", {})
        self.lift = float(state["lift_m"])
        self.joints = {side: np.array(state[side]["joints"]) for side in dual_model.SIDES}

    def call(self, name: str, args: dict, accept: tuple = ("ok",)) -> dict:
        self.session.think(self.think_s)
        result = self.session.call(name, args)
        if result.get("status") not in accept or result.get("episode_over") and name != "finish":
            raise Failed(f"{name}: {result.get('status')} {result.get('reason', '')}")
        return result

    # -- seeing (the simulator stands for the person's eyes) --------------------

    def look(self) -> None:
        self.reach.look()
        if self.door_thought_open:
            self.reach.imagine(DOOR_JOINT, OPEN_TO - HELD_SHORT)
        for name in self.pushed:
            self.reach.away(name)

    def new_units(self, product: str) -> list:
        """The units of a product in the crate, in the order they can be taken: row by row, the front one first."""
        cart = self.cooler.cart
        found = [unit for unit in self.cooler.units if unit.lane is None and unit.product == product]
        at = {unit.name: cart.to_local(P.pose(self.sim, unit.name)[0]) for unit in found}
        return sorted(found, key=lambda unit: (L.row_of(at[unit.name][0]), at[unit.name][1]))

    def lanes_in_order(self) -> list:
        """The lanes to fill in an order in which every unit can be taken when its turn comes: a lane whose unit
        stands in the crate behind another lane's waits for that one; of those that need not wait, the lowest shelf
        first."""
        cart, units = self.cooler.cart, [unit for unit in self.cooler.units if unit.lane is None]
        at = {unit.name: cart.to_local(P.pose(self.sim, unit.name)[0]) for unit in units}

        def waits(want, others) -> bool:
            mine = [at[unit.name] for unit in units if unit.product == want.product]
            ahead = [at[unit.name] for unit in units if unit.product in {other.product for other in others}]
            return any(L.row_of(a[0]) == L.row_of(m[0]) and a[1] < m[1] for a in ahead for m in mine)

        left, order = sorted(self.cooler.wants, key=lambda want: want.shelf), []
        while left:
            free = [want for want in left if not waits(want, [other for other in left if other is not want])]
            order.append((free or left)[0])
            left.remove(order[-1])
        return order

    def grasp_pose(self, unit, skew: float) -> np.ndarray:
        """The tool pose that takes a unit in the crate, the hand level and pointing to the crate's back."""
        position, rotation = P.pose(self.sim, unit.name)
        kind, cart = kind_of(unit.product), self.cooler.cart
        yaw = cart.yaw + math.pi / 2 + skew
        if kind.name == CARTON:  # the pads go on two of its faces
            face = math.atan2(rotation[1, 0], rotation[0, 0])
            yaw = face + round((yaw - face) / (math.pi / 2)) * (math.pi / 2)
        height = position[2] - kind.height / 2 + _grasp_up(kind)
        return R.tool((position[0], position[1], height), yaw)

    def slot_pose(self, want, x: float, up: float) -> np.ndarray:
        at = self.cooler.cabinet.to_world(
            (x, L.lane_y(want.lane), L.SHELF_Z[want.shelf] + _grasp_up(kind_of(want.product)) + up)
        )
        return R.tool(at, self.cooler.cabinet.yaw)

    def handle_pose(self, lift: float, angle: float, up: float) -> np.ndarray:
        """The right hand on the handle with the door open by `angle`, `up` above the shoulder's height."""
        shoulder = dual_model.mount(RIGHT, lift)[2] + dual_model.ARM.d[0]
        height = min(max(shoulder + up, L.HANDLE_Z[0] + HANDLE_ENDS), L.HANDLE_Z[1] - HANDLE_ENDS)
        at = self.cooler.cabinet.to_world(L.door_point(angle, L.HANDLE_Y, L.HANDLE_OUT, height))
        return R.tool(
            at, self.cooler.cabinet.yaw + angle + SKEW_SHUT + (SKEW_OPEN - SKEW_SHUT) * min(1.0, angle / (math.pi / 2))
        )

    # -- planning (on the copy of the cell) --------------------------------------

    def lines(self, lift: float, side: str, start, poses, others: dict, ignore: tuple) -> list | None:
        """Straight moves through the poses, one after the other, or None."""
        ways = []
        for pose in poses:
            way = self.reach.line(lift, side, start, pose, others, ignore)
            if way is None:
                return None
            ways.append(way)
            start = way[-1]
        return ways

    def plan_door(self, lift: float) -> dict | None:
        """The right arm's way to the handle and around with the door, from where it is now."""
        ignore, others = ((RIGHT, "door"),), {LEFT: self.joints[LEFT]}
        angles = np.linspace(0.0, OPEN_TO, round(OPEN_TO / ARC_STEP) + 1)
        for up in HANDLE_UPS:
            before = _raised(self.handle_pose(lift, 0.0, up), back=HANDLE_BACK)
            for first in R.solutions(RIGHT, lift, before):
                ways, at = [], first
                for angle in angles:
                    self.reach.look()
                    self.reach.imagine(DOOR_JOINT, angle)
                    way = self.reach.line(lift, RIGHT, at, self.handle_pose(lift, angle, up), others, ignore)
                    if way is None:
                        break
                    ways.append(way)
                    at = way[-1]
                else:
                    self.reach.look()
                    stops = self.reach.fold_to(
                        lift, RIGHT, self.joints[RIGHT], first, others, (), self.can_fold(RIGHT, lift)
                    )
                    if stops is not None:
                        turns = stops[-1] - first
                        ways = [[q + turns for q in way] for way in ways]
                        return {"before": stops, "reach": ways[:1], "pull": ways[1:], "held": ways[-1][-1], "up": up}
        return None

    def swings(self, lift: float, start, goal: np.ndarray, others: dict, ignore: tuple):
        """Ways for the left hand from the joint angles `start` around the shoulder to the pose `goal`, the tool
        level throughout: drawn in to a tuck, the base joint alone turned to the goal's side, and out again. Each
        is a list of steps, ("line", ways) or ("fold", stops)."""
        here, there, can = _around(R.forward(LEFT, lift, start)), _around(goal), self.can_fold(LEFT, lift)
        for tuck in list(self.tucks):
            drawn = self.by_corner(lift, start, tuck_pose(lift, here, tuck), True, others, ignore)
            if drawn is None:
                continue
            turned = drawn[-1][-1] + (_turned(there - here), 0.0, 0.0, 0.0, 0.0, 0.0)
            if not R.ARM.within_limits(turned) or (can and not can(drawn[-1][-1], turned)):
                continue
            if not self.reach.joint_way(lift, LEFT, drawn[-1][-1], turned, others, ignore):
                continue
            out = self.by_corner(lift, turned, goal, False, others, ignore)
            if out is not None:
                self.tucks.remove(tuck)
                self.tucks.insert(0, tuck)
                yield [("line", drawn), ("fold", [turned]), ("line", out)]
            elif self.fold_out:
                # Near the shoulder the arm is folded so far at the goal that no straight line gets there past its
                # own hand: a joint move from the tuck to a way of folding the arm at the goal may.
                for folded in sorted(R.solutions(LEFT, lift, goal), key=lambda q: float(np.max(np.abs(q - turned)))):
                    stops = self.reach.fold_to(lift, LEFT, turned, folded, others, ignore, can)
                    if stops is not None:
                        yield [("line", drawn), ("fold", [turned]), ("fold", stops)]

    def by_corner(self, lift: float, start, goal: np.ndarray, level_first: bool, others: dict, ignore: tuple):
        """Straight moves of the left hand from `start` to `goal`: one, or two by way of a corner. `level_first`:
        level and then up or down, the way out of a crate or a shelf; else up or down and then level, the way in."""
        direct = self.lines(lift, LEFT, start, (goal,), others, ignore)
        if direct is not None:
            return direct
        here, corner = R.forward(LEFT, lift, start), goal.copy()
        if level_first:
            corner[2, 3] = here[2, 3]
        else:
            corner[:3, :3], corner[:2, 3] = here[:3, :3], here[:2, 3]
        return self.lines(lift, LEFT, start, (corner, goal), others, ignore)

    def plan_unit(self, lift: float, left, right, unit, want, x: float) -> dict | None:
        """The left arm's way from `left` to a unit in the crate, with it into its place in the lane, and back out
        to before the shelf; the right arm stands at `right`."""
        others, ignore = {RIGHT: right}, ((RIGHT, "door"), (LEFT, unit.name))
        entry = self.slot_pose(want, L.SHELF_X[0] - ENTRY_OUT, ENTRY_UP)
        inside = self.slot_pose(want, x, ENTRY_UP), self.slot_pose(want, x, SET_DOWN)
        down = (self.slot_pose(want, x, SET_DOWN - PRESS),)
        # The press may end against the shelf with the tool a little off level, and the line out of the lane passes
        # the wrist's singularity, which only a level tool gets through: back to a pose the arm arrives at first.
        out = (inside[1], _raised(entry, SET_DOWN - ENTRY_UP))
        tries = 0
        for skew in SKEWS:
            grasp = self.grasp_pose(unit, skew)
            over = _raised(grasp, CARRY_UP)
            for reach, at in self._ways_over(lift, left, over, others, ignore):
                took = self.lines(lift, LEFT, at, (grasp, over), others, ignore)
                if took is None:
                    continue
                self.reach.hold(LEFT, unit.name, lift, took[0][-1])
                for carry in self.swings(lift, took[-1][-1], entry, others, ignore):
                    tries += 1
                    if tries > PLAN_TRIES:
                        return None
                    stood = self.lines(lift, LEFT, _end(carry), inside, others, ignore)
                    if stood is None:
                        continue
                    self.reach.let_go()
                    pressed = self.lines(lift, LEFT, stood[-1][-1], down, others, ignore)
                    away = pressed and self.lines(lift, LEFT, pressed[-1][-1], out, others, ignore)
                    if away:
                        steps = {"reach": reach, "take": took[:1], "raise": took[1:], "carry": carry}
                        return steps | {"in": stood[:1], "lower": [*stood[1:], *pressed], "leave": away}
                    self.reach.hold(LEFT, unit.name, lift, stood[-1][-1])
        return None

    def _ways_over(self, lift: float, left, over: np.ndarray, others: dict, ignore: tuple):
        """Ways for the empty left hand to the pose over a unit in the crate, as (steps, joint angles there): around
        the shoulder with the tool level, or any way of folding the arm that a joint move gets to. Each leaves the
        copy of the cell as it is seen."""
        self.look()
        for steps in self.swings(lift, left, over, others, ignore):
            yield steps, _end(steps)
            self.look()
        for folded in sorted(R.solutions(LEFT, lift, over), key=lambda q: float(np.max(np.abs(q - left)))):
            self.look()
            stops = self.reach.fold_to(lift, LEFT, left, folded, others, ignore, self.can_fold(LEFT, lift))
            if stops is not None:
                yield [("fold", stops)], stops[-1]

    # -- acting (tools only) ----------------------------------------------------

    def _moved(self, side: str, result: dict) -> None:
        self.joints[side] = np.array(result["joints"])

    def straight(self, side: str, ways: list, speed: float, held: bool = False) -> None:
        """Run straight moves that `lines` planned. `held`: the hand holds something that holds it back, the door on
        its spring; a move that comes to rest a little short of a target against it goes on to the next."""
        poses = [R.forward(side, self.lift, way[-1]) for way in ways]
        points = [
            {"position": _list(p[:3, 3]), "rotation_vector": _list(robot.rotation_vector(p[:3, :3]))} for p in poses
        ]
        self._send(side, "move_pose", points, {"path": "linear"}, speed, held)

    def fold(self, side: str, stops: list, speed: float = FAST) -> None:
        """Joint moves through joint angles, as `Reach.fold` planned them, told as poses."""
        at, poses = self.joints[side], []
        for stop in stops:
            poses += [R.forward(side, self.lift, q) for q in self._pieces(side, self.lift, at, stop)]
            at = stop
        points = [
            {"position": _list(p[:3, 3]), "rotation_vector": _list(robot.rotation_vector(p[:3, :3]))} for p in poses
        ]
        self._send(side, "move_pose", points, {"path": "joint"}, speed)

    def steps(self, side: str, steps: list, speed: float) -> None:
        for kind, moves in steps:
            (self.straight if kind == "line" else self.fold)(side, moves, speed)

    def _pieces(self, side: str, lift: float, start: np.ndarray, goal: np.ndarray) -> list[np.ndarray] | None:
        """Joint angles along a joint move from `start` to `goal` such that a joint move to a pose, which takes the
        solution nearest to where the arm is, takes each of them in turn: near each other, and none where the elbow
        is straight or the wrist in line, where two solutions meet. None when the move cannot be told this way: it
        crosses from one way of folding the arm to another."""
        places, at, share = [], start, 0.0
        while share < 1.0:
            step = min(1.0 - share, JOINT_PIECE / max(float(np.max(np.abs(goal - start))), 1e-9))
            while True:
                q = start + (share + step) * (goal - start)
                found = R.ARM.nearest_solution(R.local(side, lift, R.forward(side, lift, q)), at)
                told = found is not None and float(np.max(np.abs(found - q))) < 1e-3
                if told and min(abs(math.sin(q[2])), abs(math.sin(q[4]))) > SINGULAR:
                    break
                if step < 1e-3:
                    return None
                step /= 2.0
            places.append(q)
            at, share = q, share + step
        return places

    def can_fold(self, side: str, lift: float):
        """For `Reach.fold`: whether a joint move can be told as poses."""
        return lambda start, stop: self._pieces(side, lift, start, stop) is not None

    def _send(self, side: str, name: str, points: list, more: dict, speed: float, held: bool = False) -> None:
        most, sent = 8, 0  # targets in one call
        while sent < len(points):
            args = {"arm": side, "waypoints": points[sent : sent + most], **more, "speed": speed}
            result = self.call(name, args, ("ok", "blocked") if held else ("ok",))
            self._moved(side, result)
            sent += len(args["waypoints"]) if result["status"] == "ok" else result["waypoints_completed"] + 1

    def grip(self, side: str, opening_mm: float, force_n: float = GRIP_N) -> None:
        self.call("set_gripper", {"arm": side, "opening_mm": round(opening_mm, 1), "force_n": force_n})

    def lift_to(self, height: float) -> None:
        if abs(height - self.lift) > 1e-3:
            self.lift = float(self.call("move_lift", {"height_m": height})["lift_m"])

    def home(self, side: str, ignore: tuple = ()) -> None:
        """Back to where the arm stood at the start: folded there, or drawn in straight to a tuck first. `ignore` as
        for `Reach.touching`."""
        self.reach.look()
        others = {other: q for other, q in self.joints.items() if other != side}
        start, home, can = self.joints[side], dual_env.HOME_ARM[side], self.can_fold(side, self.lift)
        stops = self.reach.fold_to(self.lift, side, start, home, others, ignore, can)
        if stops is not None:
            return self.fold(side, stops)
        here = _around(R.forward(side, self.lift, start))
        for tuck in TUCKS if side == LEFT else ():
            drawn = self.reach.line(self.lift, side, start, tuck_pose(self.lift, here, tuck), others, ignore)
            stops = drawn and self.reach.fold_to(self.lift, side, drawn[-1], home, others, ignore, can)
            if stops:
                self.straight(side, [drawn], STEADY)
                return self.fold(side, stops)
        raise Failed(f"no way home for the {side} arm")

    def leave(self) -> None:
        """Giving up: nothing stays in a hand, and the left arm goes out of the door's way if it can, so that the
        door shuts by itself."""
        self.session.call("set_gripper", {"arm": LEFT, "opening_mm": OPEN_MM})
        try:
            self.home(LEFT, ((RIGHT, "door"),))
        except Failed:
            pass
        self.session.call("set_gripper", {"arm": RIGHT, "opening_mm": OPEN_MM})
        self.session.call("wait", {"seconds": SHUT_S})

    def take_handle(self, plan: dict) -> None:
        self.handle_up = plan["up"]
        self.grip(RIGHT, OPEN_MM)
        self.fold(RIGHT, plan["before"])
        self.straight(RIGHT, plan["reach"], STEADY)
        # The bar does not give: fingers closing on it at the gripping force strike it with more than the robot's force
        # limit for a few milliseconds. They close gently and are tightened once they are on it.
        self.grip(RIGHT, 0.0, robot.FORCE_N[0])
        self.grip(RIGHT, 0.0)

    def open_door(self, plan: dict) -> None:
        self.take_handle(plan)
        self.straight(RIGHT, plan["pull"], STEADY, held=True)

    def let_door_go(self) -> None:
        """Open the hand, back away from the handle, wait until the door has shut, and take the arm home: straight
        there, or back around the way the handle went."""
        self.grip(RIGHT, OPEN_MM)
        self.reach.look()
        others, ignore = {LEFT: self.joints[LEFT]}, ((RIGHT, "door"),)
        back = _raised(R.forward(RIGHT, self.lift, self.joints[RIGHT]), back=HANDLE_BACK)
        ways = self.lines(self.lift, RIGHT, self.joints[RIGHT], (back,), others, ignore)
        if ways is None:
            raise Failed("no way back from the handle")
        self.straight(RIGHT, ways, STEADY)
        self.call("wait", {"seconds": SHUT_S})
        self.reach.look()
        start, home, can = self.joints[RIGHT], dual_env.HOME_ARM[RIGHT], self.can_fold(RIGHT, self.lift)
        if self.reach.fold(self.lift, RIGHT, start, home, others, (), can) is None:
            angles = np.linspace(OPEN_TO, 0.0, BACK_PIECES + 1)[1:]
            around = [_raised(self.handle_pose(self.lift, angle, self.handle_up), back=HANDLE_BACK) for angle in angles]
            ways = self.lines(self.lift, RIGHT, self.joints[RIGHT], around, others, ())
            if ways is None:
                raise Failed("no way back around the door")
            self.straight(RIGHT, ways, FAST)
        self.home(RIGHT)

    def stock(self, plan: dict, unit, pushing: bool) -> None:
        width_mm = kind_of(unit.product).width * 1000.0
        self.grip(LEFT, OPEN_MM)
        self.steps(LEFT, plan["reach"], FAST)
        self.straight(LEFT, plan["take"], STEADY)
        self.grip(LEFT, width_mm - SQUEEZE_MM)
        self.straight(LEFT, plan["raise"], SLOW)
        self.steps(LEFT, plan["carry"], STEADY)
        self.straight(LEFT, plan["in"], SLOW if pushing else STEADY, held=pushing)
        self.straight(LEFT, plan["lower"], SLOW, held=True)  # the unit may come to stand before the hand is down
        self.grip(LEFT, min(OPEN_MM, width_mm + LOOSE_MM))
        self.straight(LEFT, plan["leave"], STEADY)

    def row_front(self, stood: list) -> float:
        """How far into the lane the front face of the row of units stood so far is, as it stands now."""
        cabinet = self.cooler.cabinet
        at = [cabinet.to_local(P.pose(self.sim, unit.name)[0])[0] for unit in stood]
        return min(at) - kind_of(stood[0].product).width / 2

    def within_reach(self, lift: float, right, want, x: float) -> bool:
        """Whether the left hand has a clear place at all where it lets a unit go so deep in the lane."""
        pose, ignore = self.slot_pose(want, x, SET_DOWN), ((RIGHT, "door"),)
        folds = R.solutions(LEFT, lift, pose)
        return any(self.reach.touching(lift, {RIGHT: right, LEFT: fold}, ignore) is None for fold in folds)

    def plan_lane(self, want, unit, places: list) -> tuple:
        """The lift height to work the lane from, the way to open the door there, how deep in the lane the hand
        gets, and the way of the first unit to that place."""
        for self.fold_out in (False, True):  # the joint move only when no lift has a way without it
            for lift in SHELF_LIFTS[want.shelf]:
                door = self.plan_door(lift)
                if door is None:
                    continue
                self.look()
                for deep in [x for x in places if self.within_reach(lift, door["held"], want, x)]:
                    first = self.plan_unit(lift, self.joints[LEFT], door["held"], unit, want, deep)
                    if first:
                        return lift, door, deep, first
        raise Failed("no way to the lane")

    def plan_next(self, lift: float, waiting: list, want, x: float) -> tuple | None:
        """The first of the units that wait in the crate with which the left hand has a way to the lane, and that
        way. A unit at the back of its row can be out of reach behind the next row's carton until that is gone."""
        for unit in waiting:
            plan = self.plan_unit(lift, self.joints[LEFT], self.joints[RIGHT], unit, want, x)
            if plan is not None:
                return unit, plan
        return None

    def restock(self, want) -> None:
        """Fill one lane: lift to the shelf's height, open the door, stand the units in, let the door shut. A unit
        whose place is deeper in the lane than the hand gets is stood as deep as it gets, and the one that follows
        pushes the row back with it, as a clerk fills a lane."""
        unit, *waiting = self.new_units(want.product)[: want.count]
        places, width = slots(want.product, want.count), kind_of(want.product).width
        self.door_thought_open = True
        lift, door, deep, plan = self.plan_lane(want, unit, places)
        self.lift_to(lift)
        self.open_door(door)
        self.door_thought_open = False
        stood = []
        for k, x in enumerate(places):
            pushing = k > 0 and x >= deep
            self.pushed = tuple(one.name for one in stood) if pushing else ()
            if k > 0:
                x = deep if pushing else min(x, self.row_front(stood) - width / 2 - SLOT_GAP)
                found = self.plan_next(lift, waiting, want, x)
                if found is None:
                    raise Failed(f"no way to stand {waiting[0].name} in the lane")
                unit, plan = found
                waiting.remove(unit)
            self.stock(plan, unit, pushing)
            stood.append(unit)
            self.home(LEFT, ((RIGHT, "door"),))  # every unit goes the way of the first: fewer ways to fail
        self.pushed = ()
        self.let_door_go()

    def open_and_hold(self) -> None:
        door = self.plan_door(self.lift)
        if door is None:
            raise Failed("no way to the handle")
        self.open_door(door)
        self.call("wait", {"seconds": HOLD_S + 1.0})
        self.let_door_go()


def run_reference(session: AgentSession, think_s: float = 0.0) -> None:
    message = DONE
    operator = Operator(session, think_s)
    try:
        if session.scene.extra.hold:
            operator.open_and_hold()
        for want in operator.lanes_in_order():
            operator.restock(want)
    except Failed as failed:
        message = f"Gave up: {failed}"
        operator.leave()
    session.call("finish", {"message": message})


def run_idle(session: AgentSession, think_s: float = 0.0) -> None:
    session.think(think_s)
    session.call("finish", {"message": MESSAGE})


CONTROLLERS = {"reference": run_reference, "idle": run_idle}
