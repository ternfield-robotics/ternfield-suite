"""pick: the jobs and what a seed decides: which products are in the tote or on the belt, where and how each
package stands or lies, how the tote and the order carton are shifted and turned, and the order."""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ternfield.tasks import Scene, TaskSpec

from . import arm, arrange, floorplan, grasp
from . import belt as B
from . import layout as L
from .catalogue import CARTON, CODES, PRODUCTS, look_alikes
from .shapes import SIDE, UPRIGHT, resting_height, rotation, turn_z

FAMILY = "pick"
VERSION = 8  # 5: after a protective stop for contact force the arm backs off along the way it came. 6: the three
# modes of the general interface, which has no note any more: the text and the tools every model gets changed.
# 7: payload compensation in the general robot; jobs, scenes and scoring unchanged. 8: the code tool loads the
# parts of numpy that numpy fetches on first use (np.percentile and others raised ModuleNotFoundError before)
ONE = (
    "An order needs one item from the stock tote in front of the robot: {name}. Put it in the order carton on the "
    "robot's right, inside the carton and below its rim so that the carton can be closed. Nothing else may go into "
    "the carton."
)
ORDER = (
    "Pick this order from the stock tote in front of the robot into the order carton on the robot's right:\n{lines}\n"
    "Every item has to end up inside the carton and below its rim, so that the carton can be closed. Nothing else "
    "may go into the carton. Items that are not on the order stay in the tote."
)
STREAM = (
    "Mixed items are coming along the belt on the robot's left, one after another. The belt runs at a steady speed "
    "and does not stop, and items that reach its end fall into the returns bin. One of them is: {name}. Take it off "
    "the belt and put it in the order carton on the robot's right, inside the carton and below its rim. Leave the "
    "other items on the belt."
)
PACK = (
    "Pick this order from the stock tote in front of the robot into the order carton on the robot's right:\n{lines}\n"
    "The carton is a small one, so the items fit below its rim only if they are arranged with care. Every item has "
    "to end up inside the carton and below its rim, so that the carton can be closed. Nothing else may go into the "
    "carton. Items that are not on the order stay in the tote."
)
DWELL = (
    ONE + " The tote stays at the station for {seconds} s from now; then the conveyor moves it on to the next station."
)
STREAM_TASKS = {f"pick_stream_{speed}": speed for speed in B.SPEEDS_MM_S}  # task -> nominal belt speed, mm/s
DWELL_TASKS = {f"pick_dwell_{seconds}": seconds for seconds in (60, 120, 240)}  # task -> s the tote stays
AFTER_DWELL = 180.0  # s of the time limit after the tote has left: an item taken in time may still be put down
# The clock runs while the model thinks, so the time limits leave room for slow replies.
LIMITS = {
    "pick_one": (80, 900.0),
    "pick_order": (250, 2400.0),
    "pick_pack": (250, 2400.0),
    **{task: (150, 900.0) for task in STREAM_TASKS},
    **{task: (80, seconds + AFTER_DWELL) for task, seconds in DWELL_TASKS.items()},
}
TASKS = {
    task: TaskSpec(horizon_s=limit, time_limit_s=limit, tool_budget=calls, hold_s=0.0, family=FAMILY, world_moves=True, version=VERSION)  # fmt: skip
    for task, (calls, limit) in LIMITS.items()
}

# pick_one: five packages that stand apart.
ONE_PACKAGES = 5
APART = 0.060  # m between any two of them, and to the tote's walls
# pick_order: nine packages, close together as stock lies in a tote.
ORDER_PACKAGES = 9
ORDER_LINES, ORDER_UNITS = 3, 4
NEAR = 0.006  # m: the least room between two packages that do not touch, and to the walls
TOUCH = 0.0015  # m between two packages that touch
TOUCHING = 2  # at least so many packages are pushed up against another
LYING = 2  # at least so many lie on their side
ON_SIDE = 0.45  # share of the packages that lie on their side
# pick_pack: an order of boxes that has to be set down side by side in a small carton.
PACK_LINES, PACK_UNITS = (3, 4), (5, 6)  # order lines and units, either number
PACK_OTHERS = (2, 3)  # packages in the tote that are not ordered
PACK_APART = 0.015  # m between any two packages in the tote, and to its walls, at least
PACK_ROWS = (-0.1875, -0.0625, 0.0625, 0.1875)  # the stock stands in four rows across the tote: their middles, from the tote's
ROW_SHIFT, ROW_TURN = 0.004, math.radians(3.0)  # how far a package may be off its row, either way
HEADROOM = 0.005  # m from the top of the tallest ordered unit, standing, up to the carton's rim, at least
OVER = 0.010  # m by which the lowest way to put one ordered unit on another stands above the rim, at least
PACK_FILL = 0.50  # share of the carton's floor that the ordered units cover, at least
GRIP_ROOM = 0.008  # m around the open gripper for a package to count as one that can be gripped (the reference keeps less)
PANEL_UP = math.radians(30.0)  # a lying can or bottle shows a printed panel this near to straight up
SLIDE_FROM = 0.40  # m: a package that is to touch another is slid toward it from this far
MAX_TRIES = 400
PACK_LAYOUTS = 20  # tries to stand a pick_pack stock in the tote before another order is drawn


@dataclass(frozen=True)
class Pose:
    """Where a container stands: the middle of its footprint and its turn about the vertical."""

    x: float
    y: float
    yaw: float

    def to_world(self, u: float, v: float) -> tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * u - s * v, self.y + s * u + c * v


@dataclass(frozen=True)
class Package:
    name: str  # of its body in the model
    code: str
    lie: str  # how it was put down: upright or on its side
    position: tuple[float, float, float]  # of its origin, world
    rotation: tuple[tuple[float, ...], ...]  # 3 x 3


@dataclass(frozen=True)
class Station:
    tote: Pose
    carton: Pose
    packages: tuple[Package, ...]
    order: tuple[tuple[str, int], ...]  # product code, units
    belt: B.Belt | None = None  # the stream jobs: the belt the packages ride on
    dwell_s: float | None = None  # the dwell jobs: station time after which the conveyor takes the tote away
    carton_outer: tuple[float, float, float] = L.CARTON_OUTER  # length, width, height; pick_pack has smaller ones

    @property
    def ordered(self) -> dict[str, int]:
        return dict(self.order)

    def tote_walls(self) -> grasp.Walls:
        return grasp.Walls(self.tote.x, self.tote.y, self.tote.yaw, L.TOTE_INNER, L.TOTE_RIM_Z)

    @property
    def carton_inner(self) -> tuple[float, float]:
        """Half the inside length and width of the order carton."""
        return L.inner(self.carton_outer, L.BOARD)

    @property
    def carton_rim_z(self) -> float:
        return L.TABLE_TOP + self.carton_outer[2]

    def carton_walls(self) -> grasp.Walls:
        return grasp.Walls(self.carton.x, self.carton.y, self.carton.yaw, self.carton_inner, self.carton_rim_z)


@dataclass(frozen=True)
class _Laid:
    """A package laid out in the tote's own frame, whose origin is on the tote's floor."""

    code: str
    lie: str
    x: float
    y: float
    yaw: float
    roll: float

    @cached_property
    def outline(self) -> np.ndarray:
        return floorplan.outline(PRODUCTS[self.code], self.lie, self.x, self.y, self.yaw)

    def solid(self) -> tuple:
        product = PRODUCTS[self.code]
        return product, (self.x, self.y, resting_height(product, self.lie)), rotation(product, self.lie, self.yaw, self.roll)


def _container(rng, middle, shift: float, yaw: float) -> Pose:
    dx, dy = rng.uniform(-shift, shift, 2)
    return Pose(float(middle[0] + dx), float(middle[1] + dy), float(rng.uniform(-yaw, yaw)))


def _roll(rng) -> float:
    """How a can or bottle that lies down is rolled: one of its two printed panels faces up, within PANEL_UP."""
    return float(rng.choice((-1.0, 1.0)) * math.pi / 2 + rng.uniform(-PANEL_UP, PANEL_UP))


def _turned(rng, code: str, lie: str, x: float, y: float) -> _Laid:
    return _Laid(code, lie, float(x), float(y), float(rng.uniform(-math.pi, math.pi)), _roll(rng))


def _clear(new: _Laid, others: list[_Laid], room: float) -> bool:
    """The package is inside the tote and `room` from its walls and from the others."""
    return floorplan.inside(new.outline, L.TOTE_INNER, room) and all(floorplan.apart(new.outline, o.outline, room) for o in others)


def _free_spot(rng, code: str, lie: str, laid: list[_Laid], room: float) -> _Laid | None:
    half = L.TOTE_INNER
    new = _turned(rng, code, lie, rng.uniform(-half[0], half[0]), rng.uniform(-half[1], half[1]))
    return new if _clear(new, laid, room) else None


def _touching_spot(rng, code: str, lie: str, laid: list[_Laid], against: int) -> _Laid | None:
    """Slide the package along its own length toward one of the first `against` packages until the two touch."""
    target = laid[int(rng.integers(against))]
    aim = _turned(rng, code, lie, 0.0, 0.0)
    c, s, off = math.cos(aim.yaw), math.sin(aim.yaw), float(rng.uniform(-0.03, 0.03))
    back, reached = SLIDE_FROM, math.inf
    while back > 0.0 and reached > TOUCH:  # a slide by less than the room that is left cannot overshoot
        new = _Laid(code, lie, target.x - c * back - s * off, target.y - s * back + c * off, aim.yaw, aim.roll)
        reached = floorplan.gap(new.outline, target.outline)
        back -= max(reached - TOUCH / 2, TOUCH / 4)
    if 0.0 < reached <= TOUCH and _clear(new, [other for other in laid if other is not target], NEAR):
        return new
    return None


def _in_world(tote: Pose, item: _Laid) -> tuple:
    product, (u, v, height), turned = item.solid()
    x, y = tote.to_world(u, v)
    return product, (x, y, L.TOTE_FLOOR_Z + height), turn_z(tote.yaw) @ turned


def _can_be_gripped(tote: Pose, laid: list[_Laid], index: int) -> bool:
    """There is a grip from above on the package that the open gripper fits with `GRIP_ROOM` to spare and the
    arm can come down to."""
    walls = (grasp.Walls(tote.x, tote.y, tote.yaw, L.TOTE_INNER, L.TOTE_RIM_Z),)
    others = [_in_world(tote, other) for k, other in enumerate(laid) if k != index]
    fitting = grasp.free_grips(*_in_world(tote, laid[index]), others, walls, GRIP_ROOM)
    return any(arm.reaches(grip.position, turned, others, walls) for grip, turned in fitting)


def _in_tote(tote: Pose, laid: list[_Laid]) -> tuple[Package, ...]:
    packages = []
    for k, item in enumerate(laid):
        _, position, matrix = _in_world(tote, item)
        packages.append(Package(f"package{k}", item.code, item.lie, position, tuple(map(tuple, matrix.tolist()))))
    return tuple(packages)


def _lay(tote: Pose, spot, laid: list[_Laid], must_grip: list[int]) -> bool:
    """Add the package that `spot` proposes to the layout, where it leaves a grip on each package of `must_grip`
    (indices into the layout; the new package has the index after the last)."""
    for _ in range(MAX_TRIES):
        new = spot()
        if new is not None and all(_can_be_gripped(tote, [*laid, new], k) for k in must_grip):
            laid.append(new)
            return True
    return False


def _sample_one(rng, tote: Pose) -> tuple[list[_Laid], tuple[tuple[str, int], ...]]:
    """Five different products standing apart; the ordered one has no look-alike among them."""
    while True:
        codes = [str(c) for c in rng.choice(CODES, size=ONE_PACKAGES, replace=False)]
        ordered = codes[0]
        if set(look_alikes(ordered)) & set(codes):
            continue
        laid: list[_Laid] = []
        if all(_lay(tote, lambda: _free_spot(rng, code, UPRIGHT, laid, APART), laid, [0]) for code in codes):
            return laid, ((ordered, 1),)


def _order_stock(rng) -> tuple[list[str], list[str], tuple[tuple[str, int], ...]]:
    """What is in the tote for pick_order: the ordered units, the other packages, and the order of three lines, one
    of them of two units. One ordered product has a look-alike in the tote, and two more products that are not
    ordered are look-alikes of each other."""
    paired = [code for code in CODES if look_alikes(code)]
    while True:
        first = str(rng.choice(paired))
        lines = [first, *(str(c) for c in rng.choice([c for c in CODES if c != first], size=ORDER_LINES - 1, replace=False))]
        twins = [c for c in look_alikes(first) if c not in lines]
        if not twins:
            continue
        twin = str(rng.choice(twins))
        pairs = [c for c in paired if c not in lines and c != twin and not set(look_alikes(c)) & {*lines, twin}]
        if not pairs:
            continue
        other = str(rng.choice(pairs))
        others = [twin, other, str(rng.choice(look_alikes(other)))]
        spare = [c for c in CODES if c not in lines and c not in others]
        others += [str(c) for c in rng.choice(spare, size=ORDER_PACKAGES - ORDER_UNITS - len(others), replace=False)]
        double = int(rng.integers(ORDER_LINES))
        order = tuple((str(code), 2 if k == double else 1) for k, code in enumerate(rng.permutation(lines)))
        return [code for code, count in order for _ in range(count)], others, order


def _sample_order(rng, tote: Pose) -> tuple[list[_Laid], tuple[tuple[str, int], ...]]:
    """Nine packages as they lie in a tote: some on their side, some pushed up against another. The ordered
    packages go in first and a package that is pushed up against another touches it with its end, and no package
    is laid where it would leave an ordered one without a grip from above that the arm can come down to: every
    ordered package can be gripped as the job starts."""
    units, others, order = _order_stock(rng)
    ordered = list(range(len(units)))
    while True:
        sequence = [*(str(c) for c in rng.permutation(units)), *(str(c) for c in rng.permutation(others))]
        lies = [SIDE if rng.random() < ON_SIDE else UPRIGHT for _ in sequence]
        pushed = set(rng.choice(np.arange(1, len(sequence)), size=int(rng.integers(TOUCHING, TOUCHING + 2)), replace=False).tolist())
        if lies.count(SIDE) < LYING:
            continue
        laid: list[_Laid] = []
        for k, (code, lie) in enumerate(zip(sequence, lies)):
            spot = (lambda: _touching_spot(rng, code, lie, laid, k)) if k in pushed else (lambda: _free_spot(rng, code, lie, laid, NEAR))
            if not _lay(tote, spot, laid, ordered[: k + 1]):
                break
        if len(laid) == len(sequence):
            return laid, order


def _pack_order(rng) -> tuple[tuple[str, int], ...]:
    """Five or six boxes over three or four lines. Only folding cartons are ordered: a can or bottle would have to
    be laid down to end below the rim of a carton this low."""
    boxes = [code for code in CODES if PRODUCTS[code].design.shape == CARTON]
    lines, units = int(rng.integers(PACK_LINES[0], PACK_LINES[1] + 1)), int(rng.integers(PACK_UNITS[0], PACK_UNITS[1] + 1))
    codes = [str(c) for c in rng.choice(boxes, size=lines, replace=False)]
    counts = [1] * lines
    for _ in range(units - lines):
        counts[int(rng.integers(lines))] += 1
    return tuple(zip(codes, counts))


def pack_carton(units: list[str], carton: Pose) -> tuple[float, float, float] | None:
    """The smallest stock carton that takes the units side by side on its floor, as outside length, width and
    height; None when there is none, or when the units cover less than PACK_FILL of its floor. Its height is the
    lower one that the tallest unit stands in below the rim, and it must be too low for any two units on top of
    each other, whichever way they lie."""
    tallest = max(PRODUCTS[code].height for code in units)
    lowest_two = sum(sorted(min(PRODUCTS[code].design.size) for code in units)[:2])
    height = next((h for h in L.PACK_HEIGHTS if tallest + HEADROOM <= h - L.BOARD <= lowest_two - OVER), None)
    if height is None:
        return None
    covered = sum(arrange.footprint(code) for code in units)
    for length, width in L.PACK_CARTONS:
        outer = (length, width, height)
        inner = L.inner(outer, L.BOARD)
        walls = grasp.Walls(carton.x, carton.y, carton.yaw, inner, L.TABLE_TOP + height)
        if arrange.plan(units, carton, walls, L.CARTON_FLOOR_Z) is not None:
            return outer if covered >= PACK_FILL * 4 * inner[0] * inner[1] else None
    return None


def _in_rows(rng, codes: list[str]) -> list[_Laid] | None:
    """Packages standing in four rows across the tote, as stock is put into it: each goes to a row that still has
    room, picked at random, its long side along the row, and the free length of a row is shared out between its
    packages. None when a package finds no row or two come closer than PACK_APART."""
    width = 2 * L.TOTE_INNER[0]
    rows: list[list[str]] = [[] for _ in PACK_ROWS]
    for code in codes:
        fitting = [row for row in rows if sum(floorplan.length_along(PRODUCTS[c], UPRIGHT) + PACK_APART for c in [*row, code]) + PACK_APART <= width]
        if not fitting:
            return None
        fitting[int(rng.integers(len(fitting)))].append(code)
    laid: list[_Laid] = []
    for across, row in zip(PACK_ROWS, rows):
        lengths = [floorplan.length_along(PRODUCTS[code], UPRIGHT) for code in row]
        gap = (width - sum(lengths)) / (len(row) + 1)
        at = -width / 2
        for code, length in zip(row, lengths):
            along = at + gap + length / 2 + rng.uniform(-1.0, 1.0) * (gap - PACK_APART) / 2
            yaw = rng.choice((0.0, math.pi)) + rng.uniform(-ROW_TURN, ROW_TURN)
            new = _Laid(code, UPRIGHT, float(along), float(across + rng.uniform(-ROW_SHIFT, ROW_SHIFT)), float(yaw), 0.0)
            if not _clear(new, laid, PACK_APART):
                return None
            laid.append(new)
            at += gap + length
    return laid


def _sample_pack(rng, tote: Pose, carton: Pose) -> tuple[list[_Laid], tuple[tuple[str, int], ...], tuple[float, float, float]]:
    """The ordered boxes and two or three packages that are not ordered, standing in rows in the tote, each
    ordered one with a grip from above that the arm can come down to; and the carton for the order."""
    while True:
        order = _pack_order(rng)
        units = [code for code, count in order for _ in range(count)]
        outer = pack_carton(units, carton)
        if outer is None:
            continue
        spare = [code for code in CODES if code not in dict(order)]
        others = [str(c) for c in rng.choice(spare, size=int(rng.integers(PACK_OTHERS[0], PACK_OTHERS[1] + 1)), replace=False)]
        for _ in range(PACK_LAYOUTS):
            laid = _in_rows(rng, [str(c) for c in rng.permutation([*units, *others])])
            if laid is not None and all(_can_be_gripped(tote, laid, k) for k, item in enumerate(laid) if item.code in dict(order)):
                return laid, order, outer


def _sample_stream(rng, task: str) -> tuple[tuple[Package, ...], tuple[tuple[str, int], ...], B.Belt]:
    """Five packages on the belt, the first nearest the robot: the ordered one, its look-alike and three others.
    The belt's speed is drawn last, so the two speeds show the same packages in the same places."""
    ordered = str(rng.choice([code for code in CODES if look_alikes(code)]))
    twin = str(rng.choice(look_alikes(ordered)))
    rest = [code for code in CODES if code not in (ordered, twin, *look_alikes(ordered))]
    codes = [str(c) for c in rng.permutation([ordered, twin, *rng.choice(rest, size=B.PACKAGES - 2, replace=False)])]
    packages, x, behind = [], float(rng.uniform(*B.FIRST_X)), 0.0
    for k, code in enumerate(codes):
        product = PRODUCTS[code]
        lie = UPRIGHT if not product.round and rng.random() < 0.5 else SIDE  # cans and bottles ride lying down
        length = floorplan.length_along(product, lie)
        if k:
            x -= behind / 2 + float(rng.uniform(*B.SPACE)) + length / 2
        behind = length
        yaw = float(rng.uniform(-B.YAW, B.YAW)) + (math.pi if rng.random() < 0.5 else 0.0)
        turned = rotation(product, lie, yaw, _roll(rng))
        place = (x, B.Y + float(rng.uniform(-B.ACROSS, B.ACROSS)), B.TOP + resting_height(product, lie))
        packages.append(Package(f"package{k}", code, lie, place, tuple(map(tuple, turned.tolist()))))
    return tuple(packages), ((ordered, 1),), B.sample(rng, STREAM_TASKS[task])


def instruction(task: str, order: tuple[tuple[str, int], ...]) -> str:
    if task in ("pick_order", "pick_pack"):
        return (ORDER if task == "pick_order" else PACK).format(lines="\n".join(f"{units} x {PRODUCTS[code].name}" for code, units in order))
    name = PRODUCTS[order[0][0]].name
    if task in DWELL_TASKS:
        return DWELL.format(name=name, seconds=DWELL_TASKS[task])
    return (STREAM if task in STREAM_TASKS else ONE).format(name=name)


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    rng = np.random.default_rng(seed)
    tote = _container(rng, L.TOTE, L.TOTE_SHIFT, L.TOTE_YAW)
    carton = _container(rng, L.CARTON, L.CARTON_SHIFT, L.CARTON_YAW)
    if task in STREAM_TASKS:
        packages, order, belt = _sample_stream(rng, task)
        station = Station(tote, carton, packages, order, belt)
    elif task == "pick_pack":
        laid, order, outer = _sample_pack(rng, tote, carton)
        shuffled = [laid[k] for k in rng.permutation(len(laid))]
        station = Station(tote, carton, _in_tote(tote, shuffled), order, carton_outer=outer)
    else:
        laid, order = _sample_order(rng, tote) if task == "pick_order" else _sample_one(rng, tote)
        shuffled = [laid[k] for k in rng.permutation(len(laid))]  # a package's number says nothing about the order
        dwell = DWELL_TASKS.get(task)  # the dwell jobs draw the scene of pick_one
        station = Station(tote, carton, _in_tote(tote, shuffled), order, dwell_s=None if dwell is None else float(dwell))
    return Scene(task=task, seed=seed, instruction=instruction(task, order), blocks=(), extra=station)
