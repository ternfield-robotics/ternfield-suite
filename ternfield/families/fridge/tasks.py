"""fridge: the jobs, their limits and the seeded scenes. A scene is the cooler with a product label on each of its
twelve lanes, some stock already in it, and the crate of new stock on the cart; the instruction names lanes by
their labels. Everything random comes from the episode seed."""

import math
from dataclasses import dataclass

import numpy as np

from ternfield.tasks import BUDGET_FACTOR, Scene, TaskSpec, budget_from_reference

from . import layout as L
from .catalogue import BOTTLE, CAN, CARTON, KINDS, PRODUCTS, kind_of

FAMILY = "fridge"
VERSION = 7  # 2: the cooler stands in a shop, the last of a row of four; in 1 it stood alone in a bare room. 3: the
# three modes of the general interface, which has no note any more: the text and the tools every model gets changed.
# 4: payload compensation in the general robot; jobs, scenes and scoring unchanged
# 5: a unit standing in its lane counts also with its foot past the shelf's back edge, against the back lining; up to 4
# the judge left it out, a rule the instruction never stated
# 6: the door glass is visible when shut (tint and sheen); 5 and earlier drew it as a 16% tint with no sheen
# 7: the code tool loads the parts of numpy that numpy fetches on first use (np.percentile and others raised
# ModuleNotFoundError before)
HOLD_DEG, HOLD_S = 80.0, 20.0  # fridge_open_hold: how far and for how long
OPEN_DEG = 5.0  # the door counts as open above this
SHUT_DEG = 1.0  # and as shut below this
TILT_DEG = 10.0  # a unit stands upright below this
# The timed jobs: a job repeated with a limit on the door's open time; see docs/families/fridge.md, "The timed jobs"
OPEN_LIMITS_S = (500, 1000, 2000)  # fridge_restock_shelf
PLACE_LIMITS_S = (120, 240, 480)  # fridge_place_one
TIMED_TASKS = {
    **{f"fridge_open_{seconds}": seconds for seconds in OPEN_LIMITS_S},
    **{f"fridge_place_{seconds}": seconds for seconds in PLACE_LIMITS_S},
}
REPEATED = {
    **{f"fridge_open_{seconds}": "fridge_restock_shelf" for seconds in OPEN_LIMITS_S},
    **{f"fridge_place_{seconds}": "fridge_place_one" for seconds in PLACE_LIMITS_S},
}
SHELF_UNITS = 6
RESTOCK_UNITS = 4  # of each of three products
SPARE_BOTTLES = 3  # fridge_place_one: the row of bottles one is taken from
ARM_HEIGHT_SHELVES = (1, 2)
PITCH = 0.090  # m between the middles of units in a row of the crate
OLD_STOCK_SHARE = 0.6  # of the lanes that get no new stock hold some already
OLD_STOCK_MOST = 3
GAP = 0.006  # m between old units in a lane
CARTON_ASKEW = math.radians(4.0)  # a carton stands within this of square to its crate or lane
PARKED = (0.015, math.radians(2.0))  # the cooler stands within this of where the robot expects it: m, rad
CART_PARKED = (0.02, math.radians(3.0))

# job -> the reference's mean calls and mean cell seconds on public slots 0-19. fridge_restock: reference not yet
# validated (it gives up on some public slots, docs/families/fridge.md); its numbers are from one ad-hoc episode.
REFERENCE = {
    "fridge_open_hold": (18.1, 60.2),
    "fridge_place_one": (32.8, 96.5),
    "fridge_restock_shelf": (106.5, 346.8),
    "fridge_restock": (219.0, 722.7),
}
THINK_S = 15.0  # the clock runs while the model thinks: the time limit leaves this much for every call
LIMIT_STEP_S = 300.0


def _limits(calls: float, seconds: float) -> tuple[int, float]:
    budget = budget_from_reference(calls)
    return budget, math.ceil((BUDGET_FACTOR * seconds + THINK_S * budget) / LIMIT_STEP_S) * LIMIT_STEP_S


# job -> (calls, cell seconds); a timed job has the limits of the job it repeats
LIMITS = {task: _limits(*REFERENCE[REPEATED.get(task, task)]) for task in (*REFERENCE, *TIMED_TASKS)}
TASKS = {
    task: TaskSpec(
        horizon_s=limit,
        time_limit_s=limit,
        tool_budget=calls,
        hold_s=0.0,
        family=FAMILY,
        world_moves=True,
        version=VERSION,
    )  # fmt: skip
    for task, (calls, limit) in LIMITS.items()
}

DOOR = "The door closes by itself when nothing holds it"
UNIT_COUNTS = (
    f"A unit counts when it is at rest, upright (tilted less than {TILT_DEG:g} degrees), standing on the shelf and "
    "inside the lane that the label names (between that lane's dividers, or divider and wall, and behind the shelf's "
    "front edge), and wholly inside the cabinet."
)
JOB_COUNTS = (
    f"The job counts when every unit named counts, the door is shut (open less than {SHUT_DEG:g} degree) when you "
    "finish, no unit is on the floor, and no stock that was already in the fridge has fallen over or left its lane. "
    "The cell is looked at 2 seconds after you finish; what you report does not count."
)
LABELS = "Each lane has a label on the front edge of its shelf with the name of the product that belongs there."


@dataclass(frozen=True)
class Unit:
    name: str  # of its body in the model
    product: str
    position: tuple[float, float, float]  # the middle of its foot, robot frame
    yaw: float
    lane: tuple[int, int] | None  # stock that was already in the fridge: its shelf and lane


@dataclass(frozen=True)
class Want:
    """So many new units of the product are to stand in this lane."""

    product: str
    shelf: int
    lane: int
    count: int


@dataclass(frozen=True)
class Cooler:
    cabinet: L.Frame
    cart: L.Frame
    labels: tuple[tuple[str, ...], ...]  # shelf (lowest first) -> lane (hinge side first) -> product
    units: tuple[Unit, ...]
    wants: tuple[Want, ...]
    hold: bool = False  # fridge_open_hold
    open_limit_s: float | None = None  # the timed jobs


WORDS = {4: "four", 6: "six"}


def instruction(task: str, wants: tuple[Want, ...]) -> str:
    if task == "fridge_open_hold":
        return (
            f"Open the fridge door until it stands about square to the cabinet ({HOLD_DEG:g} degrees or more) and keep "
            f"it there for {HOLD_S:g} seconds, then let it close. {DOOR}. The job counts when the door has stood open "
            f"by {HOLD_DEG:g} degrees or more for {HOLD_S:g} seconds without a break, the door is shut (open less than "
            f"{SHUT_DEG:g} degree) when you finish, no unit is on the floor, and no stock in the fridge has fallen "
            "over or left its lane. What you report does not count."
        )
    if task == "fridge_restock":
        lines = "; ".join(
            f"the {WORDS[w.count]} {PRODUCTS[w.product].kind}s of {w.product} into the lane whose label reads it"
            for w in wants
        )
        return (
            f"Restock the fridge from the crate on the cart: {lines}. Stand every unit upright in its lane, one behind "
            f"the other. {DOOR}; it must be shut when you finish. {LABELS} {UNIT_COUNTS} {JOB_COUNTS}"
        )
    want = wants[0]
    if REPEATED.get(task, task) == "fridge_place_one":
        text = (
            f"Take one 500 ml bottle from the crate on the cart and stand it upright in the fridge, on the shelf and "
            f"in the lane whose label reads {want.product}. {DOOR}; it must be shut when you finish. {LABELS} "
            f"{UNIT_COUNTS} {JOB_COUNTS}"
        )
    else:
        text = (
            f"Restock one lane of the fridge: take the {WORDS[want.count]} {KINDS[CAN].said}s from the crate on the "
            f"cart and stand them upright in the lane whose label reads {want.product}, one behind the other. {DOOR}; "
            f"it must be shut when you finish. {LABELS} {UNIT_COUNTS} {JOB_COUNTS}"
        )
    if task in TIMED_TASKS:
        text += (
            f" The door may be open for no more than {TIMED_TASKS[task]} seconds in total over the whole job, or the "
            f"job does not count. Every moment the door stands open by more than {OPEN_DEG:g} degrees counts, each "
            "time it is open and also while you think: the cell's clock does not stop."
        )
    return text


def _parked(rng, frame: L.Frame, within) -> L.Frame:
    shift, turn = within
    dx, dy = rng.uniform(-shift, shift, 2)
    return L.Frame(frame.x + float(dx), frame.y + float(dy), frame.yaw + float(rng.uniform(-turn, turn)))


def _lanes(labels, kinds=None, shelves=range(len(L.SHELF_Z))) -> list[tuple[int, int]]:
    return [
        (shelf, lane)
        for shelf in shelves
        for lane in range(L.LANES)
        if kinds is None or PRODUCTS[labels[shelf][lane]].kind in kinds
    ]


def _wants(rng, task: str, labels) -> tuple[Want, ...] | None:
    """What the job asks for with these labels, or None when the labels do not allow the job."""
    if task == "fridge_open_hold":
        return ()
    if task == "fridge_restock":
        middle = int(rng.choice(ARM_HEIGHT_SHELVES))
        picked = [(shelf, int(rng.integers(L.LANES))) for shelf in (0, middle, len(L.SHELF_Z) - 1)]
        return tuple(Want(labels[shelf][lane], shelf, lane, RESTOCK_UNITS) for shelf, lane in picked)
    place_one = task == "fridge_place_one"
    lanes = _lanes(labels, (BOTTLE,)) if place_one else _lanes(labels, (CAN,), ARM_HEIGHT_SHELVES)
    if not lanes:
        return None
    shelf, lane = lanes[int(rng.integers(len(lanes)))]
    return (Want(labels[shelf][lane], shelf, lane, 1 if place_one else SHELF_UNITS),)


def _stood(rng, frame: L.Frame, product: str) -> float:
    """Which way a unit is turned: cans and bottles any way; cartons about square to the crate or the lane, as
    they are packed and as a clerk stands them."""
    if PRODUCTS[product].kind != CARTON:
        return float(rng.uniform(-math.pi, math.pi))
    return frame.yaw + int(rng.integers(4)) * math.pi / 2 + float(rng.uniform(-CARTON_ASKEW, CARTON_ASKEW))


def _old_stock(rng, cabinet: L.Frame, labels, wants) -> list[Unit]:
    taken = {(want.shelf, want.lane) for want in wants}
    units = []
    for shelf, lane in _lanes(labels):
        if (shelf, lane) in taken or rng.random() > OLD_STOCK_SHARE:
            continue
        product = labels[shelf][lane]
        width = kind_of(product).width
        for k in range(int(rng.integers(1, OLD_STOCK_MOST + 1))):
            x = L.SHELF_X[1] - 0.015 - width / 2 - k * (width + GAP)
            y = L.lane_y(lane) + float(rng.uniform(-0.02, 0.02))
            at = cabinet.to_world((x, y, L.SHELF_Z[shelf]))
            units.append(Unit(f"old{len(units)}", product, tuple(at), _stood(rng, cabinet, product), (shelf, lane)))
    return units


def _crate(rng, cart: L.Frame, task: str, wants) -> list[Unit]:
    """The new stock, three to a row from the low front wall back: the six cans in two rows; of the twelve units
    each product has a row of three, and the fourth of each stands in the last row, in any order."""
    if not wants:
        return []
    if task == "fridge_place_one":
        loads = [[wants[0].product] * SPARE_BOTTLES]
    elif task == "fridge_restock":
        own = [[want.product] * L.ROW_UNITS for want in wants]
        loads = [*own, [wants[int(k)].product for k in rng.permutation(len(wants))]]
    else:
        loads = [[wants[0].product] * L.ROW_UNITS] * (SHELF_UNITS // L.ROW_UNITS)
    rows = [int(row) for row in rng.permutation(L.ROWS)[: len(loads)]]
    units = []
    for row, products in zip(rows, loads):
        for k, product in enumerate(products):
            width = kind_of(product).width
            x = L.row_x(row) + float(rng.uniform(-0.01, 0.01))
            y = L.CRATE_FRONT_Y + 0.012 + width / 2 + k * PITCH
            at = cart.to_world((x, y, L.CRATE_FLOOR_Z))
            units.append(Unit(f"new{len(units)}", product, tuple(at), _stood(rng, cart, product), None))
    return units


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    rng = np.random.default_rng(seed)
    drawn_as = REPEATED.get(task, task)  # a timed job has the scene of the job it repeats
    cabinet, cart = _parked(rng, L.CABINET, PARKED), _parked(rng, L.CART, CART_PARKED)
    names = list(PRODUCTS)
    wants = None
    while wants is None:
        order = rng.permutation(len(names))
        labels = tuple(
            tuple(names[order[shelf * L.LANES + lane]] for lane in range(L.LANES)) for shelf in range(len(L.SHELF_Z))
        )
        wants = _wants(rng, drawn_as, labels)
    units = [*_old_stock(rng, cabinet, labels, wants), *_crate(rng, cart, drawn_as, wants)]
    cooler = Cooler(cabinet, cart, labels, tuple(units), wants, task == "fridge_open_hold", TIMED_TASKS.get(task))
    return Scene(task=task, seed=seed, instruction=instruction(task, wants), blocks=(), extra=cooler)
