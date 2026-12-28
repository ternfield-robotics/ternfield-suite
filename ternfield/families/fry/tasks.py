"""fry: the jobs, their limits and the seeded scenes. A seed decides which basket hangs on which side of the rail,
how each hangs, where the pieces lie in it, where the two pans stand and which of them is labelled for which
product. Everything random comes from the episode seed."""

import math
from dataclasses import dataclass

import numpy as np

from ternfield.tasks import Scene, TaskSpec

from . import layout as L

FAMILY = "fry"
VERSION = 4  # 3: the instruction says what the judge measures for a basket left alone: no part of the gripper
# touches it (2 said "let go", and an open gripper resting against a handle failed). And the code tool loads the parts
# of numpy that numpy fetches on first use (np.percentile and others raised ModuleNotFoundError before). 4: the scorer
# audit of 12-25: "a basket is taken by its handle" is judged. The gripper on a basket anywhere but its handle fails,
# and so does a basket that moves 5 cm from where it lay or was last held with no gripper on its handle (pushed off
# its hook, or let fall); before, nothing looked at how a basket got where it was. The instruction
# gives the 5 cm in a sentence of its own, as the judge measures it: any way, not only down
DROP, ONE, TWO = "fry_drop_basket", "fry_one_batch", "fry_two_batches"
MINUTES = {product: tuple(int(s // 60) for s in window) for product, window in L.WINDOW_S.items()}
RULES = (
    " The oil is hot: no part of the robot, the gripper's fingers included, may go under its surface. A basket "
    "is taken by its handle. A basket may not move more than 5 cm, falling or pushed, while the gripper is not on "
    "its handle. Nothing may be dropped on the floor. The station is looked at 2 seconds after you "
    "finish: by then everything must be at rest and no part of the gripper may be touching a basket."
)
CLOCK = (
    " The food cooks for as long as it is under the oil, and the clock does not stop while you think: what stays "
    "in too long is overcooked and counts as waste, and so does what comes out too early."
)
INSTRUCTIONS = {
    DROP: (
        "A basket of frozen nuggets hangs on the rail over the fryer. Lower it into the oil so that the basket "
        "stands in the vat by itself with every nugget under the oil's surface, and let go of it. Every nugget "
        "stays in the basket." + RULES
    ),
    ONE: (
        "You are on the fry station. A basket of frozen nuggets hangs on the rail over the fryer. Drop it into "
        f"the oil and cook the nuggets {MINUTES[L.NUGGETS][0]} to {MINUTES[L.NUGGETS][1]} minutes, counted from "
        "when they go under the oil to when they come out of it. Then lift the basket, let it drain over the vat "
        f"for at least {L.DRAIN_S[0]:g} seconds, tip the nuggets into the pan labelled NUGGETS at the holding "
        "station, and hang the empty basket back on the rail. When you finish, every nugget must lie in that pan, "
        "cooked for its time, and the basket must hang on the rail, or at least rest on top of the fryer, out of "
        "the oil." + RULES + CLOCK
    ),
    TWO: (
        "You are on the fry station. Two baskets hang on the rail over the fryer, one of frozen nuggets and one "
        f"of frozen tenders. Cook both: nuggets {MINUTES[L.NUGGETS][0]} to {MINUTES[L.NUGGETS][1]} minutes, tenders "
        f"{MINUTES[L.TENDERS][0]} to {MINUTES[L.TENDERS][1]} minutes, each counted from when the pieces go under "
        "the oil to when they come out of it. Lift each basket when its food is done, let it drain over the vat "
        f"for at least {L.DRAIN_S[0]:g} seconds, tip the nuggets into the pan labelled NUGGETS and the tenders into "
        "the pan labelled TENDERS at the holding station, and hang each empty basket back on the rail. When you "
        "finish, every piece must lie in its own pan, cooked for its time, and both baskets must hang on the rail, "
        "or at least rest on top of the fryer, out of the oil." + RULES + CLOCK
    ),
}
# job -> (tool calls, seconds). Calls of the batch jobs: 2.5 times the reference's calls on public slots 0 to 19
# (30 and 57, finish included), rounded up to 10; the drop job gets the 40 of lab's smallest job. Seconds: the
# larger of the calls times 12 s and 3 times the reference's time, rounded up to 100 s; the drop job 40 times 12 s
# (docs/families/fry.md, "Limits").
LIMITS = {DROP: (40, 480.0), ONE: (80, 1000.0), TWO: (150, 1800.0)}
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
PRODUCTS_OF = {DROP: (L.NUGGETS,), ONE: (L.NUGGETS,), TWO: (L.NUGGETS, L.TENDERS)}
HANG_SHIFT = 0.003  # m: a basket hangs this far to either side of its place on the rail
PIECE_ABOVE = 0.003  # m above where it will lie that a piece is put into the model
# How the pieces are laid into a basket: places along it, across it, and in layers; a piece is turned and shifted
# within the room its place leaves.
LAYING = {
    L.NUGGETS: ((4, 3, 1), math.radians(20.0), (0.012, 0.002)),
    L.TENDERS: ((3, 2, 2), math.radians(18.0), (0.004, 0.004)),
}


@dataclass(frozen=True)
class Piece:
    name: str
    position: tuple[float, float, float]  # its middle in the basket's frame
    yaw: float


@dataclass(frozen=True)
class Basket:
    name: str
    product: str
    side: str  # which half of the rail it hangs on, as the robot sees it
    shift: float  # m along the rail from its place
    pieces: tuple[Piece, ...]

    @property
    def sign(self) -> int:
        """+1 on the robot's left (+y), -1 on its right."""
        return 1 if self.side == L.LEFT else -1


@dataclass(frozen=True)
class Pan:
    name: str
    product: str  # what its label says
    x: float  # world, its middle
    y: float


@dataclass(frozen=True)
class Station:
    """A scene's `extra`."""

    baskets: tuple[Basket, ...]
    pans: tuple[Pan, ...]

    def pan_for(self, product: str) -> Pan:
        return next(pan for pan in self.pans if pan.product == product)


def _pieces(rng, basket: str, product: str) -> tuple[Piece, ...]:
    (along, across, layers), turn, (dx, dy) = LAYING[product]
    inner = (L.BASKET[0] - 2 * L.BASKET_PLATE, L.BASKET[1] - 2 * L.BASKET_PLATE)
    thick = L.PIECE[product][2]
    pieces = []
    for layer in range(layers):
        for i in range(along):
            for j in range(across):
                x = ((i + 0.5) / along - 0.5) * inner[0] + float(rng.uniform(-dx, dx))
                y = ((j + 0.5) / across - 0.5) * inner[1] + float(rng.uniform(-dy, dy))
                z = L.BASKET_PLATE + thick / 2 + PIECE_ABOVE + layer * (thick + PIECE_ABOVE)
                pieces.append(Piece(f"{basket}_piece{len(pieces) + 1}", (x, y, z), float(rng.uniform(-turn, turn))))
    assert len(pieces) == L.PIECES
    return tuple(pieces)


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    rng = np.random.default_rng(seed)
    products = PRODUCTS_OF[task]
    sides = L.SIDES if rng.random() < 0.5 else L.SIDES[::-1]  # the nuggets' side first
    labels = L.PRODUCTS if rng.random() < 0.5 else L.PRODUCTS[::-1]  # the pan next to the fryer first
    pans = tuple(
        Pan(f"pan_{product}", product, float(rng.uniform(*L.PAN_X)), float(rng.uniform(*ys)))
        for product, ys in zip(labels, L.PAN_Y)
    )
    baskets = tuple(
        Basket(
            name=f"basket_{product}",
            product=product,
            side=side,
            shift=float(rng.uniform(-HANG_SHIFT, HANG_SHIFT)),
            pieces=_pieces(rng, f"basket_{product}", product),
        )
        for product, side in zip(products, sides)
    )
    return Scene(task=task, seed=seed, instruction=INSTRUCTIONS[task], blocks=(), extra=Station(baskets, pans))
