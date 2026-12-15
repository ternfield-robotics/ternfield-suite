"""Scene sampler and order rules for orders_N: N kits of three cubes, one after another.

The bench is the one of kit_K: six cubes in six colours on the grid and one
tray. An order names three of the six. When it ships, the simulator takes its
cubes away and puts three new cubes of the same colours on the grid, so there
are always six cubes, one of each colour. All cubes of an episode are in the
scene from the start; those that are not on the bench yet are kept out of the
world by the simulator. Everything is drawn order by order from one stream, so
orders_2 of a seed is the first half of its orders_4.
"""

import numpy as np

from ternfield.tasks import COLOURS, TASKS, Block, Order, Scene
from ternfield.tasks_ladder import KIT_CUBES, KIT_TRAY_COLOUR, _cube, _listed, _shuffled, _slots, _tray, _tray_y

ORDER_ITEMS = 3
# A new cube takes the place its predecessor started at unless something is closer to it than this.
RESTOCK_CLEARANCE = 0.06

_RULES = (
    "Fill {total} orders, one after another. Each order names three cubes: put exactly those in the tray and leave "
    "the others where they are. When the tray has held exactly those three cubes for a short time, the order ships: "
    "its cubes are taken away, three new cubes of the same colours appear on the table, and the next order takes "
    "its place. Orders come one at a time and you are not told when one ships, so call observe to read the next "
    "order. A cube that the current order does not name has to be taken out of the tray again before the order "
    "can ship."
)


def _text(total: int, shipped: int, colours: list[str]) -> str:
    rules = _RULES.format(total=total)
    if shipped == total:
        return f"{rules} All {total} orders have shipped."
    return f"{rules} Order {shipped + 1} of {total}: the {_listed(colours)} cubes."


def instruction(scene: Scene, shipped: int) -> str:
    """The rules and the order that is open after `shipped` orders have shipped."""
    total = len(scene.orders)
    open_order = scene.orders[shipped].items if shipped < total else ()
    return _text(total, shipped, [scene.block(name).colour for name in open_order])


def restock_xy(block: Block, grid: tuple, occupied: list) -> tuple[float, float]:
    """Where a new cube appears: its own place if that is free, otherwise the grid slot with the most room.

    `occupied` holds the (x, y) of every cube on the bench and of the gripper.
    """

    def room(xy) -> float:
        return min(float(np.hypot(xy[0] - other[0], xy[1] - other[1])) for other in occupied)

    return block.xy if room(block.xy) >= RESTOCK_CLEARANCE else max(grid, key=room)


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    total = TASKS[task].count
    rng = np.random.default_rng([seed, 4])
    colours = [str(c) for c in rng.permutation(sorted(COLOURS))]
    grid = tuple(_slots(spawn_scale))
    slot_of = dict(zip(colours, _shuffled(rng, list(grid))))
    tray = _tray(rng, KIT_TRAY_COLOUR, float(rng.choice([-1, 1])) * _tray_y(spawn_scale))
    on_bench = {colour: _cube(rng, f"{colour}_cube_1", colour, slot_of[colour]) for colour in colours[:KIT_CUBES]}
    blocks = list(_shuffled(rng, list(on_bench.values())))
    orders, first = [], None
    for number in range(1, total + 1):
        wanted = [str(c) for c in rng.choice(sorted(on_bench), size=ORDER_ITEMS, replace=False)]
        first = first or wanted
        items = tuple(on_bench[colour].name for colour in wanted)
        new = [] if number == total else [_cube(rng, f"{c}_cube_{number + 1}", c, slot_of[c]) for c in wanted]
        orders.append(Order(items, tuple(cube.name for cube in new)))
        on_bench.update({cube.colour: cube for cube in new})
        blocks += new
    return Scene(
        task,
        seed,
        instruction=_text(total, 0, first),
        blocks=tuple(blocks),
        zones=(tray,),
        orders=tuple(orders),
        grid=grid,
    )
