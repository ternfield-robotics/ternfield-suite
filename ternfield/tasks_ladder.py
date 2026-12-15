"""Scene samplers for the long-horizon ladder: sort_K, tower_K and kit_K.

Cubes start on a 3 x 3 grid of slots in front of the arm, each moved a little
off its slot, so any number of them up to nine keeps the spacing a top-down
grasp needs. Trays are large enough for four cubes side by side and stand to
the left and right of the grid.
"""

import numpy as np

from ternfield.tasks import COLOURS, SPAWN_LIMIT_X, SPAWN_LIMIT_Y, TASKS, TRAY_FLOOR, Block, Scene, Zone

GRID_CENTRE = (0.275, 0.0)
GRID_PITCH = 0.085
GRID_JITTER = 0.005
MIN_GRID_SCALE = 0.9  # below this neighbouring cubes are too close to grasp
CUBE_EDGE = (0.028, 0.034)
TOWER_EDGE = (0.028, 0.032)  # four of them stay below the height the gripper can carry a cube over
TOWER_MAX_X = 0.30  # further out the arm cannot reach the height of the last cube
LARGE_TRAY_HALF = 0.07
TRAY_X = (0.25, 0.29)
TRAY_Y = 0.21
KIT_CUBES = 6
KIT_TRAY_COLOUR = "grey"


def _slots(spawn_scale: float, max_x: float = SPAWN_LIMIT_X[1]) -> list[tuple[float, float]]:
    """Grid slot centres; `spawn_scale` stretches the pitch."""
    pitch = GRID_PITCH * spawn_scale
    slots = [(GRID_CENTRE[0] + i * pitch, GRID_CENTRE[1] + j * pitch) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    reach = pitch + GRID_JITTER
    if spawn_scale < MIN_GRID_SCALE:
        raise RuntimeError(f"scene sampler could not place an object with spawn_scale {spawn_scale:g}")
    if GRID_CENTRE[0] - reach < SPAWN_LIMIT_X[0] or GRID_CENTRE[0] + reach > SPAWN_LIMIT_X[1]:
        raise ValueError(f"spawn_scale {spawn_scale:g} puts objects outside the workspace; use a smaller value")
    return [slot for slot in slots if slot[0] <= max_x]


def _tray_y(spawn_scale: float) -> float:
    y = TRAY_Y * spawn_scale
    if y + LARGE_TRAY_HALF / 2 > SPAWN_LIMIT_Y[1]:
        raise ValueError(f"spawn_scale {spawn_scale:g} puts objects outside the workspace; use a smaller value")
    return y


def _cube(rng, name: str, colour: str, slot, edge_range=CUBE_EDGE) -> Block:
    edge = float(rng.uniform(*edge_range))
    xy = tuple(float(c + rng.uniform(-GRID_JITTER, GRID_JITTER)) for c in slot)
    return Block(name, colour, (edge, edge, edge), xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))


def _tray(rng, colour: str, y: float) -> Zone:
    return Zone("tray", colour, (float(rng.uniform(*TRAY_X)), y), LARGE_TRAY_HALF, TRAY_FLOOR)


def _shuffled(rng, items: list) -> tuple:
    return tuple(items[i] for i in rng.permutation(len(items)))


def _listed(colours: list[str]) -> str:
    return colours[0] if len(colours) == 1 else ", ".join(colours[:-1]) + " and " + colours[-1]


def _sort(task: str, seed: int, count: int, rng, colours: list[str], spawn_scale: float) -> Scene:
    slots = _shuffled(rng, _slots(spawn_scale))
    side = float(rng.choice([-1, 1])) * _tray_y(spawn_scale)
    trays = (_tray(rng, colours[0], side), _tray(rng, colours[1], -side))
    cubes = [_cube(rng, f"{colours[i % 2]}_cube_{i // 2 + 1}", colours[i % 2], slots[i]) for i in range(count)]
    return Scene(
        task,
        seed,
        instruction="Put each cube in the tray of its own colour.",
        blocks=_shuffled(rng, cubes),
        zones=trays,
        targets=tuple(cube.name for cube in cubes),
    )


def _tower(task: str, seed: int, count: int, rng, colours: list[str], spawn_scale: float) -> Scene:
    slots = _shuffled(rng, _slots(spawn_scale, TOWER_MAX_X))
    cubes = [_cube(rng, f"{colours[i]}_cube", colours[i], slots[i], TOWER_EDGE) for i in range(count)]
    return Scene(
        task,
        seed,
        instruction=f"Stack the cubes in this order from the bottom up: {', '.join(colours[:count])}.",
        blocks=_shuffled(rng, cubes),
        targets=tuple(cube.name for cube in cubes),
    )


def _kit(task: str, seed: int, count: int, rng, colours: list[str], spawn_scale: float) -> Scene:
    slots = _shuffled(rng, _slots(spawn_scale))
    tray = _tray(rng, KIT_TRAY_COLOUR, float(rng.choice([-1, 1])) * _tray_y(spawn_scale))
    cubes = [_cube(rng, f"{colours[i]}_cube", colours[i], slots[i]) for i in range(KIT_CUBES)]
    return Scene(
        task,
        seed,
        instruction=f"Put the {_listed(colours[:count])} cubes in the tray and leave the others where they are.",
        blocks=_shuffled(rng, cubes),
        zones=(tray,),
        targets=tuple(cube.name for cube in cubes[:count]),
    )


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    spec = TASKS[task]
    rng = np.random.default_rng(seed)
    colours = [str(c) for c in rng.permutation(sorted(COLOURS))]
    family = {"sort": _sort, "tower": _tower, "kit": _kit}[spec.family]
    return family(task, seed, spec.count, rng, colours, spawn_scale)
