"""Scene sampler for the belt_pick family: two cubes ride a moving carrier past the arm."""

import numpy as np

from ternfield.tasks import (
    BELT_EXIT_MARGIN,
    BELT_TRAVEL_Y,
    COLOURS,
    SPAWN_LIMIT_Y,
    TASKS,
    TRAY_FLOOR,
    ZONE_HALF,
    Belt,
    Block,
    Scene,
    Zone,
    _scaled,
)

CARRIER_X = (0.30, 0.32)
CARRIER_HALF = (0.045, 0.13)
CARRIER_TOP_Z = 0.008
CUBE_EDGE = (0.028, 0.034)
CUBE_X_OFFSET = 0.008
CUBE_YAW = np.pi / 12
CUBE_GAP_Y = (0.10, 0.13)  # distance between the two cube centres along the carrier
TRAY_X = (0.165, 0.18)
TRAY_Y = (-0.15, 0.15)


def _cube(rng, colour: str, x: float, y: float) -> Block:
    edge = float(rng.uniform(*CUBE_EDGE))
    yaw = float(rng.uniform(-CUBE_YAW, CUBE_YAW))
    return Block(f"{colour}_cube", colour, (edge, edge, edge), (x, y), yaw, CARRIER_TOP_Z)


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    """Every draw comes before the speed is used, so one seed gives one layout at every speed.

    `spawn_scale` stretches the range of the tray's y position; the carrier's lane is fixed.
    """
    tray_y = _scaled(TRAY_Y, spawn_scale, SPAWN_LIMIT_Y)
    rng = np.random.default_rng(seed)
    named, tray_colour, other = (str(c) for c in rng.permutation(sorted(COLOURS))[:3])
    direction = int(rng.choice([-1, 1]))
    x = float(rng.uniform(*CARRIER_X))
    tray = Zone("tray", tray_colour, (float(rng.uniform(*TRAY_X)), float(rng.uniform(*tray_y))), ZONE_HALF, TRAY_FLOOR)
    # The named cube starts at the edge of the tool's y range; the other one rides ahead of it or behind.
    named_y = -direction * BELT_TRAVEL_Y
    other_y = named_y + float(rng.choice([-1, 1])) * float(rng.uniform(*CUBE_GAP_Y))
    offsets = rng.uniform(-CUBE_X_OFFSET, CUBE_X_OFFSET, size=2)
    cubes = (_cube(rng, named, x + float(offsets[0]), named_y), _cube(rng, other, x + float(offsets[1]), other_y))
    belt = Belt(
        direction=direction,
        speed=TASKS[task].belt_speed,
        x=x,
        start_y=(named_y + other_y) / 2,
        half=CARRIER_HALF,
        top_z=CARRIER_TOP_Z,
        exit_y=direction * (BELT_TRAVEL_Y - BELT_EXIT_MARGIN),
    )
    return Scene(
        task,
        seed,
        instruction=(
            f"Take the {named} cube off the moving carrier and put it in the {tray_colour} tray "
            "before it leaves the workspace."
        ),
        blocks=tuple(cubes[i] for i in rng.permutation(2)),
        target_block=cubes[0].name,
        zones=(tray,),
        belt=belt,
    )
