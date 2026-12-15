"""Scene sampler for belt_stream_N: cubes ride past the arm one per carrier, and some colours belong in the tray.

The lane, the tray and the cubes are those of belt_pick. A cube enters upstream
of the range the move_tcp tool accepts, so that it never appears inside the
gripper, and is in reach from the edge of that range to exit_y. The layout
(direction, lane, tray, colours) is drawn before the sequence of cubes, so the
variants of one seed share it. The simulator keeps POOL_SIZE cube bodies and
CARRIERS carriers and uses them again and again.
"""

import numpy as np

from ternfield.tasks import (
    BELT_EXIT_MARGIN,
    BELT_TRAVEL_Y,
    COLOURS,
    SPAWN_LIMIT_Y,
    STREAM_SPACING_S,
    TASKS,
    TRAY_FLOOR,
    ZONE_HALF,
    Belt,
    Block,
    Scene,
    Stream,
    Zone,
    _scaled,
    stream_cubes,
)
from ternfield.tasks_belt import CARRIER_HALF, CARRIER_TOP_Z, CARRIER_X, CUBE_X_OFFSET, CUBE_YAW, TRAY_X, TRAY_Y
from ternfield.tasks_ladder import KIT_TRAY_COLOUR, _listed

CUBE_EDGE = 0.031
ENTRY_Y = 0.32
STREAM_COLOURS = 4
WANTED_COLOURS = 2
# Two cubes at most ride the belt at once; the other bodies are for cubes that were taken off it and are still about.
POOL_SIZE = 6
# The carriers go round one spacing apart, so a carrier must have passed exit_y before its turn comes again.
CARRIERS = 2
POOL_NAMES = tuple(f"pool_cube_{index}" for index in range(POOL_SIZE))


def _instruction(wanted: tuple[str, ...]) -> str:
    return (
        f"Cubes arrive on the belt one at a time. Put {_listed([f'every {colour} cube' for colour in wanted])} in "
        "the tray. Leave cubes of other colours on the belt. A cube that has rested in the tray for a short time is "
        "taken away, and the episode ends by itself when the last cube has gone."
    )


def pool(scene: Scene) -> tuple[Block, ...]:
    """The cube bodies the model is built with; which cube of the stream each one is changes during the episode."""
    first = scene.blocks[0]
    return tuple(Block(name, first.colour, first.size, first.xy, 0.0, first.base_z) for name in POOL_NAMES)


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    """`spawn_scale` stretches the range of the tray's y position; the lane is fixed."""
    spec = TASKS[task]
    tray_y = _scaled(TRAY_Y, spawn_scale, SPAWN_LIMIT_Y)
    rng = np.random.default_rng([seed, 5])
    colours = tuple(str(c) for c in rng.permutation(sorted(COLOURS))[:STREAM_COLOURS])
    wanted, unwanted = colours[:WANTED_COLOURS], colours[WANTED_COLOURS:]
    direction = int(rng.choice([-1, 1]))
    x = float(rng.uniform(*CARRIER_X))
    tray_xy = (float(rng.uniform(*TRAY_X)), float(rng.uniform(*tray_y)))
    tray = Zone("tray", KIT_TRAY_COLOUR, tray_xy, ZONE_HALF, TRAY_FLOOR)
    is_wanted = rng.permutation([True] * spec.count + [False] * (stream_cubes(spec.count) - spec.count))
    cubes = []
    for number, take in enumerate(is_wanted, start=1):
        colour = str(rng.choice(wanted if take else unwanted))
        cube_x = x + float(rng.uniform(-CUBE_X_OFFSET, CUBE_X_OFFSET))
        yaw = float(rng.uniform(-CUBE_YAW, CUBE_YAW))
        size = (CUBE_EDGE, CUBE_EDGE, CUBE_EDGE)
        cubes.append(Block(f"{colour}_cube_{number}", colour, size, (cube_x, -direction * ENTRY_Y), yaw, CARRIER_TOP_Z))
    belt = Belt(
        direction=direction,
        speed=spec.belt_speed,
        x=x,
        start_y=-direction * ENTRY_Y,
        half=CARRIER_HALF,
        top_z=CARRIER_TOP_Z,
        exit_y=direction * (BELT_TRAVEL_Y - BELT_EXIT_MARGIN),
    )
    return Scene(
        task,
        seed,
        instruction=_instruction(wanted),
        blocks=tuple(cubes),
        zones=(tray,),
        belt=belt,
        stream=Stream(wanted, STREAM_SPACING_S),
    )
