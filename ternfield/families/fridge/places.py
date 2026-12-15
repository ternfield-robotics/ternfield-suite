"""fridge: where a unit is, read from the simulation for the judge: how far it is tilted, and on which shelf and in
which lane it stands with its whole foot."""

import math

import numpy as np

from ternfield.sim import Sim

from . import layout as L
from .catalogue import CARTON, kind_of

ON_SHELF = 0.006  # m a standing unit's foot may be off its shelf's surface: the contact margin and what it sinks
FLOOR_Z = 0.20  # m: a unit whose middle is lower is on the floor
MOVED = (0.001, math.radians(1.0))  # m, rad: a unit that moved less between two looks is at rest


def pose(sim: Sim, name: str) -> tuple[np.ndarray, np.ndarray]:
    body = sim.model.body(name).id
    return sim.data.xpos[body].copy(), sim.data.xmat[body].reshape(3, 3).copy()


def tilt(rotation: np.ndarray) -> float:
    """rad between the unit's own axis and straight up."""
    return math.acos(max(-1.0, min(1.0, float(rotation[2, 2]))))


def stayed(before, now) -> bool:
    turn = math.acos(max(-1.0, min(1.0, (float(np.trace(before[1].T @ now[1])) - 1.0) / 2.0)))
    return float(np.linalg.norm(now[0] - before[0])) < MOVED[0] and turn < MOVED[1]


def on_floor(sim: Sim, name: str) -> bool:
    return bool(pose(sim, name)[0][2] < FLOOR_Z)


def _reach(product: str, rotation: np.ndarray, cabinet: L.Frame) -> tuple[float, float]:
    """How far a standing unit's foot reaches from its middle along the cabinet's x and y."""
    half = kind_of(product).width / 2
    if kind_of(product).name != CARTON:
        return half, half
    yaw = math.atan2(rotation[1, 0], rotation[0, 0]) - cabinet.yaw
    spread = half * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
    return spread, spread


def lane(sim: Sim, cabinet: L.Frame, name: str, product: str) -> tuple[int, int] | None:
    """The shelf and lane the unit stands in with its whole foot, wholly inside the cabinet; None when in none."""
    position, rotation = pose(sim, name)
    x, y, z = cabinet.to_local(position)
    foot = z - kind_of(product).height / 2 * rotation[2, 2]
    reach_x, reach_y = _reach(product, rotation, cabinet)
    if x - reach_x < L.SHELF_X[0]:  # the back lining stops a unit behind; the shelf's back edge is no rule
        return None
    for shelf, shelf_z in enumerate(L.SHELF_Z):
        if abs(foot - shelf_z) > ON_SHELF:
            continue
        for index in range(L.LANES):
            low, high = L.lane_bounds(index)
            if low <= y - reach_y and y + reach_y <= high:
                return shelf, index
    return None
