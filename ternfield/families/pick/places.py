"""pick: where a package is, from the simulation: in the order carton, in the stock tote, on the belt, in the
returns bin, or somewhere it must not be; and which packages the gripper touches."""

from dataclasses import replace

import numpy as np

from ternfield.sim import Sim

from . import belt as B
from . import layout as L
from .catalogue import PRODUCTS
from .shapes import solid_points

CARTON, CARTON_EDGE, TOTE, BELT, BIN, ELSEWHERE = "carton", "carton_edge", "tote", "belt", "bin", "elsewhere"
INSIDE = 0.003  # m a package may reach into a wall or over the rim and still count as inside: contact is soft
STILL, STILL_TURN = 0.02, 0.5  # m/s, rad/s
SHIFT, TURNED = 0.005, np.radians(5.0)  # m, rad: less than this in the second before the judge looks is at rest


def pose(sim: Sim, name: str) -> tuple[np.ndarray, np.ndarray]:
    body = sim.data.body(name)
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def at_rest(sim: Sim, name: str) -> bool:
    turn, speed = np.split(sim.data.cvel[sim.model.body(name).id], 2)
    return float(np.linalg.norm(speed)) < STILL and float(np.linalg.norm(turn)) < STILL_TURN


def stayed(before: tuple[np.ndarray, np.ndarray], after: tuple[np.ndarray, np.ndarray]) -> bool:
    """Between two poses the package's middle moved less than SHIFT and it turned less than TURNED."""
    cosine = (np.trace(before[1].T @ after[1]) - 1.0) / 2.0
    return float(np.linalg.norm(after[0] - before[0])) < SHIFT and float(np.arccos(np.clip(cosine, -1.0, 1.0))) < TURNED


def _within(points: np.ndarray, pose, half: tuple[float, float], margin: float) -> bool:
    """All the points are over a container's inside, seen from above."""
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    dx, dy = points[:, 0] - pose.x, points[:, 1] - pose.y
    return bool((np.abs(c * dx + s * dy) <= half[0] + margin).all() and (np.abs(-s * dx + c * dy) <= half[1] + margin).all())


def tote_pose(sim: Sim, station):
    """Where the stock tote stands now: where the seed put it, or in a dwell job where the conveyor has taken it."""
    transfer = sim.state.transfer
    if transfer is None:
        return station.tote
    return replace(station.tote, y=station.tote.y + float(sim.data.qpos[transfer.slide_q]))


def where(sim: Sim, station, package) -> str:
    """The place of a package. In the carton: wholly within its inner walls and below its rim. On the carton's
    edge: over the carton but not wholly inside. In the tote: not beyond its walls, with its middle below the rim.
    On the belt: over the carrying run, between the side rails. In the bin: inside it, or falling into it."""
    position, rotation = pose(sim, package.name)
    points = solid_points(PRODUCTS[package.code], position, rotation)
    if _within(points, station.carton, station.carton_inner, INSIDE) and L.TABLE_TOP < position[2] and points[:, 2].max() <= station.carton_rim_z + INSIDE:
        return CARTON
    if _within(position[None, :], station.carton, station.carton_inner, L.BOARD) and position[2] > L.TABLE_TOP:
        return CARTON_EDGE
    if _within(points, tote_pose(sim, station), L.TOTE_INNER, L.TOTE_WALL) and L.TOTE_STAND < position[2] < L.TOTE_RIM_Z:
        return TOTE
    if station.belt is not None:
        x, y, z = position
        if x <= B.HEAD_X and abs(y - B.Y) <= B.WIDTH / 2 and B.TOP < z < B.TOP + 0.30:
            return BELT
        (bx, by), (sx, sy), _ = B.BIN
        if abs(x - bx) < sx / 2 and abs(y - by) < sy / 2 and z < B.TOP + 0.05:
            return BIN
    return ELSEWHERE


def touched(sim: Sim) -> dict[int, set[int]]:
    """Body id -> the gripper's geoms that touch it."""
    on_hand, bodies, found = sim.state.robot._on_hand, sim.model.geom_bodyid, {}
    for c in sim.data.contact[: sim.data.ncon]:
        for hand, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if on_hand[hand] and not on_hand[other]:
                found.setdefault(int(bodies[other]), set()).add(int(hand))
    return found
