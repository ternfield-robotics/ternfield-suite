"""pick: where the two-finger gripper can take a package from above. Used by the sampler, which promises that every
ordered package in the tote can be gripped as the job starts, and by the reference, which looks for the grip in the
scene as it stands. A grip is a place for the tool centre point and the horizontal direction the fingers close in;
it fits when the open fingers, the hand and the wrist touch no other package and no wall on the way down."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .catalogue import Product
from .shapes import FLAT, half_sizes, holds

MAX_WIDTH = 0.078  # m: the widest thing the 85 mm stroke takes with room to come down around it
PAD_REACH = 0.022  # m from the tool centre point to below the pads' tips
BELOW_TOP = 0.025  # m from a carton's top to the tool centre point
BELOW_SHOULDER = 0.030  # m from the top of a can's or bottle's body to the tool centre point, at most
WALL = 0.044  # m: no container's wall is thicker
PALM_DEPTH = 0.045  # m from the tool centre point back to where the hand's linkage closes the space between the fingers
ROUND_DIRECTIONS = 8
LYING = 0.2  # cosine: a can whose axis is this near the horizontal lies
ROOM = 0.004  # m kept between the gripper and what it must not touch
GRID = 0.008  # m between the points a gripper part is checked at
OPEN_BEYOND = 0.020  # m the fingers are opened wider than the package before coming down


@dataclass(frozen=True)
class Grip:
    position: tuple[float, float, float]  # of the tool centre point, world
    closing: tuple[float, float]  # unit vector: the tool's x axis
    width: float  # m between the pads when they hold the package


@dataclass(frozen=True)
class Walls:
    """An open container: the gripper may be inside it or above its rim."""

    x: float
    y: float
    yaw: float
    inner: tuple[float, float]  # half the inside length and width
    rim: float  # z of the top edge


def grips(product: Product, position, rotation) -> list[Grip]:
    """The grips from above on a package that stands or lies flat, the narrowest first; none when it leans."""
    position, rotation, half = np.asarray(position, float), np.asarray(rotation, float), half_sizes(product)
    if product.round:
        return _round_grips(product, position, rotation, half)
    up = int(np.argmax(np.abs(rotation[2])))
    if abs(rotation[2, up]) < FLAT:
        return []
    top, bottom = position[2] + half[up], position[2] - half[up]
    height = max(top - BELOW_TOP, bottom + PAD_REACH)
    found = []
    for axis in sorted((a for a in range(3) if a != up), key=lambda a: half[a]):
        if 2 * half[axis] <= MAX_WIDTH:
            found.append(Grip((position[0], position[1], height), _level(rotation[:, axis]), float(2 * half[axis])))
    return found


def _round_grips(product: Product, position, rotation, half) -> list[Grip]:
    axis, width = rotation[:, 2], float(2 * half[0])
    body = product.design.size[1]
    if abs(axis[2]) >= FLAT:  # standing: the cap must end before the palm if it is up; below the base if it stands on its cap
        cap = 2 * half[2] - body
        top, below = (position[2] - half[2] + body, PALM_DEPTH - cap) if axis[2] > 0 else (position[2] + half[2], BELOW_SHOULDER)
        height = top - min(max(below, 0.008), BELOW_SHOULDER, 0.3 * body)
        angles = [k * math.pi / ROUND_DIRECTIONS for k in range(ROUND_DIRECTIONS)]
        return [Grip((position[0], position[1], height), (math.cos(a), math.sin(a)), width) for a in angles]
    if abs(axis[2]) > LYING:
        return []
    middle = position + axis * (body / 2 - half[2])  # of the body without the cap
    height = max(middle[2], middle[2] - half[0] + PAD_REACH)
    across = _level(np.cross([0.0, 0.0, 1.0], axis))
    return [Grip((middle[0], middle[1], height), across, width)]


def _level(vector) -> tuple[float, float]:
    length = math.hypot(vector[0], vector[1])
    return (float(vector[0] / length), float(vector[1] / length))


def tool_rotation(closing) -> np.ndarray:
    """The tool pointing straight down with its x axis, along which the fingers close, in the direction given."""
    cx, cy = closing
    return np.array([[cx, cy, 0.0], [cy, -cx, 0.0], [0.0, 0.0, -1.0]])


def opening(grip: Grip) -> float:
    """m the fingers are opened to before they come down around the package."""
    return min(0.085, grip.width + OPEN_BEYOND)


def _block(x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> np.ndarray:
    axes = [np.linspace(lo, hi, max(2, math.ceil((hi - lo) / GRID) + 1)) for lo, hi in (x, y, z)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


@lru_cache(maxsize=64)
def gripper_points(open_to: float) -> np.ndarray:
    """Points that fill the open gripper, the wrist camera and the wrist, in the tool frame (origin at the tool
    centre point, z toward the fingertips, x across the fingers). Sizes measured on the model at 85, 60 and 40 mm."""
    half = open_to / 2
    parts = []
    for side in (-1.0, 1.0):
        tip = sorted((side * (half + 0.001), side * (half + 0.016)))
        link = sorted((side * min(half, 0.070), side * 0.076))
        parts += [_block(tip, (-0.012, 0.012), (-0.030, 0.020)), _block(link, (-0.019, 0.019), (-0.100, -0.020))]
    parts.append(_block((-0.040, 0.040), (-0.038, 0.038), (-0.170, -0.100)))  # the hand
    parts.append(_block((-0.050, 0.050), (-0.050, 0.050), (-0.320, -0.170)))  # the flange and the last wrist link
    parts.append(_block((-0.022, 0.022), (-0.100, -0.055), (-0.150, -0.100)))  # the wrist camera
    return np.vstack(parts)


def clear(points: np.ndarray, others, walls: tuple[Walls, ...], room: float) -> bool:
    """None of the points is within `room` of a package (each a product, a position and a rotation) or of a
    container's wall. A point is past a wall when it is above the rim, inside the container or outside it."""
    for product, place, turned in others:
        if holds(product, place, turned, points, room).any():
            return False
    for wall in walls:
        c, s = math.cos(wall.yaw), math.sin(wall.yaw)
        dx, dy = points[:, 0] - wall.x, points[:, 1] - wall.y
        along, across = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)
        low = points[:, 2] < wall.rim + room
        inside = (along < wall.inner[0] - room) & (across < wall.inner[1] - room)
        beside = (along > wall.inner[0] + WALL + room) | (across > wall.inner[1] + WALL + room)
        if (low & ~inside & ~beside).any():
            return False
    return True


def fits(position, rotation, open_to: float, others, walls: tuple[Walls, ...] = (), room: float = ROOM) -> bool:
    """The gripper, open to `open_to` with its tool centre point at `position` and turned as `rotation`, is clear
    of the other packages and of the containers' walls."""
    points = np.asarray(position, float) + gripper_points(open_to) @ np.asarray(rotation, float).T
    return clear(points, others, walls, room)


def free_grips(product: Product, position, rotation, others, walls: tuple[Walls, ...] = (), room: float = ROOM):
    """The grips on the package that fit, each with the tool's rotation: (grip, rotation). A grip is tried both
    ways round, since the wrist camera sits on one side of the hand."""
    for grip in grips(product, position, rotation):
        for way in (1.0, -1.0):
            turned = tool_rotation((way * grip.closing[0], way * grip.closing[1]))
            if fits(grip.position, turned, opening(grip), others, walls, room):
                yield grip, turned


def free_grip(product: Product, position, rotation, others, walls: tuple[Walls, ...] = ()):
    """The first grip on the package that fits, with the tool's rotation, or None."""
    return next(free_grips(product, position, rotation, others, walls), None)
