"""pick: packages seen from above, for laying them out in the tote and on the belt. An outline is the convex
polygon a standing or lying package covers; the sampler keeps outlines apart, or brings two of them together until
they touch."""

import math

import numpy as np

from .catalogue import Product
from .shapes import UPRIGHT, half_sizes

ROUND_CORNERS = 16


def outline(product: Product, lie: str, x: float, y: float, yaw: float) -> np.ndarray:
    """The corners, counter-clockwise, of what the package covers when it stands or lies at (x, y) turned by yaw."""
    half = half_sizes(product)
    if product.round and lie == UPRIGHT:
        angles = np.arange(ROUND_CORNERS) * 2 * math.pi / ROUND_CORNERS
        return np.column_stack([x + half[0] * np.cos(angles), y + half[0] * np.sin(angles)])
    a, b = (half[2], half[0]) if product.round else (half[0], half[1] if lie == UPRIGHT else half[2])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * u - s * v, y + s * u + c * v] for u, v in ((a, b), (-a, b), (-a, -b), (a, -b))])


def length_along(product: Product, lie: str) -> float:
    """m the package covers along its own long axis."""
    half = half_sizes(product)
    return float(2 * (half[0] if lie == UPRIGHT or not product.round else half[2]))


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for normal in np.column_stack([edges[:, 1], -edges[:, 0]]):
            if (a @ normal).max() < (b @ normal).min() or (b @ normal).max() < (a @ normal).min():
                return False
    return True


def _to_segments(points: np.ndarray, polygon: np.ndarray) -> float:
    """The least distance from any of the points to the polygon's edges."""
    start, edge = polygon, np.roll(polygon, -1, axis=0) - polygon
    offset = points[:, None, :] - start[None, :, :]
    share = np.clip((offset * edge).sum(-1) / (edge * edge).sum(-1), 0.0, 1.0)
    return float(np.linalg.norm(offset - share[..., None] * edge, axis=-1).min())


def gap(a: np.ndarray, b: np.ndarray) -> float:
    """m between two outlines; negative when they overlap."""
    if _overlap(a, b):
        return -1.0
    return min(_to_segments(a, b), _to_segments(b, a))


def apart(a: np.ndarray, b: np.ndarray, room: float) -> bool:
    """The two outlines are at least `room` from each other."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    reach = np.linalg.norm(a - ca, axis=1).max() + np.linalg.norm(b - cb, axis=1).max()
    return bool(np.linalg.norm(ca - cb) - reach >= room) or gap(a, b) >= room


def inside(polygon: np.ndarray, half: tuple[float, float], margin: float) -> bool:
    """The outline lies inside a rectangle about the origin, `margin` from its sides."""
    return bool((np.abs(polygon[:, 0]) <= half[0] - margin).all() and (np.abs(polygon[:, 1]) <= half[1] - margin).all())
