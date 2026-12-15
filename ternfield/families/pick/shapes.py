"""pick: a package as a solid. A carton is a box with its length along the body's x, its width along y and its
height along z; a can or bottle is a cylinder along the body's z, base down, with the body's origin at half its
height with the cap. Where a package is: the position of that origin and a rotation matrix, in the world."""

import math

import numpy as np

from .catalogue import Product

UPRIGHT, SIDE = "upright", "side"
FLAT = 0.97  # cosine: an axis this near the vertical counts as vertical
RIM_POINTS = 8
SOLID_POINTS = 24


def half_sizes(product: Product) -> np.ndarray:
    """Half the extents along the body's axes."""
    if product.round:
        radius = product.design.size[0] / 2
        return np.array([radius, radius, product.height / 2])
    return np.array(product.design.size) / 2


def turn_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation(product: Product, lie: str, yaw: float, roll: float = 0.0) -> np.ndarray:
    """How a package is turned when it stands upright or lies on its side. A carton on its side lies on a long
    side, its length along `yaw`; a can or bottle on its side points its cap along `yaw` and is rolled by `roll`."""
    if lie == UPRIGHT:
        return turn_z(yaw)
    if product.round:
        return turn_z(yaw) @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]) @ turn_z(roll)
    return turn_z(yaw) @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def resting_height(product: Product, lie: str) -> float:
    """m from what a package rests on to its origin."""
    half = half_sizes(product)
    return float(half[2] if lie == UPRIGHT else half[0] if product.round else half[1])


def surface_points(product: Product, position, rotation_matrix) -> np.ndarray:
    """Points that bound the package: a carton's corners, the rims of a can's or bottle's two ends."""
    half = half_sizes(product)
    if product.round:
        angles = np.arange(RIM_POINTS) * 2 * math.pi / RIM_POINTS
        ring = np.column_stack([half[0] * np.cos(angles), half[0] * np.sin(angles)])
        local = np.array([[x, y, z] for z in (-half[2], half[2]) for x, y in ring])
    else:
        local = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * half
    return np.asarray(position) + local @ np.asarray(rotation_matrix).T


def solid_points(product: Product, position, rotation_matrix) -> np.ndarray:
    """Points on the solid a package collides with: a carton's corners; for a can or bottle the two ends of its
    body and the top of its cap, which is narrower than the body."""
    if not product.round:
        return surface_points(product, position, rotation_matrix)
    design = product.design
    radius, body_height, height = design.size[0] / 2, design.size[1], design.size[2]
    rings = ((radius, -height / 2), (radius, -height / 2 + body_height), (design.cap_diameter / 2, height / 2))
    angles = np.arange(SOLID_POINTS) * 2 * math.pi / SOLID_POINTS
    local = np.array([[r * math.cos(a), r * math.sin(a), z] for r, z in rings for a in angles])
    return np.asarray(position) + local @ np.asarray(rotation_matrix).T


def holds(product: Product, position, rotation_matrix, points: np.ndarray, margin: float) -> np.ndarray:
    """Which of the points lie inside the package grown by `margin`."""
    local = (points - np.asarray(position)) @ np.asarray(rotation_matrix)
    half = half_sizes(product) + margin
    if product.round:
        return (np.hypot(local[:, 0], local[:, 1]) < half[0]) & (np.abs(local[:, 2]) < half[2])
    return np.all(np.abs(local) < half, axis=1)


def underside_points(product: Product, position, rotation_matrix, grown: float) -> np.ndarray:
    """Points spread over what the package covers seen from above, grown by `grown` all round, at the height of
    its middle: for asking what lies under it."""
    half = half_sizes(product) + grown
    rotation_matrix = np.asarray(rotation_matrix)
    if product.round:
        steps = np.linspace(-1.0, 1.0, 7)
        local = np.array([[a * half[0], b * half[1], c * half[2]] for a in steps for b in steps for c in steps if a * a + b * b <= 1.0])
    else:  # a grid over the two axes that lie most level
        steps = np.linspace(-1.0, 1.0, 7)
        up = int(np.argmax(np.abs(rotation_matrix[2])))
        grid = np.array([[a, b, 0.0] for a in steps for b in steps])
        local = np.roll(grid, up - 2, axis=1) * half
    points = np.asarray(position) + local @ rotation_matrix.T
    points[:, 2] = position[2]
    return points
