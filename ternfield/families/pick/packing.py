"""pick: where the reference sets a held package down in the order carton. It looks at the carton as it stands
(the simulator stands for the person's eyes), tries places on a grid with the tool turned along and across the
carton, and takes the lowest place where the package comes to lie inside the walls on an even support and the
open gripper is clear of the walls and of what is in the carton already."""

import math

import mujoco
import numpy as np

from ternfield.sim import Sim

from . import grasp
from . import layout as L
from .catalogue import PRODUCTS
from .shapes import surface_points, underside_points

GRID = 0.02  # m between the places tried
WALL_ROOM = 0.008  # m kept between the package and the carton's walls
ROOM = 0.006  # m the package's outline is grown by when what lies under it is looked for
ABOVE = (0.006, 0.03, 0.06, 0.10)  # m above its support the package is let go: the first that the arm can reach
EVEN = 0.004  # m: a support whose high and low points differ by less counts as even
RAY_FROM = 0.05  # m above the carton's rim the look downward starts


def support(sim: Sim, points: np.ndarray, rim_z: float) -> np.ndarray:
    """The height of what lies under each point: the first surface a ray downward from above the rim meets."""
    geom, down = np.zeros(1, dtype=np.int32), np.array([0.0, 0.0, -1.0])
    top = rim_z + RAY_FROM
    heights = []
    for x, y, _ in points:
        distance = mujoco.mj_ray(sim.model, sim.data, np.array([x, y, top]), down, None, 1, -1, geom)
        heights.append(top - distance if distance >= 0.0 else 0.0)
    return np.array(heights)


def place(sim: Sim, station, package, in_hand: tuple[np.ndarray, np.ndarray], width: float, in_carton: list, reachable):
    """The tool pose at which to let the held package go: (position, rotation) in the world, or None when no
    place is free. `in_hand` is the package's position and rotation in the tool's frame; `in_carton` holds the
    packages that lie in the carton, each as product, position and rotation; `reachable(position, rotation)` says
    whether the arm can stand there. A place just above the support is taken if there is one, else the package
    is let go from higher up."""
    product, carton, walls = PRODUCTS[package.code], station.carton, station.carton_walls()
    offset, turned = in_hand
    half_x, half_y = station.carton_inner
    spots = []
    for quarter in range(4):
        angle = carton.yaw + quarter * math.pi / 2
        tool = grasp.tool_rotation((math.cos(angle), math.sin(angle)))
        rotation = tool @ turned
        for u in np.arange(-half_x + GRID, half_x - GRID / 2, GRID):
            for v in np.arange(-half_y + GRID, half_y - GRID / 2, GRID):
                x, y = carton.to_world(float(u), float(v))
                corners = surface_points(product, (x, y, 0.0), rotation)
                if not _inside(corners, carton, (half_x - WALL_ROOM, half_y - WALL_ROOM)):
                    continue
                under = support(sim, underside_points(product, (x, y, 0.0), rotation, ROOM), station.carton_rim_z)
                uneven = float(under.max() - under.min()) > EVEN
                z = float(under.max()) - float(corners[:, 2].min())
                key = (uneven, round(z + float(corners[:, 2].max()), 3), quarter, round(float(u), 3), round(float(v), 3))
                spots.append((key, np.array([x, y, z]) - tool @ offset, tool))
    spots.sort(key=lambda spot: spot[0])
    for above in ABOVE:
        for _, tcp, tool in spots:
            tcp = tcp + [0.0, 0.0, above]
            if grasp.fits(tcp, tool, width + grasp.OPEN_BEYOND, in_carton, (walls,)) and reachable(tcp, tool):
                return tcp, tool
    return None


def _inside(points: np.ndarray, carton, half: tuple[float, float]) -> bool:
    c, s = math.cos(carton.yaw), math.sin(carton.yaw)
    dx, dy = points[:, 0] - carton.x, points[:, 1] - carton.y
    return bool((np.abs(c * dx + s * dy) <= half[0]).all() and (np.abs(-s * dx + c * dy) <= half[1]).all())
