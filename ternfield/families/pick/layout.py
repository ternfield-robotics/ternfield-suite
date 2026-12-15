"""pick: where the things of the pick station stand, and what a seed may move. World frame: origin on the floor
under the robot's base axis, x straight ahead of the robot, y to its left, z up. The robot's base frame has the same
axes and its origin on top of the pedestal."""

import math

from ternfield.cells import mill_layout as C
from ternfield.general.cameras import FixedCamera

BASE = (0.0, 0.0, C.PEDESTAL_HEIGHT)  # the robot's base frame in the world
BASE_FRAME = (
    "The base frame has its origin at the centre of the robot's base, where the arm is bolted to its pedestal; z "
    "points up, x points straight ahead of the robot, away from the side the two fixed cameras stand on, and y "
    "points to the robot's left."
)
CARRY_Z = 1.28  # m above the floor: the tool centre point when the reference carries a package from the tote to the carton
START_ARM = C.HOME_ARM  # where the arm stands when a job is given: tool pointing down in front of the robot

# The stock tote: a 600 x 400 x 220 mm Euro container on a stand in front of the robot, its long side across.
TOTE = (0.68, 0.0)  # middle, before a seed shifts it
TOTE_OUTER = (0.400, 0.600, 0.220)  # along x, along y, height
TOTE_WALL = 0.016  # with the rim's hollow section
TOTE_FLOOR = 0.008
TOTE_STAND = 0.55  # top of the stand: the tote's underside
TOTE_SHIFT = 0.02  # m either way, per seed
TOTE_YAW = math.radians(4.0)

# The order carton: an open corrugated shipping box, 400 x 300 x 250 mm, on the packing table on the robot's right.
# Every package of the catalogue can stand upright in it below the rim.
TABLE = ((0.16, -0.86), (1.10, 0.70))  # middle, size
TABLE_TOP = 0.72
CARTON = (0.25, -0.74)  # middle, before a seed shifts it
CARTON_OUTER = (0.400, 0.300, 0.250)
BOARD = 0.005  # single-wall corrugated board
CARTON_SHIFT = 0.02
CARTON_YAW = math.radians(5.0)

# pick_pack: the small cartons the packing table stocks for orders of a few boxes, outside length and width, the
# smallest floor first. Each comes 65 and 75 mm high. They stand where the order carton of the other jobs stands.
PACK_CARTONS = (
    (0.300, 0.220), (0.320, 0.220), (0.350, 0.220), (0.330, 0.250), (0.350, 0.250), (0.400, 0.220),
    (0.380, 0.250), (0.450, 0.220), (0.400, 0.250), (0.350, 0.300), (0.450, 0.250), (0.400, 0.300),
)  # fmt: skip
PACK_HEIGHTS = (0.065, 0.075)

CAMERAS = (
    FixedCamera("cam_left", "on a stand behind the robot to its left, at head height", (-1.25, 1.45, 1.15), (0.35, 0.10, -0.15), 58.0),
    FixedCamera("cam_right", "on a stand behind the robot to its right, at head height", (-0.80, -1.30, 1.10), (0.40, -0.20, -0.15), 58.0),
)


def inner(outer: tuple[float, float, float], wall: float) -> tuple[float, float]:
    """Half the inside length and width of a container."""
    return outer[0] / 2 - wall, outer[1] / 2 - wall


TOTE_INNER = inner(TOTE_OUTER, TOTE_WALL)
TOTE_FLOOR_Z = TOTE_STAND + TOTE_FLOOR
TOTE_RIM_Z = TOTE_STAND + TOTE_OUTER[2]
CARTON_INNER = inner(CARTON_OUTER, BOARD)
CARTON_FLOOR_Z = TABLE_TOP + BOARD
CARTON_RIM_Z = TABLE_TOP + CARTON_OUTER[2]
