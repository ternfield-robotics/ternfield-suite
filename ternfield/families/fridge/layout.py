"""fridge: where everything stands, as numbers. The world frame is the robot frame (ternfield/general/dual_model.py):
origin on the floor midway between the arm bases, x forward, y to the robot's left, z up. The cooler has a frame of
its own, the cabinet frame: origin on the floor under the front right corner of the cabinet's body (seen from the
front), x into the cabinet, y along the front towards the handle side, z up.

Sizes are those of single-door glass merchandisers of about 12 cu ft (340 l): 0.6 to 0.65 m wide, 0.6 m deep, 1.6 to
2.0 m high, four shelves. Where the robot, the cart and the cooler stand follows from the reach of the arms; see
docs/families/fridge.md, "Geometry"."""

import math
from dataclasses import dataclass

import numpy as np

WIDTH, DEPTH, HEIGHT = 0.63, 0.555, 1.60  # the body without the door; with the door 0.60 m deep
WALL, BACK_WALL = 0.035, 0.04
PLINTH = 0.26  # the compressor compartment under the door, with its grille
TOP_RAIL = 0.02
INNER_Y = (WALL, WIDTH - WALL)
INNER_DEPTH = DEPTH - BACK_WALL

SHELF_Z = (0.30, 0.62, 0.94, 1.26)  # the shelves' upper faces above the floor, the lowest first
SHELF_X = (0.025, 0.505)  # front and back edge
SHELF_THICK = 0.012
LANES = 3
LANE_WIDTH = (INNER_Y[1] - INNER_Y[0]) / LANES
DIVIDER = (0.004, 0.025)  # thickness and height of the wire dividers between lanes
FRONT_LIP = 0.010  # the wire at a shelf's front edge stands this high
RAIL = (0.006, 0.050)  # the label rail on a shelf's front edge: thickness and height; its top is the lip's
LABEL = (0.170, 0.046)  # a lane's label on the rail

DOOR_THICK = 0.045
DOOR_Z = (PLINTH + 0.005, HEIGHT - TOP_RAIL)
DOOR_WIDTH = WIDTH - 0.004
HINGE = (-DOOR_THICK / 2, 0.0)  # the hinge axis in the cabinet frame
DOOR_FRAME = 0.045  # the door's frame around the glass
DOOR_KG = 14.0
DOOR_STOP = math.radians(120.0)
# The self-closing hinge: a spring that is wound up further as the door opens, and a damper.
CLOSING_TORQUE = (1.3, 2.3)  # N m at shut and at 90 degrees: 2.3 and 4 N at the handle
DOOR_DAMPING = 1.9  # N m s/rad
GASKET_PULL = 15.0  # N at the handle to break the magnetic gasket away
GASKET_DEG = 2.0  # the gasket holds over the last degrees
HANDLE_Y = DOOR_WIDTH - 0.045  # the bar's axis, from the hinge side
HANDLE_OUT = 0.060  # the bar's axis in front of the door's face
HANDLE_Z = (0.62, 1.34)
HANDLE_RADIUS = 0.0125

# The cart with the crate of new stock, beside the robot's left arm. The crate is a 600 x 400 mm stacking crate
# with a low front and three dividers that make four rows; a row is taken from its open end, and holds three units,
# which is how far back the left hand reaches over the low front at every height of the lift.
CART_TOP = (0.70, 0.45, 0.80)  # length, width, height of the top above the floor
CRATE = (0.60, 0.40)
CRATE_WALL = (0.006, 0.05)  # thickness, height of back and side walls: under the open hand at a can
CRATE_FRONT = 0.035  # height of the front wall
CRATE_FLOOR = 0.006
ROWS = 4
ROW_UNITS = 3
ROW_WIDTH = (CRATE[0] - 2 * CRATE_WALL[0]) / ROWS

WALL_GAP = 0.05  # between the cooler's back and the wall
# The shop, in the cabinet frame (store.py): the cooler is the last of a row along the back wall, the others on its
# hinge side. The side wall beyond the cart and the wall across the aisle carry shelving; both stand where the
# shelving is out of the arms' reach: 1.7 m and more from either arm's base.
ROW_COOLERS = 3  # more coolers in the row
ROW_GAP = 0.05  # between two coolers of the row
SIDE_WALL = 3.0  # its y, beyond the handle side
END_WALL = 3.6  # the wall at the row's far end is at -y this far
AISLE_WALL = 3.1  # the wall across the aisle is at -x this far
CEILING = 2.7


@dataclass(frozen=True)
class Frame:
    """Where a thing stands on the floor in the robot frame: its origin and its turn about the vertical."""

    x: float
    y: float
    yaw: float

    def to_world(self, point) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        px, py, pz = point
        return np.array([self.x + c * px - s * py, self.y + s * px + c * py, pz])

    def to_local(self, point) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = point[0] - self.x, point[1] - self.y
        return np.array([c * dx + s * dy, -s * dx + c * dy, point[2]])


# Where they stand when the robot is parked exactly; an episode's seed shifts both a little (tasks.py).
# The robot stands in front of the handle side of the cooler, turned 45 degrees towards the hinge.
CABINET = Frame(0.77, 0.15, math.radians(45.0))
# The cart's frame: origin on the floor under the middle of its top, x along its long side, the crate's low front
# towards -y: it faces the left arm's shoulder, 0.46 m from it.
CART = Frame(-0.40, 0.93, math.radians(36.5))


def lane_y(lane: int) -> float:
    """The middle of a lane across the cabinet; lane 0 is at the hinge side."""
    return INNER_Y[0] + (lane + 0.5) * LANE_WIDTH


def door_point(angle: float, along: float, out: float, z: float) -> np.ndarray:
    """A point of the door in the cabinet frame with the door open by `angle`: `along` from the hinge towards the
    handle side, `out` in front of the door's outer face."""
    x = HINGE[0] - DOOR_THICK / 2 - out
    radial, normal = np.array([-math.sin(angle), math.cos(angle)]), np.array([math.cos(angle), math.sin(angle)])
    at = np.array(HINGE) + along * radial + (x - HINGE[0]) * normal
    return np.array([at[0], at[1], z])


def lane_bounds(lane: int) -> tuple[float, float]:
    """Between which y a unit in this lane stands: the faces of its dividers, or the cabinet's wall."""
    low = INNER_Y[0] + lane * LANE_WIDTH + (DIVIDER[0] / 2 if lane > 0 else 0.0)
    high = INNER_Y[0] + (lane + 1) * LANE_WIDTH - (DIVIDER[0] / 2 if lane < LANES - 1 else 0.0)
    return low, high


def row_of(x: float) -> int:
    """The row of the crate that a point at `x` of the cart's frame is in."""
    return int((x + CRATE[0] / 2 - CRATE_WALL[0]) // ROW_WIDTH)


def row_x(row: int) -> float:
    """The middle of a row of the crate along the cart's x."""
    return -CRATE[0] / 2 + CRATE_WALL[0] + (row + 0.5) * ROW_WIDTH


CRATE_FLOOR_Z = CART_TOP[2] + CRATE_FLOOR
CRATE_FRONT_Y = -CRATE[1] / 2 + CRATE_WALL[0]  # the inner face of the low front wall
