"""shop: where the things stand that this family adds to the cnc_tend machine shop, and what a seed may move.
World frame as in cnc_tend: origin on the floor under the robot's base axis, x from the robot into the machine,
y to the robot's left, z up. The robot's base frame has the same axes and its origin on top of the pedestal."""

import math

from ternfield.cells import mill_layout as C
from ternfield.general.cameras import FixedCamera

BASE = (0.0, 0.0, C.PEDESTAL_HEIGHT)  # the robot's base frame in the world
BASE_FRAME = (
    "The base frame has its origin at the centre of the robot's base, where the arm is bolted to its pedestal; z "
    "points up, x points straight ahead of the robot, away from the side the two fixed cameras stand on, and y "
    "points to the robot's left."
)
START_ARM = C.HOME_ARM  # where the arm stands when a job is given: tool pointing down in front of the robot

# The manual sliding door: a guard door on rollers in front of the machine's front sheet. A person slides such a
# door with one hand; guard-door guidance asks for no more than about 50 N. Rolling resistance 20 N, 18 kg.
DOOR_X = C.MACHINE_FRONT - 0.022  # middle of the door leaf
DOOR_HALF = 0.012
DOOR_KG = 18.0
DOOR_FRICTION_N = 20.0
DOOR_DAMPING = 10.0  # N s/m
DOOR_SHUT = 0.010  # m of travel: at or below, the interlock reads shut
DOOR_OPEN_SHARE = 0.9
HANDLE_STANDOFF = 0.050  # m from the leaf's face to the middle of the bar
HANDLE_BAR = (0.010, 0.010, 0.15)  # half sizes: a 20 mm square bar, 300 mm long, upright
HANDLE_FROM_EDGE = (0.05, 0.09)  # m from the leaf's leading edge, per seed: on the leading stile, which is 120 mm wide
HANDLE_Z = (1.10, 1.45)  # m above the floor to the bar's middle, per seed: between hip and chest of a person standing

# The button station: a box on the machine's front, to the right of the door, under the pendant.
STATION_X = C.MACHINE_FRONT - 0.030  # middle of the box, 60 mm deep
STATION_HALF = (0.030, 0.150, 0.075)
STATION_Y = (-0.74, -0.66)  # where a seed may put its middle
STATION_Z = (1.12, 1.18)  # clear of what stands on the table in front of it, and under the pendant
BUTTON_PITCH = 0.085
BUTTON_DROP = 0.028  # the buttons sit this far below the middle of the box, the legend plates above them
BUTTONS = ("start", "vise", "estop")
BUTTON_RADIUS = {"start": 0.015, "vise": 0.015, "estop": 0.020}
BUTTON_COLOUR = {"start": (0.10, 0.62, 0.22), "vise": (0.08, 0.08, 0.09), "estop": (0.80, 0.08, 0.06)}
LEGEND = {"start": "CYCLE\nSTART", "vise": "VISE", "estop": "E-STOP"}
LEGEND_HALF = (0.036, 0.024)
BUTTON_PROUD = 0.012  # the plunger's face stands this far out of the box
BUTTON_TRAVEL = 0.005  # to the hard stop
BUTTON_PRESSED = 0.003
BUTTON_SPRING = 1000.0  # N/m
BUTTON_PRELOAD = 0.005  # m: 5 N at rest, 8 N where it switches, 10 N at the stop

# Trays: two by two pockets, as in cnc_tend; a seed shifts and turns them a little.
TRAY_SHIFT = 0.03
TRAY_YAW = math.radians(4.0)
POCKETS = 4
# A pocket is a part nest: a few millimetres of room around the part at the floor, a short straight wall, and above
# it a lead-in that guides a part set down a little off.
POCKET_CLEAR = 0.003  # m of room on each side of a centred part at the floor
POCKET_WALL = 0.004  # m of straight wall above the floor
LEAD_IN = (0.0046, 0.008)  # m the lead-in widens the pocket on each side, and its height: 30 degrees from the vertical
CYCLE_S = 120.0

CAMERAS = (
    FixedCamera("cam_left", "on a stand behind the robot to its left, at head height", (-0.70, 0.80, 0.95), (0.70, -0.25, 0.12), 62.0),
    FixedCamera("cam_right", "on a stand behind the robot to its right, at head height", (-0.70, -0.80, 0.95), (0.70, 0.25, 0.12), 62.0),
)
