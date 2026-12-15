"""fry: every size and place of the fry station. SI units. World frame: origin on the floor under the robot's
base axis, x from the robot to the fryer and the wall behind it, y to the robot's left, z up. The robot's base
frame has the same axes and its origin on top of the pedestal. The fryer has a frame of its own (`FRYER`): origin
on the floor under the middle of the cabinet's front, x to its back, z up. A basket's frame has its origin in the
middle of the underside of its floor, x along the basket to the hook, z up; the handle is at its -x end."""

import math

from ternfield.cells import mill_layout as C
from ternfield.general.cameras import FixedCamera

BASE = (0.0, 0.0, C.PEDESTAL_HEIGHT)  # the robot's base frame in the world
START_ARM = C.HOME_ARM  # where the arm stands when a job is given: tool pointing down in front of the robot

# The fryer: a gas floor fryer of the 40 to 50 lb class with one 14 x 14 in frying area.
FRYER = (0.75, 0.0)  # world x, y of the fryer frame's origin
CABINET = (0.876, 0.397)  # depth (x) and width (y): 34 1/2 x 15 5/8 in
RIM = 0.864  # working height: the top of the vat's rim, 34 in
FLUE_TOP = 1.172  # 46 1/8 in
VAT_X = (0.200, 0.556)  # front and back wall of the frying area
VAT_HALF_Y = 0.178
FLUE_X = 0.640  # the flue's front face; between it and the vat a strip of deck
OIL_BELOW_RIM = 0.060
COOK_DEPTH = 0.100  # the basket support is this far under the oil's surface
OIL_Z = RIM - OIL_BELOW_RIM
SUPPORT_Z = OIL_Z - COOK_DEPTH
LEGS = 0.150  # the cabinet stands on legs this high
# The basket hanger: a plate of bent sheet hung on the flue's front; its upper edge is the rail.
HANGER_X = VAT_X[1] + 0.030  # the plate's front face
HANGER_THICK = 0.005
RAIL_ABOVE_RIM = 0.200
RAIL_Z = RIM + RAIL_ABOVE_RIM
# The controller on the cabinet's front: a panel under the front deck that leans back, a display and two buttons.
PANEL_DEG = 65.0  # from the horizontal
PANEL_Z = (0.720, 0.840)  # its lower and upper edge
PANEL_LENGTH = (PANEL_Z[1] - PANEL_Z[0]) / math.sin(math.radians(PANEL_DEG))
PANEL_RUN = PANEL_LENGTH * math.cos(math.radians(PANEL_DEG))  # how far back the upper edge is
BUTTON_Y = 0.135  # the LEFT button is this far to the operator's left of the panel's middle, RIGHT as far to the right
BUTTON_RADIUS = 0.014
BUTTON_PROUD = 0.010
BUTTON_TRAVEL = 0.005
BUTTON_PRESSED = 0.003
BUTTON_SPRING = 1000.0  # N/m
BUTTON_PRELOAD = 0.005  # m: 5 N at rest, 8 N where it switches, 10 N at the stop
DISPLAY_HALF = (0.085, 0.024)
LEFT, RIGHT = "left", "right"
SIDES = (LEFT, RIGHT)
TIMER_S = {LEFT: 210.0, RIGHT: 330.0}  # programmed: 3:30 and 5:30

# A twin fryer basket: 13 1/4 x 6 1/2 x 5 7/8 in.
BASKET = (0.337, 0.165, 0.149)  # length, width, height
BASKET_PLATE = 0.004  # the plates a basket touches with, inside its outline
BASKET_KG = 1.2
FOOT = 0.004  # radius of the four feet under the floor
FOOT_PROUD = 0.001
# The handle, 11 in: a riser of two rods from the front's upper edge, a level stretch, and the coated grip.
HANDLE_RISER = (0.057, 0.082)  # how far forward and how far up the riser goes: 100 mm of rod
HANDLE_LEVEL = 0.055
GRIP = (0.125, 0.028, 0.014)  # the PVC-coated grip: length, width, thickness
GRIP_X = -(BASKET[0] / 2 + HANDLE_RISER[0] + HANDLE_LEVEL + GRIP[0] / 2)  # its middle, in the basket's frame
GRIP_Z = BASKET[2] + HANDLE_RISER[1]
GRIP_FRICTION = (1.0, 0.005, 0.0001)
# The hook on the far end: a strip that rises from the end's upper edge, goes over the rail and comes down behind it.
HOOK_RISE = 0.045
HOOK_SLOT = 0.014  # between the basket's end and the lip
HOOK_LIP = 0.025  # how far the lip comes down
HOOK_FLARE = math.radians(25.0)  # the lip leans outward
HOOK_HALF_Y = 0.030
HOOK_THICK = 0.004
HANG_Z = RAIL_Z - HOOK_RISE + HOOK_THICK - BASKET[2]  # height of a hanging basket's floor: 12 mm above the rim
HANG_X = HANGER_X - BASKET[0] / 2  # fryer x of a hanging basket's middle
SEAT_X = (VAT_X[0] + VAT_X[1]) / 2
SEAT_Y = (2 * VAT_HALF_Y - 2 * BASKET[1]) / 3 / 2 + BASKET[1] / 2  # the two baskets and three equal gaps fill the vat
STEEL_FRICTION = (0.4, 0.005, 0.0001)

# Product: frozen breaded pieces. Size (m), mass (kg), pieces in a basket, and the window of seconds under the oil.
NUGGETS, TENDERS = "nuggets", "tenders"
PRODUCTS = (NUGGETS, TENDERS)
PIECE = {NUGGETS: (0.045, 0.032, 0.016), TENDERS: (0.090, 0.035, 0.018)}
PIECE_KG = {NUGGETS: 0.018, TENDERS: 0.040}
PIECES = 12
WINDOW_S = {NUGGETS: (180.0, 240.0), TENDERS: (300.0, 360.0)}
DRAIN_S = (5.0, 10.0)
OIL_F = 350
PIECE_FRICTION = (0.6, 0.005, 0.0001)
# A piece's colour by its seconds under the oil: frozen, golden from the window's start to its end, then dark.
FROZEN, GOLDEN, DARK = (0.93, 0.86, 0.70), (0.74, 0.54, 0.27), (0.24, 0.13, 0.06)
DARK_AFTER = 1.5  # dark brown at this many times the window's end

# The holding station: a counter beside the fryer, to the robot's right, with two full-size steam table pans
# under a heat lamp.
PAN = (0.527, 0.325, 0.065)  # 20 3/4 x 12 3/4 in, 2 1/2 in deep; its long side runs away from the robot
PAN_WALL = 0.003
PAN_RIM = 0.012  # the flange around the opening
WALL_X = FRYER[0] + CABINET[0] + 0.024  # the tiled wall behind the line
SPARE_FRYER = (FRYER[0], FRYER[1] + CABINET[1] + 0.008)  # the second fryer, to the robot's left
COUNTER_TOP = RIM - PAN[2]  # the pans stand on it, their rims at the fryer's working height
COUNTER_X = (FRYER[0], WALL_X)
COUNTER_Y = (-1.000, -0.215)
PAN_X = (FRYER[0] + 0.300, FRYER[0] + 0.340)  # where a seed may stand a pan: its middle
PAN_Y = ((-0.415, -0.395), (-0.775, -0.755))  # the pan next to the fryer and the far one
LAMP_Z = 1.52  # the heat lamp's underside

BASE_FRAME = (
    "The base frame has its origin at the centre of the robot's base, where the arm is bolted to its pedestal; z "
    "points up, x points straight ahead of the robot, to the fryer and the wall behind it, and y points to the "
    "robot's left."
)
WORKPLACE = (
    f"The workplace, as its installer measured it. The robot stands at the fry station of a kitchen, in front of a "
    f"floor fryer, where the cook would stand. The robot's base is {BASE[2]:g} m above the floor. The fryer's "
    f"cabinet is {CABINET[1] * 1000:g} mm wide and {CABINET[0] * 1000:g} mm deep, its working height (the rim of "
    f"the vat) is {RIM * 1000:g} mm above the floor and the top of its flue {FLUE_TOP * 1000:g} mm; its front is "
    f"{FRYER[0]:g} m ahead of the base. The frying area is {2 * VAT_HALF_Y * 1000:g} mm square and takes two "
    f"baskets side by side; the oil's surface is {OIL_BELOW_RIM * 1000:g} mm under the rim, and a basket in the vat "
    f"stands on a support {COOK_DEPTH * 1000:g} mm under the surface. Behind the vat, on the flue, is the basket "
    f"hanger: a rail across the fryer, above the rim, on which a basket hangs by the "
    f"hook on its far end, clear of the oil. A basket is {BASKET[0] * 1000:g} mm long, {BASKET[1] * 1000:g} mm wide "
    f"and {BASKET[2] * 1000:g} mm high and weighs {BASKET_KG:g} kg empty; its handle is "
    f"{(math.hypot(*HANDLE_RISER) + HANDLE_LEVEL + GRIP[0]) * 1000:.0f} mm long and ends in a coated grip "
    f"{GRIP[0] * 1000:g} mm long, {GRIP[1] * 1000:g} mm wide and {GRIP[2] * 1000:g} mm thick, which lies level, "
    f"{HANDLE_RISER[1] * 1000:g} mm above the basket's upper edge, when the basket stands level. A basket holds "
    f"{PIECES} pieces: nuggets of about {PIECE[NUGGETS][0] * 1000:g} x {PIECE[NUGGETS][1] * 1000:g} x "
    f"{PIECE[NUGGETS][2] * 1000:g} mm and {PIECE_KG[NUGGETS] * 1000:g} g, or tenders of about "
    f"{PIECE[TENDERS][0] * 1000:g} x {PIECE[TENDERS][1] * 1000:g} x {PIECE[TENDERS][2] * 1000:g} mm and "
    f"{PIECE_KG[TENDERS] * 1000:g} g. The fryer's controller is on the front of the cabinet under the vat, on a "
    f"panel that leans back {90 - PANEL_DEG:g} degrees from the vertical: a display and two timer buttons, LEFT and "
    f"RIGHT; a press starts that side's countdown ({int(TIMER_S[LEFT] // 60)}:{int(TIMER_S[LEFT] % 60):02d} left, "
    f"{int(TIMER_S[RIGHT] // 60)}:{int(TIMER_S[RIGHT] % 60):02d} right), a second press cancels it, and at zero the "
    f"display shows DONE for that side until its button is pressed. To the robot's right of the fryer is the "
    f"holding station: a counter with two steam table pans side by side under a heat lamp, each "
    f"{PAN[0] * 1000:g} mm long (away from the robot), {PAN[1] * 1000:g} mm wide and {PAN[2] * 1000:g} mm deep, "
    f"their rims at the fryer's working height, each with a label on its front edge. The heat lamp's underside is "
    f"{LAMP_Z:g} m above the floor. To the robot's left of the fryer stands a second fryer that is not in use."
)

CAMERAS = (
    FixedCamera("cam_fryer", "on a rod from the ceiling above the fryer's front, looking down into the vat and at the basket hanger", (FRYER[0] - 0.10, 0.10, 1.12), (FRYER[0] + 0.38, 0.0, 0.14), 52.0),
    FixedCamera("cam_station", "on a rod from the ceiling before the holding station, looking down at the pans and the wall behind them", (FRYER[0] - 0.45, -0.58, 0.95), (FRYER[0] + 0.40, -0.58, 0.15), 55.0),
    FixedCamera("cam_panel", "on a rod from the ceiling to the robot's left, before the second fryer, looking at the fryer's front and its controller", (FRYER[0] - 0.70, 0.85, 0.45), (FRYER[0] + 0.04, 0.0, -0.02), 22.0),
)  # fmt: skip
