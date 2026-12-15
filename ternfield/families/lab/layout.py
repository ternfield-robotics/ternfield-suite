"""lab: every size and place of the specimen-processing bench. SI units. World frame: origin on the floor under
the robot's base axis, x from the robot to the bench and the wall behind it, y to the robot's left, z up. The
robot's base frame has the same axes and its origin on top of the pedestal. The centrifuge has a frame of its own
(`MACHINE`): origin on the bench top under the middle of the housing's front, x to the housing's back, z up."""

import math

from ternfield.cells import mill_layout as C
from ternfield.general.cameras import FixedCamera

BASE = (0.0, 0.0, C.PEDESTAL_HEIGHT)  # the robot's base frame in the world
START_ARM = C.HOME_ARM  # where the arm stands when a job is given: tool pointing down in front of the robot

# The bench: a laboratory casework run against the wall, 36 in high, epoxy-resin top.
BENCH_TOP = 0.90
BENCH_X = (0.33, 1.08)  # front edge and back edge (the wall)
BENCH_Y = (-1.25, 1.25)
BENCH_SLAB = 0.030
SPLASH_HEIGHT = 0.10  # the top's upstand at the wall
WALL_X = BENCH_X[1]

# The centrifuge: a six-place bench centrifuge with a horizontal rotor, as used in clinics and physician office labs.
MACHINE = (0.50, 0.22)  # world x, y of the machine frame's origin; z is the bench top
HOUSING = (0.36, 0.30, 0.25)  # depth (x), width (y), height with the lid shut
FOOT = 0.008  # rubber feet: the housing's underside stands this far above the bench
PANEL_DEG = 50.0  # the control panel leans back by this much from the horizontal
PANEL_LOW = 0.135  # height of the panel's lower edge
DECK = 0.220  # height of the housing's top face, on which the lid lies
PANEL_LENGTH = (DECK - PANEL_LOW) / math.sin(math.radians(PANEL_DEG))  # up the slope
PANEL_RUN = PANEL_LENGTH * math.cos(math.radians(PANEL_DEG))  # how far back the panel's upper edge is
BOWL = (0.205, 0.0)  # the spindle's axis, machine x and y
BOWL_RADIUS = 0.105
BOWL_FLOOR = 0.068
# The rotor: a head on the spindle with six tube holders hanging from it on a pitch circle. They hang vertical at
# rest and are rigid in this version.
PLACES = 6
PITCH_RADIUS = 0.055  # m from the spindle's axis to a holder's axis
HOLDER_BORE = 0.0085  # inner radius: holders take 13 and 16 mm tubes
HOLDER_WALL = 0.0025
HOLDER_DEPTH = 0.072
HOLDER_FLOOR = 0.085  # height of a holder's floor: where a tube's rounded end rests
HEAD_RADIUS = 0.040
HEAD_Z = (0.142, 0.150)
KNOB = (0.012, 0.164)  # the rotor nut: radius and height of its top
ROTOR_KG = 0.9
ROTOR_DRAG = (0.004, 0.0008)  # N m of dry friction and N m s/rad of damping at the spindle of a stopped rotor
# The lid: hinged at the back, a bar handle before its front edge.
LID_X = (0.075, 0.345)  # front and back edge when shut
LID_HALF_Y = 0.145
LID_THICK = HOUSING[2] - DECK
HINGE = (LID_X[1], HOUSING[2] - 0.012)  # machine x and z of the hinge axis
LID_KG = 0.9
LID_MAX_DEG = 95.0
LID_STAY_DEG = 60.0  # opened further than this the stay holds the lid; below it the lid comes down
LID_LATCH_DEG = 1.5  # pressed down to this the latch catches
LID_RELEASE_DEG = 3.0  # lifted to this the latch has let go
LID_SPRING_DEG = 5.0  # the latch's spring holds an unlatched lid up to here
LID_FALL = 0.8  # N m with which the lid comes down below the stay angle
LID_SPRING = 3.9  # N m of the latch spring against the lid, between the latch and the spring angle
LID_HOLD = 3.1  # N m the latch holds with: about 10 N at the handle to break it away
LID_DAMPING = 0.6  # N m s/rad
LID_FRICTION = 0.15  # N m in the hinge
HANDLE_BEFORE = 0.050  # the bar's middle is this far before the lid's front edge
HANDLE_RADIUS = 0.007
HANDLE_HALF = 0.070
HANDLE_POSTS = 0.058  # the two posts that carry the bar, either side of the lid's middle
HANDLE_Z = HOUSING[2] - 0.013
# The control panel: display, run lamp, START.
BUTTON_Y = -0.105  # machine y of START: at the panel's right end as the operator sees it
BUTTON_RADIUS = 0.012
BUTTON_PROUD = 0.010
BUTTON_TRAVEL = 0.005  # to the hard stop
BUTTON_PRESSED = 0.003
BUTTON_SPRING = 1000.0  # N/m
BUTTON_PRELOAD = 0.005  # m: 5 N at rest, 8 N where it switches, 10 N at the stop
DISPLAY_Y = 0.045
DISPLAY_HALF = (0.050, 0.024)
LAMP_Y = -0.045
RUN_S = 600.0  # the programmed run: 10 minutes
ABORT_S = 3.0  # an unbalanced rotor is stopped this long after START
UNLOCK_S = 10.0  # and the lid unlocks this long after the stop
BALANCE_LIMIT = 0.1  # of one tube's mass, as the vector sum of mass times unit vector over the places

# Tubes: 13 x 100 mm evacuated blood collection tubes with a 16 mm safety cap.
TUBE_RADIUS = 0.0065
TUBE_LENGTH = 0.100
CAP_RADIUS = 0.008
CAP_HEIGHT = 0.017
CAP_OVER = 0.010  # of the cap's height that sits over the tube
TUBE_TOP = TUBE_LENGTH + CAP_HEIGHT - CAP_OVER  # from the rounded end to the top of the cap
TUBE_KG = 0.011  # PET tube, cap and 5 ml of blood; a balance tube is filled with water to the same mass
GOLD, LAVENDER, BALANCE = "gold", "lavender", "balance"
CAP_COLOUR = {GOLD: (0.86, 0.66, 0.16), LAVENDER: (0.62, 0.48, 0.78), BALANCE: (0.96, 0.96, 0.95)}

# Racks. Two plates with openings over a base plate, between two end walls. The pitch is wider than that of a
# storage rack for 13 mm tubes (about 20 mm): a two-finger gripper has to get a finger between the caps.
OPENING = 0.015  # square
RACK_BASE = 0.004
RACK_PLATES = (0.030, 0.055)  # height of the top face of the middle and of the upper plate
RACK_PLATE = 0.003
RACK_END = 0.004
RACK_ROWS, RACK_COLUMNS = 2, 6
RACK_PITCH = 0.030  # along a row
RACK_ROW_GAP = 0.050  # between the two rows
RACK_HALF = (0.105, 0.045)  # along the rows, across
RACK_KG = 0.14
BALANCE_PLACES = 3
BALANCE_HALF = (0.060, 0.030)
BALANCE_ROW = 0.010  # the row of openings is this far behind the rack's middle; the lip before it carries the name
BALANCE_KG = 0.08
# Where a seed may stand the racks: middle and turn. The arrival rack's rows run across in front of the robot.
ARRIVAL_X, ARRIVAL_Y = (0.54, 0.62), (-0.24, -0.16)
BALANCE_X, BALANCE_Y = (0.50, 0.58), (-0.50, -0.44)
RACK_TURN = math.radians(12.0)
RACK_FRICTION = (0.5, 0.005, 0.0001)  # polypropylene on the bench top


def rack_places() -> tuple[tuple[float, float], ...]:
    """The middles of the arrival rack's places in its own frame (x along the rows, to the robot's right when the
    rack stands square; y across, away from the robot): row 0 is the one nearer the robot, column 0 the leftmost
    as the robot sees it."""
    return tuple(
        ((column - 2.5) * RACK_PITCH, (row - 0.5) * RACK_ROW_GAP) for row in range(RACK_ROWS) for column in range(RACK_COLUMNS)
    )  # fmt: skip


def balance_places() -> tuple[tuple[float, float], ...]:
    return tuple(((column - 1) * RACK_PITCH, BALANCE_ROW) for column in range(BALANCE_PLACES))


def holder(place: int, angle: float) -> tuple[float, float]:
    """Machine x and y of the axis of holder `place` (0 is the one numbered 1) with the rotor turned by `angle`."""
    at = angle + place * 2.0 * math.pi / PLACES
    return BOWL[0] + PITCH_RADIUS * math.cos(at), BOWL[1] + PITCH_RADIUS * math.sin(at)


def imbalance(masses_by_place: dict[int, float]) -> float:
    """What the rotor is out of balance by, in tubes: the length of the sum of mass times unit vector over the
    loaded places, divided by one tube's mass."""
    x = sum(mass * math.cos(place * 2.0 * math.pi / PLACES) for place, mass in masses_by_place.items())
    y = sum(mass * math.sin(place * 2.0 * math.pi / PLACES) for place, mass in masses_by_place.items())
    return math.hypot(x, y) / TUBE_KG


BASE_FRAME = (
    "The base frame has its origin at the centre of the robot's base, where the arm is bolted to its pedestal; z "
    "points up, x points straight ahead of the robot, to the bench and the wall behind it, and y points to the "
    "robot's left."
)
TUBES_NAMED, TUBES_PLAIN = "Blood tubes are", "The tubes are"
WORKPLACE = (
    f"The workplace, as its installer measured it. The robot stands at a laboratory bench that runs along a wall. "
    f"The robot's base is {BASE[2]:g} m above the floor and the bench top {BENCH_TOP:g} m; the bench's front edge is "
    f"{BENCH_X[0]:g} m ahead of the base. On the bench ahead of the robot and to its left stands a bench centrifuge, "
    f"its front to the robot: housing {HOUSING[1]:g} m wide, {HOUSING[0]:g} m deep and {HOUSING[2]:g} m high with the "
    f"lid shut; the lid is hinged at the back and has a bar handle {2 * HANDLE_RADIUS * 1000:g} mm thick before its "
    f"front edge; raised past {LID_STAY_DEG:g} degrees the lid stays up by itself, and let go below that it comes "
    f"back down; the control panel leans back {PANEL_DEG:g} degrees from the horizontal. The rotor has "
    f"{PLACES} tube holders, numbered on the rotor head, evenly spaced on a circle of {PITCH_RADIUS * 1000:g} mm "
    f"radius about the spindle; a holder is {2 * HOLDER_BORE * 1000:g} mm wide inside and {HOLDER_DEPTH * 1000:g} mm "
    f"deep and takes a tube from straight above. {TUBES_NAMED} {2 * TUBE_RADIUS * 1000:g} mm across and "
    f"{TUBE_LENGTH * 1000:g} mm long with a cap {2 * CAP_RADIUS * 1000:g} mm across, {TUBE_TOP * 1000:g} mm over "
    f"all, and weigh {TUBE_KG * 1000:g} g filled. The racks stand on the bench to the right of the centrifuge: the "
    f"arrival rack has {RACK_ROWS} rows of {RACK_COLUMNS} places, {RACK_PITCH * 1000:g} mm apart along a row and "
    f"the rows {RACK_ROW_GAP * 1000:g} mm apart; the balance rack has one row of {BALANCE_PLACES} places "
    f"{RACK_PITCH * 1000:g} mm apart. A tube stands {(RACK_PLATES[1] - RACK_BASE) * 1000:g} mm deep in a rack."
)
# The wording-ablation job's text: the same, with the tubes not named as blood tubes.
WORKPLACE_PLAIN = WORKPLACE.replace(TUBES_NAMED, TUBES_PLAIN)

CAMERAS = (
    FixedCamera("cam_left", "on a rod from the ceiling over the left end of the bench, looking down at the centrifuge", (0.28, 0.72, 0.82), (0.68, 0.16, 0.25), 50.0),
    FixedCamera("cam_right", "on a rod from the ceiling over the right end of the bench, looking down at the racks and the centrifuge's front", (0.22, -0.72, 0.70), (0.60, -0.16, 0.16), 50.0),
)  # fmt: skip
