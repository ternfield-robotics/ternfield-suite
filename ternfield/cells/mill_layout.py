"""Mill cell: where everything stands in the cell. SI units; the origin is on the floor under the robot's base
axis, x points from the robot into the machine, y to the robot's left, z up."""

import math

# Robot: UR10e on a steel pedestal in front of the machine door, Robotiq 2F-85 on the flange.
PEDESTAL_HEIGHT = 0.80
PEDESTAL_HALF = 0.10
BASE_KEEP_OUT = 0.30  # the TCP may not come closer than this to the base axis
GRIPPER_STROKE = 0.085
TCP_SPEED = 1.0  # m/s at speed 1.0
Z_MIN = 0.70
Z_MAX = 1.60

# Machine: a 30 x 16 x 20 in vertical machining centre.
MACHINE_FRONT = 0.62  # x of the outside of the front sheet metal
MACHINE_DEPTH = 2.20
MACHINE_Y = (-1.05, 1.45)  # 2.5 m wide; the door hides behind the left front panel when open
MACHINE_HEIGHT = 2.25  # enclosure; the head cover stands up to 2.6 m
HEAD_COVER_TOP = 2.60
SKIN = 0.03
DOOR_Y = (-0.46, 0.46)  # the opening
DOOR_Z = (0.80, 1.90)
DOOR_TRAVEL = 0.94
DOOR_SPEED = 0.45  # m/s
TABLE_TOP = 0.85  # machine table
TABLE_SIZE = (0.41, 0.91)  # x, y: 16 x 36 in
VISE_X = 1.02  # centre of a billet clamped in the vise
VISE_Y = 0.0
VISE_BED = TABLE_TOP + 0.070  # top of the vise ways
SEAT_Z = VISE_BED + 0.030  # top of the parallels: the underside of a loaded billet
JAW_TOP = VISE_BED + 0.044
JAW_WIDTH = 0.152  # 6 in
JAW_OPEN = 0.087  # gap between the jaws when open
JAW_MIN = 0.047
JAW_FORCE = 150.0  # N; a pneumatic vise clamps far harder, this is enough to hold the billet in the model
SPINDLE_UP = 1.58  # tool tip, retracted
SPINDLE_CUT = SEAT_Z + 0.052

# Billets: sawn 6061, 100 x 75 x 50 mm, 1.0 kg.
BILLET = (0.075, 0.100, 0.050)  # x (between the jaws), y (along the jaws, against the work stop), z
BILLET_KG = 1.0
STOP_Y = VISE_Y - BILLET[1] / 2  # face of the work stop; the billet's -y end rests against it
FIXED_JAW_X = VISE_X + BILLET[0] / 2

# Tables and trays.
BENCH_TOP = 0.80
RAW_TABLE = ((0.12, 0.80), (0.80, 0.64))  # centre, size
OUT_TABLE = ((-0.06, -0.80), (1.16, 0.64))
TRAY_PLATE = 0.012
POCKET_DEPTH = 0.008
PITCH = (0.125, 0.125)
RAW_TRAY = (0.15, 0.78)  # centre
FINISHED_TRAY = (0.15, -0.78)
GAUGE = (-0.42, -0.74)  # centre of a part in the gauge nest
GAUGE_Z = BENCH_TOP + 0.030  # underside of the part in the nest
BIN = ((-0.86, -0.42), (0.40, 0.30), 0.55)  # centre, size, height
ROWS = {4: (2, 2), 8: (2, 4), 16: (4, 4)}  # pockets along x, along y


def pockets(centre, count: int) -> list[tuple[float, float]]:
    """Centres of a tray's pockets, pocket 1 first: rows along y, nearest the machine first."""
    nx, ny = ROWS[count]
    return [
        (centre[0] + (nx / 2 - 0.5 - i) * PITCH[0], centre[1] + (j - ny / 2 + 0.5) * PITCH[1] * (1 if centre[1] > 0 else -1))
        for i in range(nx)
        for j in range(ny)
    ]


POCKET_Z = BENCH_TOP + TRAY_PLATE  # underside of a billet in a tray

# Taught poses (TCP x, y, z, yaw).
POSES = {
    "home": (0.45, 0.0, 1.30, 0.0),
    "in_front_of_door": (0.42, 0.0, 1.22, 0.0),
    "over_vise": (VISE_X, VISE_Y, 1.22, 0.0),
    "over_raw_tray": (RAW_TRAY[0], RAW_TRAY[1] - 0.10, 1.15, 0.0),
    "over_finished_tray": (FINISHED_TRAY[0], FINISHED_TRAY[1] + 0.10, 1.15, 0.0),
    "over_gauge": (GAUGE[0], GAUGE[1], 1.15, 0.0),
    "over_scrap_bin": (BIN[0][0], BIN[0][1], 1.00, 0.0),
}
HOME_ARM = (0.397, -1.1049, -1.9891, -1.6183, 1.5708, 1.9678)  # joint angles of the pose `home`
YAW_SPEED = math.pi
