"""pick: the right-angle transfer and the take-away conveyor in the MuJoCo model of the `pick_dwell_*` jobs. The
stock tote gets a slide joint along the take-away conveyor, the clamp that holds it at the pick position and the
drive that carries it off; the transfer's belts between the rollers and the take-away conveyor are drawn only."""

import math

import mujoco

from ternfield.cells.mill_scene import _cyl
from ternfield.cells.stacking_scene import _box
from ternfield.general import model

from . import layout as L
from . import transfer as T

HALF = 0.26  # half the length of a take-away roller
START_Y, END_Y = 0.38, 3.50  # the take-away conveyor begins beside the tote line and ends at a stop
ROLLER, PITCH = 0.025, 0.075
BELTS_X = (-0.165, -0.015, 0.135)  # the transfer's belts, between the rollers of the tote line, from the tote's middle
FRAME_X = HALF + 0.015
LINE_OPEN_FROM = L.TOTE[0] + FRAME_X + 0.015  # the tote line's left side frame is cut away up to here


def mount(spec, tote, yaw: float) -> None:
    """Put the tote on the conveyor: it slides along the world's y whatever its own turn, weighs what an empty
    container weighs, and touches the arm and the packages but not the frames it passes over."""
    tote.add_joint(name="tote_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[math.sin(yaw), math.cos(yaw), 0.0])
    tote.mass, tote.ipos, tote.inertia = T.TOTE_KG, [0.0, 0.0, 0.09], [0.07, 0.04, 0.09]
    tote.explicitinertial = True
    clamp = spec.add_equality(name="tote_clamp", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT)
    clamp.name1 = "tote_slide"
    clamp.solref = model.EQUALITY_SOLREF
    clamp.solimp[:3] = model.EQUALITY_SOLIMP
    drive = spec.add_actuator(name="tote_drive", trntype=mujoco.mjtTrn.mjTRN_JOINT, target="tote_slide")
    drive.gainprm[0] = T.DRIVE_KV
    drive.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    drive.biasprm[2] = -T.DRIVE_KV
    drive.forcelimited = True
    drive.forcerange = [-T.GRIP * T.GRAVITY * T.TOTE_KG, T.GRIP * T.GRAVITY * T.TOTE_KG]
    spec.add_exclude(bodyname1="world", bodyname2="tote")


def build(world) -> None:
    """The belts that lift the tote off the line's rollers and the roller conveyor that takes it away to the left."""
    x, top = L.TOTE[0], L.TOTE_STAND
    for k, dx in enumerate(BELTS_X):
        _box(world, f"transfer_belt{k}", [x + dx, 0.04, top - 0.011], [0.008, 0.34, 0.010], "black")
    for k in range(int((END_Y - START_Y) / PITCH)):
        _cyl(world, f"away_roller{k}", [x, START_Y + (k + 0.5) * PITCH, top - ROLLER], ROLLER, HALF - 0.004, "roller", axis="x")
    mid, half = (START_Y + END_Y) / 2, (END_Y - START_Y) / 2
    for k, side in enumerate((-1, 1)):
        _box(world, f"away_frame{k}", [x + side * FRAME_X, mid, top - 0.06], [0.015, half, 0.055], "steel")
        for j in range(5):
            y = START_Y + 0.10 + j * 0.73
            _box(world, f"away_leg{k}_{j}", [x + side * FRAME_X, y, (top - 0.115) / 2], [0.015, 0.02, (top - 0.115) / 2], "steel_dark")
            _box(world, f"away_foot{k}_{j}", [x + side * FRAME_X, y, 0.004], [0.03, 0.04, 0.004], "steel_dark")
    _box(world, "away_stop", [x, END_Y + 0.006, top + 0.005], [HALF + 0.03, 0.006, 0.035], "yellow")
    _box(world, "away_sensor", [x - FRAME_X - 0.025, L.TOTE[1] + T.TRAVEL - 0.35, top + 0.06], [0.012, 0.015, 0.02], "machine_dark")
