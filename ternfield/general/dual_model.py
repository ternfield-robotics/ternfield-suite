"""G1: the simulated two-arm robot. Two UR5e arms, each with a Robotiq 2F-85 (`model.arm_spec`), stand upright on
the ends of a beam; the beam is the carriage of a vertical lift column on a wheeled base that is parked with its
brakes on. `robot_spec()` is one `MjSpec` with the robot at the world's origin that a scene builds its workplace
around.

The robot frame is the world's: origin on the floor midway between the two arm bases, x forward (away from the
column), y to the robot's left, z up. Each arm's base frame has the robot frame's axes."""

import math

import mujoco
import numpy as np

from . import model, robot

SIDES = ("left", "right")
ARM = robot.UR5E
LIFT = "lift"
LIFT_STROKE = 0.7  # m; telescopic pillars sold for cobots travel 0.5 to 0.9 m
LIFT_SPEED = 0.08  # m/s at speed 1.0, the top speed of such pillars
LIFT_GAIN = 60000.0  # N/m
LIFT_DAMPING = 6000.0  # N s/m: the carriage follows its target 0.1 s behind
LIFT_FORCE = 2000.0  # N
MOUNT_Y = 0.39  # m: each arm's base is this far left or right of the robot frame's origin
MOUNT_Z = 0.34  # m above the floor with the lift at 0: the arms' bases, the top of the beam
BEAM = (0.06, MOUNT_Y + 0.085, 0.05)  # half sizes
COLUMN_X = -0.16
COLUMN = (0.07, 0.07, 0.875)  # half sizes: a mast 1.75 m high
BASE = (0.36, 0.30, 0.10)  # half sizes of the wheeled base
BASE_X = -0.20
HEAD_CAMERA = "head"
HEAD_FOVY = 70.0
HEAD_POSITION = (-0.02, 0.0, MOUNT_Z + 0.62)  # with the lift at 0
HEAD_TILT = math.radians(20.0)  # down from level, looking along x
ARM_DRIVES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
DRIVES = (LIFT, *(f"{side}_{drive}" for side in SIDES for drive in ARM_DRIVES))  # the order of every 13-vector
BOX = mujoco.mjtGeom.mjGEOM_BOX
DARK, GREY, WHITE = [0.13, 0.13, 0.14, 1], [0.55, 0.56, 0.58, 1], [0.88, 0.88, 0.86, 1]


def mount(side: str, lift_m: float) -> np.ndarray:
    """Where an arm's base is in the robot frame with the lift at `lift_m`."""
    return np.array([0.0, MOUNT_Y if side == "left" else -MOUNT_Y, MOUNT_Z + lift_m])


def head_position(lift_m: float) -> np.ndarray:
    return np.array(HEAD_POSITION) + [0.0, 0.0, lift_m]


def head_rotation() -> np.ndarray:
    """The head camera's axes in the robot frame, as columns: image right, image down, along the view."""
    c, s = math.cos(HEAD_TILT), math.sin(HEAD_TILT)
    return np.array([[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]])


def robot_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world = spec.worldbody
    base = world.add_body(name="mobile_base")
    base.add_geom(
        name="base_box", type=BOX, pos=[BASE_X, 0, BASE[2] + 0.04], size=[BASE[0], BASE[1], BASE[2] - 0.04], rgba=WHITE
    )
    for x in (BASE_X - 0.26, BASE_X + 0.26):
        for y in (-0.26, 0.26):
            base.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, 0.05], size=[0.05, 0.02, 0],
                quat=[0.7071, 0.7071, 0, 0],
                rgba=DARK, contype=0, conaffinity=0,
            )  # fmt: skip
    base.add_geom(name="column", type=BOX, pos=[COLUMN_X, 0, COLUMN[2]], size=list(COLUMN), rgba=GREY)
    carriage = base.add_body(name="carriage", pos=[0, 0, MOUNT_Z], gravcomp=1.0)
    carriage.add_joint(
        name=LIFT, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[0, LIFT_STROKE], armature=20.0
    )
    carriage.add_geom(name="beam", type=BOX, pos=[0, 0, -BEAM[2]], size=list(BEAM), rgba=DARK, mass=8.0)
    carriage.add_geom(
        name="carriage_plate", type=BOX, pos=[COLUMN_X / 2 - 0.01, 0, 0.0], size=[0.03, 0.09, 0.12], rgba=DARK,
        mass=4.0,
        contype=0, conaffinity=0,
    )  # fmt: skip
    rotation = head_rotation()
    head = np.array(HEAD_POSITION) - [0, 0, MOUNT_Z]
    carriage.add_geom(
        name="head_mast", type=BOX, pos=[head[0] - 0.02, 0, head[2] / 2 - 0.02], size=[0.015, 0.02, head[2] / 2],
        rgba=DARK, mass=0.8, contype=0, conaffinity=0,
    )  # fmt: skip
    carriage.add_geom(
        name="head_body", type=BOX, pos=[head[0] - 0.03, 0, head[2]], size=[0.02, 0.045, 0.02], rgba=DARK, mass=0.2,
        contype=0, conaffinity=0,
    )  # fmt: skip
    carriage.add_camera(
        name=HEAD_CAMERA, pos=head.tolist(), xyaxes=[*rotation[:, 0], *(-rotation[:, 1])], fovy=HEAD_FOVY
    )
    for side in SIDES:
        site = carriage.add_site(name=f"{side}_mount", pos=(mount(side, 0.0) - [0, 0, MOUNT_Z]).tolist())
        arm = model.arm_spec("universal_robots_ur5e", "ur5e.xml")
        for key in list(arm.keys):
            arm.delete(key)
        spec.attach(arm, prefix=f"{side}_", site=site)
        spec.camera(f"{side}_{model.WRIST_CAMERA}").name = wrist_camera(side)
        housing = spec.geom(f"{side}_wrist_camera_body").pos
        spec.body(f"{side}_{model.HAND}").add_geom(
            name=f"{side}_wrist_camera_bracket", type=BOX, pos=[housing[0] / 2, housing[1] / 2, housing[2] - 0.008],
            size=[abs(housing[0]) / 2, abs(housing[1]) / 2 + 0.008, 0.004], rgba=DARK, mass=0.03,
            contype=0, conaffinity=0,
        )  # fmt: skip
    for geom in (spec.geom("column"), spec.geom("beam"), spec.geom("base_box")):
        geom.conaffinity |= model.ROBOT_BIT
    spec.add_actuator(
        name=LIFT, target=LIFT, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[LIFT_GAIN, *[0] * 9],
        biasprm=[0, -LIFT_GAIN, -LIFT_DAMPING, *[0] * 7],
        ctrlrange=[0, LIFT_STROKE], forcerange=[-LIFT_FORCE, LIFT_FORCE],
    )  # fmt: skip
    return spec


def wrist_camera(side: str) -> str:
    return f"{model.WRIST_CAMERA}_{side}"
