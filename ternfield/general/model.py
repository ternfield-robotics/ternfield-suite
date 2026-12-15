"""G1: the simulated single-arm robot. UR10e and Robotiq 2F-85 from MuJoCo Menagerie as one `MjSpec` that a scene
builds its workplace around: the scene sets where the base stands (`spec.body(BASE).pos`), adds its world and
compiles. `arm_spec` is the same for any Menagerie UR arm; the two-arm robot (`dual_model.py`) uses it twice."""

import math

import mujoco
import numpy as np

from ternfield.fetch_assets import menagerie

from . import robot

BASE = "base"
GRIPPER_PREFIX = "g_"
HAND = f"{GRIPPER_PREFIX}base"
TCP_SITE = "tcp"
FINGERS = f"{GRIPPER_PREFIX}fingers_actuator"
PADS = (("left_pad1", "left_pad2"), ("right_pad1", "right_pad2"))
WRIST_CAMERA = "wrist"
WRIST_FOVY = 70.0
# The wrist camera in the tool frame (TCP origin, flange orientation): on a bracket beside the hand, across the
# finger axis, tilted toward the TCP so that it sees both fingers and what is between them.
WRIST_POSITION = (0.0, -0.075, -0.115)
WRIST_TILT = math.radians(20.0)  # about the tool x axis, toward the TCP
ROBOT_BIT = 2  # collision bit a scene may give to things that meet the robot and nothing else
HAND_FROM_FLANGE = 0.0108  # m: the gripper base's frame is this far from the flange along the tool axis
PAD_FRICTION = 1.0  # silicone pad on metal
WRIST_JOINTS = ("wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
WRIST_ARMATURE = 2.0  # kg m2 of rotor inertia seen through the gear: with less, a wrist drive at its torque limit chatters
FINGER_SIDES = ("left", "right")
DRIVE_GAIN = 1000.0  # N m/rad: the motor is at its largest force limit with the drive 2.4 mm of opening off its goal
DRIVE_DAMPING = 1.0  # N m s/rad: low enough that the fingers run at full speed on the smallest grip force
EQUALITY_SOLREF = (0.004, 1.0)  # two time steps
EQUALITY_SOLIMP = (0.99, 0.999, 0.001)
DRIVE_LOCKS = tuple(f"{GRIPPER_PREFIX}{side}_drive_lock" for side in FINGER_SIDES)


def robot_spec() -> mujoco.MjSpec:
    """The single-arm robot: a UR10e with the gripper, the TCP site and the wrist camera."""
    return arm_spec("universal_robots_ur10e", "ur10e.xml")


def arm_spec(directory: str, file: str) -> mujoco.MjSpec:
    """A Menagerie UR arm with the gripper on its flange, the TCP site between the pads and the wrist camera."""
    spec = mujoco.MjSpec.from_file(str(menagerie(directory) / file))
    spec.attach(_hand_spec(), prefix=GRIPPER_PREFIX, site=spec.site("attachment_site"))
    for body in spec.bodies[1:]:
        body.gravcomp = 1.0  # the controller carries the arm's and the tool's own weight
    for name in WRIST_JOINTS:
        spec.joint(name).armature = WRIST_ARMATURE
    for geom in spec.geoms:
        if geom.conaffinity:
            geom.conaffinity |= ROBOT_BIT
    for side in PADS:
        for name in side:
            spec.geom(GRIPPER_PREFIX + name).friction[0] = PAD_FRICTION
    base = spec.body(HAND)
    # The tool frame has the flange's orientation; the gripper base is turned a quarter turn about the tool axis.
    base.add_site(
        name=TCP_SITE, pos=[0, 0, robot.TCP_OFFSET - HAND_FROM_FLANGE], quat=[0.7071067811865476, 0, 0, 0.7071067811865476],
        size=[0.003, 0, 0], group=4,
    )  # fmt: skip
    tool = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # tool axes in the gripper base's frame
    offset = np.array([0.0, 0.0, robot.TCP_OFFSET - HAND_FROM_FLANGE])
    rotation = wrist_rotation()
    position = tool @ np.array(WRIST_POSITION) + offset
    base.add_camera(
        name=WRIST_CAMERA, pos=position.tolist(), xyaxes=[*(tool @ rotation[:, 0]), *(tool @ -rotation[:, 1])], fovy=WRIST_FOVY
    )
    housing = position - 0.015 * (tool @ rotation[:, 2])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (tool @ rotation).flatten())
    base.add_geom(
        name="wrist_camera_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=housing.tolist(), quat=quat.tolist(),
        size=[0.021, 0.010, 0.012], rgba=[0.12, 0.12, 0.13, 1], contype=0, conaffinity=0, mass=0.05,
    )  # fmt: skip
    return spec


def _hand_spec() -> mujoco.MjSpec:
    """Menagerie's 2F-85 as a parallel gripper whose drive is commanded in rad and can be locked.

    Menagerie puts a free joint between each driver link and the bar to the fingertip, with nothing that holds it,
    and closes the finger's loop with a soft pin: a few newtons along a finger fold the fingertip, and the pads
    toe in by up to 1.7 degrees as they close. The URDF the model was made from (ros-industrial/robotiq,
    robotiq_arg2f_85) has that joint fixed and each finger a parallelogram: the inner link turns with the drive
    and the fingertip turns back by as much. That is restored here, so the pads stay parallel and there is no
    encompassing grip.

    Each driver joint gets a constraint that holds it at an angle, off until `env.py` turns it on: the screw of the
    real drive, which outside force cannot turn."""
    hand = mujoco.MjSpec.from_file(str(menagerie("robotiq_2f85") / "2f85.xml"))
    for pin in [equality for equality in hand.equalities if equality.type == mujoco.mjtEq.mjEQ_CONNECT]:
        hand.delete(pin)
    for side in FINGER_SIDES:
        driver = f"{side}_driver_joint"
        hand.delete(hand.joint(f"{side}_coupler_joint"))
        _joint_equality(hand, f"{side}_inner_link", f"{side}_spring_link_joint", driver, 1.0)
        _joint_equality(hand, f"{side}_fingertip", f"{side}_follower_joint", driver, -1.0)
        _joint_equality(hand, f"{side}_drive_lock", driver, "", 0.0).active = False
    motor = hand.actuator("fingers_actuator")
    motor.gainprm[0] = DRIVE_GAIN
    motor.biasprm[1:3] = [-DRIVE_GAIN, -DRIVE_DAMPING]
    motor.ctrlrange = hand.joint("right_driver_joint").range
    return hand


def _joint_equality(hand: mujoco.MjSpec, name: str, joint: str, other: str, ratio: float) -> mujoco.MjsEquality:
    """Hold `joint` at `ratio` times `other`, as stiffly as the time step allows."""
    equality = hand.add_equality(name=name, type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT)
    equality.name1, equality.name2 = joint, other
    equality.data[:2] = [0.0, ratio]
    equality.solref = EQUALITY_SOLREF
    equality.solimp[:3] = EQUALITY_SOLIMP
    return equality


def wrist_rotation() -> np.ndarray:
    """The wrist camera's axes in the tool frame, as columns: x (image right), y (image down), z (along the view).
    Image right is the tool's x, the direction in which the fingers open and close."""
    c, s = math.cos(WRIST_TILT), math.sin(WRIST_TILT)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
