"""G1: the system text. The wording is fixed; the facts in it come from `robot`, `model` and the cameras a scene
declares, and `tests/test_general.py` checks each of them against the simulator."""

import math

from . import mode_text, model, robot
from .cameras import IMAGE_SIZE, FixedCamera, focal_px
from .env import BACK_OFF_RAD, BACK_OFF_S
from .modes import Mode

HISTORY_WINDOW = 8  # replies sent in full: ternfield.history.DEFAULT_WINDOW
HISTORY_STUBS = 24  # ternfield.history.STUB_EXCHANGES

OPENING = (
    "You operate a robot arm at a workplace. You are given a job in plain words, the robot's cameras and the "
    "robot's own state. Nothing was prepared for this job: there are no taught positions and no commands made for "
    "it. You find things by looking, and you work machines as a person would, by their handles and buttons."
)
CONTROLLER = (
    "What a move does. The robot controller works out the joint angles for a pose (inverse kinematics) and takes the "
    "arm there along a straight line of the TCP or with all joints together, as you ask. Nothing more is built in: "
    "there is no motion planner, no collision avoidance, and no routine for grasping or placing. The arm goes where "
    "you send it, through whatever is in the way. The arm compensates for the weight of what it holds, up to its "
    f"rated payload of {robot.UR10E.payload_kg:g} kg."
)
SAFETY = (
    f"Safety. The arm stops with a protective stop when it presses on anything with more than {robot.FORCE_LIMIT:g} N. "
    f"The controller then takes the arm back along the way it came, over at most the last {BACK_OFF_S:g} s of that "
    f"way and no joint further than {BACK_OFF_RAD:g} rad, until nothing presses on it with more than that, and holds "
    "it there; this happens within the call that was stopped and takes cell time. The stop stays until "
    "reset_protective_stop. What the arm ran into is still there after the reset."
)
KEPT = (
    f"What you keep: you are sent only your last {HISTORY_WINDOW} replies with their results and images in full; of "
    f"the {HISTORY_STUBS} before them only the time and the status of each result; nothing older. What you need "
    "from earlier than that must be looked at again."
)
CLOSING = "The job follows. When it is done, or you cannot go on, call finish."


def _numbers(values, digits: int = 4) -> str:
    return "[" + ", ".join(f"{float(v):.{digits}f}" for v in values) + "]"


def _matrix(rotation) -> str:
    return "[" + ", ".join(_numbers(row) for row in rotation) + "]"


def robot_paragraph(base_frame: str) -> str:
    """`base_frame` says in words where the base frame's origin is and which way its axes point at the workplace."""
    rows = "; ".join(
        f"{name}: a {robot.DH_A[i]:g}, d {robot.DH_D[i]:g}, alpha {robot.DH_ALPHA[i] / math.pi:g} pi"
        for i, name in enumerate(robot.JOINT_NAMES)
    )
    limits = ", ".join(f"{math.degrees(v):.0f}" for v in robot.JOINT_LIMIT)
    speeds = ", ".join(f"{math.degrees(v):.0f}" for v in robot.JOINT_SPEED)
    return (
        "The robot. A Universal Robots UR10e, six revolute joints, with a Robotiq 2F-85 two-finger gripper on the "
        f"flange. {base_frame} Positions are in metres and angles in radians unless a unit is given. The arm's "
        f"kinematics in the standard Denavit-Hartenberg form (a and d in m; joints base, shoulder, elbow, wrist 1, "
        f"wrist 2, wrist 3 in this order): {rows}. The transform of joint i is Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i), "
        "and their product from base to wrist 3 is the pose of the flange in the base frame. Joint limits, either "
        f"way from zero, in degrees: {limits}. Joint speed limits in degrees per second: {speeds}. A linear move at "
        f"speed 1.0 takes the TCP at up to {robot.TCP_SPEED:g} m/s. The tool frame has the flange's orientation and its "
        f"origin, the TCP, {robot.TCP_OFFSET:g} m out from the flange along the flange's z axis, midway between the "
        "finger pads. The tool's z axis points out of the gripper along the fingers; the fingers open and close "
        f"along the tool's x axis. Each finger pad is {robot.PAD_MM[0]:g} mm wide (along the tool's y) and "
        f"{robot.PAD_MM[1]:g} mm long (along z), and reaches {robot.PAD_BEYOND_TCP_MM:g} mm beyond the TCP when the "
        f"gripper is closed and less when it is open: the fingertips draw back by up to 14 mm as they open. Stroke "
        f"{robot.STROKE_MM:g} mm, grip force {robot.FORCE_N[0]:g} to {robot.FORCE_N[1]:g} N. Payload "
        f"{robot.PAYLOAD_KG:g} kg, of which the gripper takes {robot.GRIPPER_KG:g} kg."
    )


def camera_paragraph(fixed: tuple[FixedCamera, ...]) -> str:
    width, height = IMAGE_SIZE
    common = (
        f"The cameras. Every image is {width} x {height} pixels, colour. Pixel [u, v]: u to the right, v down, from the "
        "top left corner. The cameras are pinhole cameras without distortion; a camera's frame has x to the right "
        "of the image, y down and z along the view. A pose is given as the position of the camera and a rotation "
        f"matrix (rows listed) whose columns are the camera's x, y and z axes. Principal point [{width / 2:g}, {height / 2:g}] "
        "for all."
    )
    wrist = (
        f"`{model.WRIST_CAMERA}`: on a bracket on the gripper, looking past the fingers at what is between and beyond "
        f"them; focal length {focal_px(model.WRIST_FOVY):.1f} pixels; in the tool frame at {_numbers(model.WRIST_POSITION)}, "
        f"rotation {_matrix(model.wrist_rotation())}. The fingers open and close along the image's u."
    )
    others = [
        f"`{camera.name}`: {camera.mount}; focal length {focal_px(camera.fovy):.1f} pixels; in the base frame at "
        f"{_numbers(camera.position)}, rotation {_matrix(camera.rotation())}."
        for camera in fixed
    ]
    return " ".join([common, wrist, *others])


def system_text(mode: Mode, base_frame: str, fixed: tuple[FixedCamera, ...], cameras: tuple[str, ...]) -> str:
    """The system text of a run in `mode`: the robot, its cameras and its safety are the same in every mode; what
    differs is how the model works and the wording of the limits (`mode_text`)."""
    parts = [OPENING, robot_paragraph(base_frame), CONTROLLER, camera_paragraph(fixed), SAFETY]
    return "\n\n".join([*parts, *mode_text.paragraphs(mode, cameras), KEPT, CLOSING])
