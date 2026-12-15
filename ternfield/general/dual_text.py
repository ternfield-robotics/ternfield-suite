"""G1: the system text of the two-arm robot. The wording is fixed; the facts in it come from `robot`, `model`,
`dual_model`, `dual_env` and the cameras a scene declares, and `tests/test_general_dual.py` checks them against the
simulator."""

import math

from . import dual_model, dual_tools, mode_text, model, robot, text
from .cameras import IMAGE_SIZE, FixedCamera, focal_px
from .dual_env import LIFT_DEVIATION
from .env import BACK_OFF_RAD, BACK_OFF_S, DEVIATION_LIMIT
from .modes import Mode

CAMERAS = (*(dual_model.wrist_camera(side) for side in dual_model.SIDES), dual_model.HEAD_CAMERA)  # on the robot
OPENING = (
    "You operate a robot with two arms at a workplace. You are given a job in plain words, the robot's cameras and "
    "the robot's own state. Nothing was prepared for this job: there are no taught positions and no commands made "
    "for it. You find things by looking, and you work doors and machines as a person would, by their handles and "
    "buttons."
)
CONTROLLER = (
    "What a move does. The robot controller works out the joint angles for a pose (inverse kinematics) and takes "
    "an arm there along a straight line of its TCP or with all its joints together, as you ask. Nothing more is "
    "built in: there is no motion planner, no collision avoidance, not between the two arms either, and no routine "
    "for grasping or placing. An arm goes where you send it, through whatever is in the way. An arm that is not "
    "commanded holds its joint angles against what pushes or pulls on it, also while the other arm or the lift "
    "moves and while you think. Each arm compensates for the weight of what it holds, up to its rated payload of "
    f"{dual_model.ARM.payload_kg:g} kg."
)
SAFETY = (
    f"Safety. The robot stops with a protective stop when anything presses on a link of an arm or on a hand with "
    f"more than {robot.FORCE_LIMIT:g} N, the other arm and the robot's own column and base included, when a joint "
    f"is held more than {DEVIATION_LIMIT:g} rad away from where its move says it should be, or the lift more than "
    f"{LIFT_DEVIATION * 1000:g} mm. A stop stops both arms and the lift. After a stop for contact force the "
    f"controller takes the arm that was pressed on back along the way it came, over at most the last {BACK_OFF_S:g} s "
    f"of that way and no joint further than {BACK_OFF_RAD:g} rad, until nothing presses on it with more than that, "
    "and holds it there; an arm that stood still stays where it is. This happens within the call that was stopped "
    "and takes cell time. The stop stays until reset_protective_stop. What the arm ran into is still there after "
    "the reset."
)


def robot_paragraph(robot_frame: str) -> str:
    """`robot_frame` says in words which way the robot frame's axes point at the workplace."""
    arm = dual_model.ARM
    rows = "; ".join(
        f"{name}: a {arm.a[i]:g}, d {arm.d[i]:g}, alpha {robot.DH_ALPHA[i] / math.pi:g} pi"
        for i, name in enumerate(robot.JOINT_NAMES)
    )
    limits = ", ".join(f"{math.degrees(v):.0f}" for v in arm.joint_limit)
    speeds = ", ".join(f"{math.degrees(v):.0f}" for v in arm.joint_speed)
    left, right = (text._numbers(dual_model.mount(side, 0.0)) for side in dual_model.SIDES)
    return (
        "The robot. Two Universal Robots UR5e arms, `left` and `right`, six revolute joints each, each with a "
        "Robotiq 2F-85 two-finger gripper on the flange. The arms stand upright on the two ends of a beam. The beam "
        "is the carriage of a vertical lift column, which stands on a wheeled base that is parked with its brakes "
        "on and does not drive. The robot frame: origin on the floor midway between the two arm bases, x forward "
        f"(away from the column), y to the robot's left, z up. {robot_frame} Positions are in metres and angles in "
        "radians unless a unit is given. Every pose you give or get is in the robot frame, for both arms. The lift "
        f"moves the beam up by `lift_m`, from 0 to {dual_model.LIFT_STROKE:g} m, at up to {dual_model.LIFT_SPEED:g} "
        f"m/s. With the lift at 0 the left arm's base is at {left} and the right arm's base at {right}; with the "
        "lift at `lift_m` both are higher by that much. Each arm's base frame has the robot frame's axes. An arm's "
        "kinematics in the standard Denavit-Hartenberg form (a and d in m; joints base, shoulder, elbow, wrist 1, "
        f"wrist 2, wrist 3 in this order): {rows}. The transform of joint i is Rz(theta_i) Tz(d_i) Tx(a_i) "
        "Rx(alpha_i), and their product from base to wrist 3 is the pose of the flange in the arm's base frame. "
        f"Joint limits, either way from zero, in degrees: {limits}. Joint speed limits in degrees per second: "
        f"{speeds}. A linear move at speed 1.0 takes the TCP at up to {robot.TCP_SPEED:g} m/s. The tool frame has "
        f"the flange's orientation and its origin, the TCP, {robot.TCP_OFFSET:g} m out from the flange along the "
        "flange's z axis, midway between the finger pads. The tool's z axis points out of the gripper along the "
        "fingers; the fingers open and close along the tool's x axis. Each finger pad is "
        f"{robot.PAD_MM[0]:g} mm wide (along the tool's y) and {robot.PAD_MM[1]:g} mm long (along z), and reaches "
        f"{robot.PAD_BEYOND_TCP_MM:g} mm beyond the TCP when the gripper is closed and less when it is open: the "
        f"fingertips draw back by up to 14 mm as they open. Stroke {robot.STROKE_MM:g} mm, grip force "
        f"{robot.FORCE_N[0]:g} to {robot.FORCE_N[1]:g} N. Payload of each arm {arm.payload_kg:g} kg, of which the "
        f"gripper takes {robot.GRIPPER_KG:g} kg. The column is a mast {2 * dual_model.COLUMN[2]:g} m high and "
        f"{2 * dual_model.COLUMN[0]:g} m square, centred {-dual_model.COLUMN_X:g} m behind the origin; the beam is "
        f"{2 * dual_model.BEAM[1]:g} m long, and its top carries the arm bases."
    )


def camera_paragraph(fixed: tuple[FixedCamera, ...]) -> str:
    width, height = IMAGE_SIZE
    common = (
        f"The cameras. Every image is {width} x {height} pixels, colour. Pixel [u, v]: u to the right, v down, from "
        "the top left corner. The cameras are pinhole cameras without distortion; a camera's frame has x to the "
        "right of the image, y down and z along the view. A pose is given as the position of the camera and a "
        "rotation matrix (rows listed) whose columns are the camera's x, y and z axes. Principal point "
        f"[{width / 2:g}, {height / 2:g}] for all."
    )
    left, right = (dual_model.wrist_camera(side) for side in dual_model.SIDES)
    wrist = (
        f"`{left}` and `{right}`: each on a bracket on its arm's gripper, looking past the fingers at what is between "
        f"and beyond them; focal length {focal_px(model.WRIST_FOVY):.1f} pixels; in that arm's tool frame at "
        f"{text._numbers(model.WRIST_POSITION)}, rotation {text._matrix(model.wrist_rotation())}. The fingers open and "
        "close along the image's u."
    )
    head = (
        f"`{dual_model.HEAD_CAMERA}`: on a short mast on the beam between the arms, looking forward and "
        f"{math.degrees(dual_model.HEAD_TILT):.0f} degrees down; it goes up and down with the lift; focal length "
        f"{focal_px(dual_model.HEAD_FOVY):.1f} pixels; in the robot frame, with the lift at 0, at "
        f"{text._numbers(dual_model.head_position(0.0))}, and higher by `lift_m` otherwise; rotation "
        f"{text._matrix(dual_model.head_rotation())}."
    )
    others = [
        f"`{camera.name}`: {camera.mount}; focal length {focal_px(camera.fovy):.1f} pixels; in the robot frame at "
        f"{text._numbers(camera.position)}, rotation {text._matrix(camera.rotation())}."
        for camera in fixed
    ]
    return " ".join([common, wrist, head, *others])


def system_text(mode: Mode, robot_frame: str, fixed: tuple[FixedCamera, ...], cameras: tuple[str, ...]) -> str:
    """The system text of a run in `mode`, as `text.system_text` is for the single-arm robot."""
    parts = [OPENING, robot_paragraph(robot_frame), CONTROLLER, camera_paragraph(fixed), SAFETY]
    work = mode_text.paragraphs(mode, cameras, dual_tools, dual_tools.SIGNATURES)
    return "\n\n".join([*parts, *work, text.KEPT, text.CLOSING])
