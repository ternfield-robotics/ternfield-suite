"""pick: where the arm's wrist and forearm are when the tool stands at a pose, worked out from the robot's
kinematics alone. The wrist is wider than the gripper, so a package deep in the tote beside a tall one, or close
under the rim, can be out of reach though the open gripper would fit around it. The scene sampler asks here whether
every ordered package can be reached as the job starts; no simulation is needed for the answer."""

import math

import numpy as np

from ternfield.general import robot

from . import grasp
from . import layout as L

# The links that come down with the tool, as capsules in the frame after so many joints: frame, middle, axis,
# radius, half length. Measured on the model. The last wrist link and the flange are part of `grasp.gripper_points`.
CAPSULES = (
    (3, (0.281, 0.0, 0.039), (1.0, 0.0, 0.0), 0.043, 0.28),  # forearm
    (4, (0.0, -0.075, 0.0), (0.0, 1.0, 0.0), 0.050, 0.07),  # wrist 1
    (5, (0.0, 0.070, 0.0), (0.0, 1.0, 0.0), 0.046, 0.065),  # wrist 2
)
ROOM = 0.012  # m kept between a link and a wall or a package
STATIONS = 7  # points along a capsule's axis
SWING = 2.0  # rad the base joint may be from where it is at the start


def _reaches_forward(joints) -> bool:
    """The tool is on the side of the base joint's axis that the upper arm points to at zero, not reached over the top."""
    tool = robot.forward(joints)[:3, 3]
    return bool(math.cos(joints[0]) * tool[0] + math.sin(joints[0]) * tool[1] < 0.0)


def usual(joints) -> bool:
    """The arm is folded as it is at the start: elbow up, wrist the same way round, shoulder on the same side."""
    folded = joints[2] < 0.0 < joints[4] and _reaches_forward(joints) == _reaches_forward(L.START_ARM)
    return bool(folded and abs(joints[0] - L.START_ARM[0]) < SWING)


def axes(joints) -> list[tuple[np.ndarray, float]]:
    """Points along the axis of each capsule, in the world, with the capsule's radius."""
    frame, frames = np.eye(4), []
    for k in range(robot.N):
        frame = frame @ robot._link(joints[k], robot.DH_D[k], robot.DH_A[k], robot.DH_ALPHA[k])
        frames.append(frame)
    found = []
    for after, middle, axis, radius, half in CAPSULES:
        local = np.asarray(middle) + np.outer(np.linspace(-half, half, STATIONS), axis)
        pose = frames[after - 1]
        found.append((L.BASE + pose[:3, 3] + local @ pose[:3, :3].T, radius))
    return found


def stands_clear(joints, others, walls) -> bool:
    """With the arm at these joint angles its wrist and forearm are clear of the packages and the walls."""
    return all(grasp.clear(points, others, walls, radius + ROOM) for points, radius in axes(joints))


def reaches(position, rotation, others, walls, near=L.START_ARM) -> bool:
    """The arm, coming from the joint angles `near`, can stand over the tool pose at the carrying height and go
    straight down to it, folded as usual and with its wrist and forearm clear."""
    vector = robot.rotation_vector(np.asarray(rotation))
    over = robot.nearest_solution(robot.pose_matrix(np.array([position[0], position[1], L.CARRY_Z]) - L.BASE, vector), near)
    down = None if over is None else robot.nearest_solution(robot.pose_matrix(np.asarray(position) - L.BASE, vector), over)
    return down is not None and usual(over) and usual(down) and stands_clear(down, others, walls)
