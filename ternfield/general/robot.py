"""G1: what a robot's controller knows about its own arm. An arm as a table of numbers (`Arm`: the UR10e of the
single-arm robot, the UR5e of the two-arm one), forward and inverse kinematics from that table, and the
rotation-vector form of an orientation. Nothing here looks at a simulator: `tests/test_general.py` and
`tests/test_general_dual.py` check the tables against the simulated arms."""

import math
from dataclasses import dataclass

import numpy as np

N = 6
JOINT_NAMES = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")
DH_ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)
TCP_SPEED = 1.0  # m/s along a linear move at speed 1.0
TCP_TURN_SPEED = math.pi  # rad/s of tool rotation in a linear move at speed 1.0
# Robotiq 2F-85 on the flange. The TCP is the point midway between the finger pads; the tool frame has the
# flange's orientation (z out of the flange) and the fingers open and close along its x axis.
TCP_OFFSET = 0.1558  # m from the flange along its z axis
STROKE_MM = 85.0
FORCE_N = (20.0, 235.0)
PAD_MM = (22.0, 37.5)  # width across the closing direction, length along the fingers
PAD_BEYOND_TCP_MM = 18.75  # the pads reach this far beyond the TCP along z, and as far back
GRIPPER_KG = 0.9
FORCE_LIMIT = 150.0  # N: protective stop


def _link(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])  # fmt: skip


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Axis times angle (rad) of a rotation matrix, the angle in [0, pi]."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rotation) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:  # the axis from the symmetric part; its sign is free at half a turn
        axis = np.sqrt(np.maximum((np.diag(rotation) + 1.0) / 2.0, 0.0))
        k = int(np.argmax(axis))
        signs = np.sign(rotation[k] + rotation[:, k])
        signs[k] = 1.0
        return angle * axis * signs
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    return angle * axis / (2.0 * math.sin(angle))


def rotation_matrix(vector) -> np.ndarray:
    """The rotation matrix of an axis-angle vector (Rodrigues)."""
    vector = np.asarray(vector, float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def pose_matrix(position, vector) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation_matrix(vector), position
    return pose


@dataclass(frozen=True)
class Arm:
    """A six-joint arm of the UR kind as its standard Denavit-Hartenberg table, joint 1 first: link i is
    Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i), with `DH_ALPHA` for every arm of the kind."""

    name: str
    a: tuple[float, ...]
    d: tuple[float, ...]
    joint_limit: tuple[float, ...]  # rad either way
    joint_speed: tuple[float, ...]  # rad/s, data sheet
    payload_kg: float
    reach: float  # m, data sheet

    def forward(self, joints, tcp_offset: float = TCP_OFFSET) -> np.ndarray:
        """The 4 x 4 pose of the TCP in the base frame for six joint angles."""
        pose = np.eye(4)
        for i in range(N):
            pose = pose @ _link(joints[i], self.d[i] + (tcp_offset if i == N - 1 else 0.0), self.a[i], DH_ALPHA[i])
        return pose

    def within_limits(self, joints) -> bool:
        return bool(np.all(np.abs(np.asarray(joints, float)) <= np.array(self.joint_limit) + 1e-9))

    def solutions(self, pose: np.ndarray, tcp_offset: float = TCP_OFFSET) -> list[np.ndarray]:
        """Every set of joint angles in (-pi, pi] that puts the TCP at `pose`: up to eight (shoulder left or right,
        elbow up or down, wrist flipped or not). The closed form for an arm with three parallel axes and a
        spherical-like wrist, as UR's own controller uses."""
        d1, d4, d5, d6 = self.d[0], self.d[3], self.d[4], self.d[5] + tcp_offset
        a2, a3 = self.a[1], self.a[2]
        found = []
        p05 = pose @ np.array([0.0, 0.0, -d6, 1.0])
        reach = math.hypot(p05[0], p05[1])
        if reach < abs(d4) + 1e-9:
            return found
        for shoulder in (1.0, -1.0):
            q1 = math.atan2(p05[1], p05[0]) + shoulder * math.acos(d4 / reach) + math.pi / 2
            s1, c1 = math.sin(q1), math.cos(q1)
            cos5 = (pose[0, 3] * s1 - pose[1, 3] * c1 - d4) / d6
            if abs(cos5) > 1.0 + 1e-9:
                continue
            for wrist in (1.0, -1.0):
                q5 = wrist * math.acos(max(-1.0, min(1.0, cos5)))
                s5 = math.sin(q5)
                inverse = np.linalg.inv(pose)
                if abs(s5) < 1e-9:
                    q6 = 0.0  # wrist 1 and wrist 3 turn about parallel axes: only their sum is fixed
                else:
                    q6 = math.atan2(
                        (-inverse[1, 0] * s1 + inverse[1, 1] * c1) / s5, (inverse[0, 0] * s1 - inverse[0, 1] * c1) / s5
                    )
                t01 = _link(q1, self.d[0], self.a[0], DH_ALPHA[0])
                t45 = _link(q5, self.d[4], self.a[4], DH_ALPHA[4])
                t56 = _link(q6, d6, self.a[5], DH_ALPHA[5])
                t14 = np.linalg.inv(t01) @ pose @ np.linalg.inv(t45 @ t56)
                p13 = t14 @ np.array([0.0, -d4, 0.0, 1.0])
                cos3 = (p13[0] ** 2 + p13[1] ** 2 - a2**2 - a3**2) / (2.0 * a2 * a3)
                if abs(cos3) > 1.0 + 1e-9:
                    continue
                for elbow in (1.0, -1.0):
                    q3 = elbow * math.acos(max(-1.0, min(1.0, cos3)))
                    q2 = math.atan2(-p13[1], -p13[0]) - math.asin(
                        max(-1.0, min(1.0, -a3 * math.sin(q3) / math.hypot(p13[0], p13[1])))
                    )
                    t13 = _link(q2, 0.0, a2, 0.0) @ _link(q3, 0.0, a3, 0.0)
                    t34 = np.linalg.inv(t13) @ t14
                    q4 = math.atan2(t34[1, 0], t34[0, 0])
                    q = np.array([q1, q2, q3, q4, q5, q6])
                    found.append((q + math.pi) % (2.0 * math.pi) - math.pi)
        return found

    def nearest_solution(self, pose: np.ndarray, near, tcp_offset: float = TCP_OFFSET) -> np.ndarray | None:
        """The joint angles for `pose` that are nearest to `near` (largest joint difference smallest), each joint
        taken at the full turn that brings it nearest and stays within its limit; None when the pose is out of reach
        or no solution is within the joint limits."""
        near = np.asarray(near, float)
        best, best_distance = None, math.inf
        for q in self.solutions(pose, tcp_offset):
            q = q + 2.0 * math.pi * np.round((near - q) / (2.0 * math.pi))
            for i in range(N):
                if abs(q[i]) > self.joint_limit[i]:
                    q[i] -= math.copysign(2.0 * math.pi, q[i])
            if not self.within_limits(q):
                continue
            distance = float(np.max(np.abs(q - near)))
            if distance < best_distance:
                best, best_distance = q, distance
        return best


# The lengths are those of the arms that are simulated (MuJoCo Menagerie), which are the published values rounded
# to the millimetre; the UR10e's flange is 16.6 mm nearer wrist 3 than the published d6.
UR10E = Arm(
    name="UR10e",
    a=(0.0, -0.613, -0.571, 0.0, 0.0, 0.0),
    d=(0.181, 0.0, 0.0, 0.174, 0.120, 0.100),
    joint_limit=(2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi),
    joint_speed=tuple(math.radians(v) for v in (120.0, 120.0, 180.0, 180.0, 180.0, 180.0)),
    payload_kg=12.5,
    reach=1.3,
)
UR5E = Arm(
    name="UR5e",
    a=(0.0, -0.425, -0.392, 0.0, 0.0, 0.0),
    d=(0.163, 0.0, 0.0, 0.134, 0.100, 0.100),
    joint_limit=(2 * math.pi, 2 * math.pi, math.pi, 2 * math.pi, 2 * math.pi, 2 * math.pi),
    joint_speed=tuple(math.radians(v) for v in (180.0,) * 6),
    payload_kg=5.0,
    reach=0.85,
)

# The single-arm robot's arm under the names the module had before there was a second arm.
DH_A, DH_D, JOINT_LIMIT, JOINT_SPEED = UR10E.a, UR10E.d, UR10E.joint_limit, UR10E.joint_speed
PAYLOAD_KG, REACH = UR10E.payload_kg, UR10E.reach
forward, solutions, nearest_solution, within_limits = (
    UR10E.forward,
    UR10E.solutions,
    UR10E.nearest_solution,
    UR10E.within_limits,
)
