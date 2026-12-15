"""Joint-space waypoints for straight-line TCP moves with a top-down gripper."""

import math

import mujoco
import numpy as np

from ternfield.ik import solve_ik
from ternfield.sim import CONTROL_DT

TCP_SPEED = 0.15  # m/s, mean speed along a move
YAW_SPEED = 1.5  # rad/s
MIN_DURATION = 0.2
REACHABLE_POS_ERR = 0.002
REACHABLE_ROT_ERR = 0.02


def reachable(model, scratch: mujoco.MjData, site_id: int, pos, yaw: float, q_seed) -> bool:
    _, pos_err, rot_err = solve_ik(model, scratch, site_id, np.asarray(pos), yaw, q_seed, iterations=200)
    return pos_err <= REACHABLE_POS_ERR and rot_err <= REACHABLE_ROT_ERR


def cartesian_path(
    model, scratch: mujoco.MjData, site_id: int, start_pos, start_yaw: float, goal_pos, goal_yaw: float, q_seed
) -> list[np.ndarray]:
    """One arm joint target per control step along a minimum-jerk straight line."""
    start_pos, goal_pos = np.asarray(start_pos), np.asarray(goal_pos)
    distance = float(np.linalg.norm(goal_pos - start_pos))
    duration = max(distance / TCP_SPEED, abs(goal_yaw - start_yaw) / YAW_SPEED, MIN_DURATION)
    n_steps = math.ceil(duration / CONTROL_DT)
    q = np.asarray(q_seed, dtype=float)
    path = []
    for i in range(1, n_steps + 1):
        u = i / n_steps
        s = u * u * u * (10 - 15 * u + 6 * u * u)
        pos = start_pos + s * (goal_pos - start_pos)
        yaw = start_yaw + s * (goal_yaw - start_yaw)
        q, _, _ = solve_ik(model, scratch, site_id, pos, yaw, q, iterations=3)
        path.append(q)
    return path
