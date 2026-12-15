"""Damped-least-squares inverse kinematics for the top-down gripper pose."""

import mujoco
import numpy as np

N_ARM = 6
DAMPING = 0.05
MAX_JOINT_STEP = 0.2
CONVERGED_POS = 1e-5
CONVERGED_ROT = 1e-4


def top_down_rotation(yaw: float) -> np.ndarray:
    """Site rotation with the approach axis (site z) pointing down.

    At yaw 0 the fingers open along table y; yaw rotates the gripper about table z.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-c, -s, 0.0], [-s, c, 0.0], [0.0, 0.0, -1.0]])


def heading_of(rotation: np.ndarray) -> float:
    """Yaw of the gripper in (-pi, pi]: the angle that `top_down_rotation` was given, not folded.

    The fingers are the same after half a turn but the wrist is not, so this is the
    value to use wherever a yaw goes back into a motion.
    """
    return float(np.arctan2(-rotation[0, 1], rotation[1, 1]))


def yaw_of(rotation: np.ndarray) -> float:
    """Yaw of the finger axis (site y), folded into (-pi/2, pi/2]."""
    yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
    if yaw > np.pi / 2:
        yaw -= np.pi
    elif yaw <= -np.pi / 2:
        yaw += np.pi
    return float(yaw)


def pose_error(data: mujoco.MjData, site_id: int, pos: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    current = data.site_xmat[site_id].reshape(3, 3)
    rot_err = 0.5 * np.cross(current.T, rotation.T).sum(axis=0)
    return np.concatenate([pos - data.site_xpos[site_id], rot_err])


def solve_ik(
    model: mujoco.MjModel,
    scratch: mujoco.MjData,
    site_id: int,
    pos: np.ndarray,
    yaw: float,
    q_init: np.ndarray,
    iterations: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Iterate DLS from q_init; returns (arm joints, position error m, rotation error rad).

    `scratch` is a private MjData used for kinematics only, never the simulated one.
    """
    rotation = top_down_rotation(yaw)
    lower, upper = model.jnt_range[:N_ARM, 0], model.jnt_range[:N_ARM, 1]
    q = np.clip(q_init, lower, upper)
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    for _ in range(iterations):
        scratch.qpos[:N_ARM] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        err = pose_error(scratch, site_id, pos, rotation)
        if np.linalg.norm(err[:3]) < CONVERGED_POS and np.linalg.norm(err[3:]) < CONVERGED_ROT:
            break
        mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, site_id)
        jac = np.vstack([jac_pos[:, :N_ARM], jac_rot[:, :N_ARM]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING**2 * np.eye(6), err)
        scale = np.max(np.abs(dq)) / MAX_JOINT_STEP
        if scale > 1.0:
            dq /= scale
        q = np.clip(q + dq, lower, upper)
    scratch.qpos[:N_ARM] = q
    mujoco.mj_kinematics(model, scratch)
    err = pose_error(scratch, site_id, pos, rotation)
    return q, float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))
