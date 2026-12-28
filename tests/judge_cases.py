"""Helpers for tests that put a station into a state and ask the judge: an episode on a public layout, bodies set
by hand, the cell left to run, the verdict."""

import mujoco
import numpy as np

import ternfield.run  # noqa: F401  loads the families
from ternfield.agent import AgentSession
from ternfield.seeds import PUBLIC_MASTER, episode_seed


def session(job: str, slot: int | None = None) -> AgentSession:
    """An episode on a public slot of the job (the scenes the published runs use)."""
    return AgentSession(job, episode_seed(PUBLIC_MASTER, "public", 0 if slot is None else slot), "state")


def verdict(s: AgentSession) -> dict:
    """End the job as the robot would (finish) and return the judge's verdict."""
    if not s.done:
        s.call("finish", {"message": "Done."})
    result = s.result()
    return {"success": bool(result["success"]), "code": result["diagnosis"], "end": result["end_reason"], "metrics": result["metrics"]}


def steps(s: AgentSession, n: int) -> None:
    """Let the cell run n control periods with the robot holding still (the judge watching)."""
    for _ in range(n):
        s.step()


def put(s: AgentSession, body: str, position=None, rotation=None, velocity=None) -> None:
    """Set a free body's pose in the world (rotation: 3 x 3 matrix)."""
    m, d = s.sim.model, s.sim.data
    joint = m.body(body).jntadr[0]
    q, v = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
    if position is not None:
        d.qpos[q : q + 3] = position
    if rotation is not None:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=float).reshape(9))
        d.qpos[q + 3 : q + 7] = quat
    d.qvel[v : v + 6] = 0.0 if velocity is None else velocity
    mujoco.mj_forward(m, d)


def pose(s: AgentSession, body: str):
    b = s.sim.data.body(body)
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()
