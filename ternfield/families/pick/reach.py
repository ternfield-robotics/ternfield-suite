"""pick: whether the arm can stand at a tool pose without touching the tote, the carton or a package. The reference asks
this before it goes down into a container: the wrist of the arm is wider than the gripper and meets the rim
where the tool is deep inside and near a wall. The arm is put at the pose in a copy of the simulation's state and
its distance to the containers' walls and to the packages is measured there; nothing moves in the simulation itself."""

import mujoco
import numpy as np

from ternfield.general import model, robot
from ternfield.sim import Sim

from . import layout as L

ARM_JOINTS = 6  # they come first in the model
ROOM = 0.006  # m kept between the arm and a wall
CONTAINERS = ("tote", "carton")


class Reach:
    def __init__(self, sim: Sim):
        self.model, self.sim = sim.model, sim
        self.scratch = mujoco.MjData(sim.model)
        m = sim.model
        base, root = m.body(model.BASE).id, m.body_rootid
        solid = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        hand = sim.state.robot._on_hand  # the open gripper is checked as points, at the opening it will have: grasp.fits
        self.arm = [g for g in range(m.ngeom) if solid[g] and not hand[g] and root[m.geom_bodyid[g]] == root[base] and m.geom_bodyid[g] != 0]  # fmt: skip
        fixed = {m.body(name).id for name in CONTAINERS}
        loose = {m.body(package.name).id for package in sim.scene.extra.packages}
        self.others = [(g, int(m.geom_bodyid[g])) for g in range(m.ngeom) if solid[g] and m.geom_bodyid[g] in fixed | loose]

    def joints(self, position, rotation, near) -> np.ndarray | None:
        """The joint angles `move_pose` would take the arm to for a tool pose given in the world, from `near`."""
        pose = robot.pose_matrix(np.asarray(position) - L.BASE, robot.rotation_vector(rotation))
        return robot.nearest_solution(pose, near)

    def clear(self, joints, but: str) -> bool:
        """With the arm at these joint angles its links are clear of the walls and of
        every package but the one named: the one it holds or goes down around."""
        m, scratch, skip = self.model, self.scratch, self.model.body(but).id
        scratch.qpos[:] = self.sim.data.qpos
        scratch.qpos[:ARM_JOINTS] = joints
        mujoco.mj_kinematics(m, scratch)
        return all(mujoco.mj_geomDistance(m, scratch, a, b, ROOM, None) >= ROOM for b, body in self.others if body != skip for a in self.arm)
