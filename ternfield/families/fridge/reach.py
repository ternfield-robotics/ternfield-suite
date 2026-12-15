"""fridge: a person's judgement of clearances, for the scripted reference. A second copy of the cell, never stepped,
is set to where things are and to joint angles the reference thinks of sending, and asked whether the robot would
touch anything there. Nothing here drives the robot."""

import copy
import math

import mujoco
import numpy as np

from ternfield.general import dual_model, robot
from ternfield.general.env import LINE_JUMP, LINE_STEP_M, LINE_STEP_RAD
from ternfield.sim import Sim

ARM = dual_model.ARM
HELD_ROOM = 0.002  # m between what a hand carries and anything else
ROOM = 0.008  # m kept between the robot and everything else, and between its two arms
SELF_DEPTH = 0.0005  # m the links of one arm may overlap (neighbours in the model do)
LINE_STEP = 0.02  # m between the places along a straight move that are looked at
TURN_STEP = 0.10  # rad of tool rotation between them
JOINT_STEP = 0.06  # rad between the places along a joint move that are looked at
JUMP = 0.5  # rad a joint may differ between two neighbouring places of a straight move


def tool(position, yaw: float) -> np.ndarray:
    """The pose of a level tool: z along `yaw` in the floor plane, the fingers closing level, y up."""
    pose = np.eye(4)
    pose[:3, 0] = (-math.sin(yaw), math.cos(yaw), 0.0)
    pose[:3, 1] = (0.0, 0.0, 1.0)
    pose[:3, 2] = (math.cos(yaw), math.sin(yaw), 0.0)
    pose[:3, 3] = position
    return pose


def forward(side: str, lift: float, joints) -> np.ndarray:
    """The tool's pose in the robot frame."""
    pose = ARM.forward(joints)
    pose[:3, 3] += dual_model.mount(side, lift)
    return pose


def local(side: str, lift: float, pose: np.ndarray) -> np.ndarray:
    local = pose.copy()
    local[:3, 3] -= dual_model.mount(side, lift)
    return local


def solutions(side: str, lift: float, pose: np.ndarray) -> list[np.ndarray]:
    return [q for q in ARM.solutions(local(side, lift, pose)) if ARM.within_limits(q)]


def between(start: np.ndarray, goal: np.ndarray, share: float) -> np.ndarray:
    """The pose a straight move from `start` to `goal` has after `share` of its way."""
    pose = np.eye(4)
    turn = robot.rotation_vector(start[:3, :3].T @ goal[:3, :3])
    pose[:3, :3] = start[:3, :3] @ robot.rotation_matrix(share * turn)
    pose[:3, 3] = start[:3, 3] + share * (goal[:3, 3] - start[:3, 3])
    return pose


class Reach:
    def __init__(self, sim: Sim):
        self.source = sim.data
        self.model = m = copy.copy(sim.model)
        self.data = mujoco.MjData(m)
        self.adr = {name: int(m.joint(m.actuator(name).trnid[0]).qposadr[0]) for name in dual_model.DRIVES}
        self.part = {}  # body of the robot -> "left", "right" or "frame"
        for body in range(1, m.nbody):
            root = body
            while m.body_parentid[root] != 0:
                root = m.body_parentid[root]
            if root == m.body("mobile_base").id:
                name = m.body(body).name
                self.part[body] = next((side for side in dual_model.SIDES if name.startswith(f"{side}_")), "frame")
        self.hands = {body for body in self.part if "_g_" in m.body(body).name}
        for geom in range(m.ngeom):
            if m.geom_bodyid[geom] in self.part:
                m.geom_margin[geom] = ROOM
        self.held = {}  # body a hand carries -> (side, free joint's address, its pose in the tool's frame)
        self.look()

    def look(self) -> None:
        """Take everything as it stands in the cell now, nothing in a hand."""
        self.data.qpos[:] = self.source.qpos
        self.held = {}

    def imagine(self, joint: str, value: float) -> None:
        """Think one joint of the scene somewhere else, a door open for one."""
        self.data.qpos[self.model.joint(joint).qposadr[0]] = value

    def away(self, body: str) -> None:
        """Think a free body out of the cell: one that gives way to what is pushed against it."""
        self.data.qpos[self.model.joint(f"{body}_joint").qposadr[0] + 2] = -5.0

    def hold(self, side: str, body: str, lift: float, joints) -> None:
        """Think a free body carried along by a hand from now on, as it stands to the hand at these joint angles."""
        m = self.model
        address = int(m.joint(f"{body}_joint").qposadr[0])
        pose = np.eye(4)
        pose[:3, 3] = self.data.qpos[address : address + 3]
        turned = np.zeros(9)  # a slice of `pose` reshaped would be a copy, and the turn lost
        mujoco.mju_quat2Mat(turned, self.data.qpos[address + 3 : address + 7])
        pose[:3, :3] = turned.reshape(3, 3)
        self.held[m.body(body).id] = side, address, np.linalg.inv(forward(side, lift, joints)) @ pose
        for geom in range(m.ngeom):
            if m.geom_bodyid[geom] == m.body(body).id:
                m.geom_margin[geom] = HELD_ROOM

    def let_go(self) -> None:
        """Think what the hands carry left standing where it was last thought."""
        self.held = {}

    def touching(self, lift: float, arms: dict, ignore: tuple = ()) -> tuple[str, str] | None:
        """With the lift and the arms (side -> joint angles) there: the first two things of which one is the robot
        that are nearer than `ROOM`, or None. `ignore` lists (side, body) pairs of which the hand may touch the
        body: what it holds. The arm's links may not. What a hand carries (`hold`) goes with it and may come no
        nearer than `HELD_ROOM` to anything but that hand."""
        m, data = self.model, self.data
        data.qpos[self.adr["lift"]] = lift
        for side, joints in arms.items():
            for name, angle in zip(dual_model.ARM_DRIVES, joints):
                data.qpos[self.adr[f"{side}_{name}"]] = angle
        for side, address, in_tool in self.held.values():
            pose = forward(side, lift, arms[side]) @ in_tool
            data.qpos[address : address + 3] = pose[:3, 3]
            mujoco.mju_mat2Quat(data.qpos[address + 3 : address + 7], pose[:3, :3].reshape(9))
        mujoco.mj_kinematics(m, data)
        mujoco.mj_collision(m, data)
        allowed = {(side, m.body(body).id) for side, body in ignore}
        for contact in data.contact[: data.ncon]:
            first, second = int(m.geom_bodyid[contact.geom1]), int(m.geom_bodyid[contact.geom2])
            parts = self.part.get(first), self.part.get(second)
            carried = [self.held[body][0] for body in (first, second) if body in self.held]
            if carried:
                hand = first in self.hands or second in self.hands
                if (hand and carried[0] in parts) or contact.dist >= HELD_ROOM:
                    continue
                return m.body(first).name, m.body(second).name
            if parts == (None, None):
                continue
            if parts[0] == parts[1]:
                if contact.dist >= -SELF_DEPTH:
                    continue
            elif contact.dist >= ROOM:
                continue
            elif (first in self.hands and (parts[0], second) in allowed) or (
                second in self.hands and (parts[1], first) in allowed
            ):
                continue
            return m.body(first).name, m.body(second).name
        return None

    def joint_way(self, lift: float, side: str, start, goal, others: dict, ignore: tuple = ()) -> bool:
        """Whether the arm can go from `start` to `goal`, all joints together, clear of everything."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        steps = max(1, math.ceil(float(np.max(np.abs(goal - start))) / JOINT_STEP))
        return all(
            self.touching(lift, {**others, side: start + k / steps * (goal - start)}, ignore) is None
            for k in range(steps + 1)
        )

    def fold(self, lift: float, side: str, start, goal, others: dict, ignore: tuple = (), can=None) -> list | None:
        """Joint moves that take the arm from `start` to `goal` clear of everything: one, or two with the base
        joint turned first or last while the rest of the arm keeps its shape. None when none of these is clear.
        `can(start, stop)`, when given, says whether the caller is able to command one such move."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        turned_first, turned_last = np.array([goal[0], *start[1:]]), np.array([start[0], *goal[1:]])
        for stops in ((goal,), (turned_first, goal), (turned_last, goal)):
            at, clear = start, True
            for stop in stops:
                clear = (
                    clear and (can is None or can(at, stop)) and self.joint_way(lift, side, at, stop, others, ignore)
                )
                at = stop
            if clear:
                return list(stops)
        return None

    def fold_to(self, lift: float, side: str, start, goal, others: dict, ignore: tuple = (), can=None) -> list | None:
        """`fold` to the joint angles `goal` or to the same with the base joint a full turn on, whichever is clear,
        the nearer first: the short way around often passes through the column."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        goals = [goal + (turn, 0.0, 0.0, 0.0, 0.0, 0.0) for turn in (0.0, 2 * math.pi, -2 * math.pi)]
        for turned in sorted(goals, key=lambda q: abs(q[0] - start[0])):
            stops = ARM.within_limits(turned) and self.fold(lift, side, start, turned, others, ignore, can)
            if stops:
                return stops
        return None

    def line(self, lift: float, side: str, start, goal: np.ndarray, others: dict, ignore: tuple = ()) -> list | None:
        """The joint angles along a straight move of the tool from where it is at `start` to the pose `goal`, the arm
        folded the same way throughout and clear of everything; None when there is no such way, or when the robot's
        controller would refuse the line for a singularity on it."""
        first = forward(side, lift, start)
        turn = float(np.linalg.norm(robot.rotation_vector(first[:3, :3].T @ goal[:3, :3])))
        distance = float(np.linalg.norm(goal[:3, 3] - first[:3, 3]))
        steps = max(1, math.ceil(max(distance / LINE_STEP, turn / TURN_STEP)))
        joints, way = np.asarray(start, float), []
        for k in range(1, steps + 1):
            found = ARM.nearest_solution(local(side, lift, between(first, goal, k / steps)), joints)
            if found is None or float(np.max(np.abs(found - joints))) > JUMP:
                return None
            if self.touching(lift, {**others, side: found}, ignore) is not None:
                return None
            joints = found
            way.append(found)
        return way if self._controller_takes(side, lift, start, first, goal, distance, turn, joints) else None

    def _controller_takes(self, side: str, lift: float, start, first, goal, distance, turn, end) -> bool:
        """Whether the controller's own solution of the line, at its finer steps, goes through and ends at `end`."""
        steps = max(1, math.ceil(max(distance / LINE_STEP_M, turn / LINE_STEP_RAD)))
        joints = np.asarray(start, float)
        for k in range(1, steps + 1):
            found = ARM.nearest_solution(local(side, lift, between(first, goal, k / steps)), joints)
            if found is None or float(np.max(np.abs(found - joints))) > LINE_JUMP:
                return False
            joints = found
        return float(np.max(np.abs(joints - end))) < 1e-3
