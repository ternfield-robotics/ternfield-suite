"""G1: the robot as its controller offers it, with no tool or chat code. `G1Env` wraps a running simulation of a
scene built on `model.robot_spec()`: it reads the robot's own state and its cameras, moves the arm with the
controller's inverse kinematics along a joint-space or straight-line path, drives the gripper, and raises the
protective stop. Nothing here knows what else is in the scene: the only things taken from the simulator beyond the
robot's own joints are rendered images and the contact forces on the robot.

A policy that emits tool-pose targets at a fixed rate uses `servo`; the tools in `tools.py` use `move_joints`,
`move_pose` and `set_gripper`, which run through the same `_period`."""

import math
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from ternfield.sim import CONTROL_DT

from . import model, robot
from .cameras import IMAGE_SIZE

DRIVE_LEAD = 0.1  # s: the joint drives follow their target this far behind (kv / kp), fed forward
DRIVE_SPEED = tuple(2.5 * v for v in robot.JOINT_SPEED)  # rad/s the drive target may move, with the feed-forward
DEVIATION_LIMIT = 0.2  # rad between a joint and where its path says it should be: protective stop
RESET_S = 5.0
BACK_OFF_S = 1.0  # after a contact stop the arm goes back over at most this much of the way it came
BACK_OFF_RAD = 0.2  # and no joint further than this from where it stopped
BACK_OFF_LAG = 15  # control periods: the arm is at most this far behind its path when it stops
MIN_JERK_PEAK = 1.875  # peak over mean speed of a minimum-jerk profile
MIN_MOVE_S = 0.2
LINE_STEP_M = 0.002  # a straight line is solved at points this far apart
LINE_STEP_RAD = math.radians(0.5)
LINE_JUMP = 0.2  # rad between neighbouring points of a line: the line passes a singularity
SETTLE_S = 1.5
ARRIVED = 0.003  # rad from the goal on every joint
STILL = 0.01  # rad/s
STREAM_WRENCH = 71  # random stream within the episode seed
FORCE_SD = 1.5  # N, the flange sensor's noise per axis
TORQUE_SD = 0.06  # Nm
# The finger drive's position (rad) against the distance between the pad centres (mm): measured on the model with
# nothing between the fingers; at the last the pads meet.
DRIVE_RAD = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.7988)
PAD_CENTRES_MM = (93.39, 88.9, 84.24, 79.41, 74.43, 69.32, 64.08, 58.73, 53.28, 47.75, 42.14, 36.48, 30.78, 25.05, 19.3, 13.56, 8.0)  # fmt: skip
PAD_THICKNESS_MM = 8.0  # both pads together
FINGER_S = 0.7  # full stroke
# The opening's change per rad of the drive (m/rad), between the table's points: a force on each pad is that many
# times as much force of the drive's actuator.
OPENING_PER_RAD = tuple(-np.diff(PAD_CENTRES_MM) / np.diff(DRIVE_RAD) / 1000.0)
BETWEEN_RAD = tuple((np.array(DRIVE_RAD[1:]) + np.array(DRIVE_RAD[:-1])) / 2.0)
HELD_BACK = 0.5  # share of the motor's force that the lock takes: what the drive stalled on is no longer there
DRIVE_AT_RAD = 0.005  # the drive is at its goal within this
DRIVE_STILL_RAD = 2e-4  # per control period
DRIVE_STILL_PERIODS = 5
DEFAULT_FORCE = 100.0
GRIP_SETTLE_S = 2.0
# Payload compensation: the weight the flange sensor reads is taken for a load the arm carries once it has stayed
# the same while the hand travelled, as a weight does and a thing the hand presses or pulls on does not.
GRAVITY = 9.81
LOAD_FILTER = 0.25  # share of the newest reading in the filtered one
LOAD_BAND_N = 4.0  # the reading is steady within this much, or LOAD_BAND_SHARE of itself if that is more
LOAD_BAND_SHARE = 0.15
LOAD_TRAVEL_M = 0.004  # the hand's travel over which the reading has to stay steady
LOAD_STEADY_S = 0.1  # and the least time
LOAD_GONE_S = 0.5  # the reading has been under the carried weight for this long: that much of the load is gone
LOAD_RISE_N_PER_S = 100.0  # how fast the compensation is brought in; it is taken out as fast as the reading falls
LOAD_NOISE_N = 3.0 * FORCE_SD  # a single reading this far under the filtered one is a load that is going
LEVER_MAX_M = 0.5  # the load's centre of gravity is taken to be no further than this beside the flange
OBJECT_MARGIN_MM = 3.0  # the drive stopped this far from the commanded opening, closing or opening: it stalled on something


@dataclass(frozen=True)
class Rig:
    """Which arm of a model a `G1Env` is. The single-arm robot is the default; the two-arm robot has one per arm."""

    arm: robot.Arm = robot.UR10E
    prefix: str = ""  # before every name of the arm in the model
    first: int = 0  # the arm's six joints among the drives of the simulation
    lead: float = DRIVE_LEAD  # s
    wrench_stream: int = STREAM_WRENCH  # the flange sensor's random stream within the episode seed


def _subtree(m: mujoco.MjModel, root: int) -> set[int]:
    bodies = {root}
    for body in range(root + 1, m.nbody):
        if m.body_parentid[body] in bodies:
            bodies.add(body)
    return bodies


class G1Env:
    """One arm with its gripper in one running simulation. `advance(joint_targets) -> bool` runs one control period
    and says whether the episode has ended; by default it steps the simulation and never ends. `offset()` is where
    the arm's base is in the frame poses are given in, for an arm whose base moves (the two-arm robot's lift)."""

    def __init__(self, sim, seed: int, advance=None, rig: Rig = Rig(), offset=None):
        self.sim = sim
        self.seed = seed
        self.advance = advance or self._step_sim
        self.arm = rig.arm
        self.lead = rig.lead
        self.offset = offset or (lambda: np.zeros(3))
        self._drives = slice(rig.first, rig.first + robot.N)
        m, prefix = sim.model, rig.prefix
        self.base = sim.data.body(prefix + model.BASE).xpos - self.offset()  # the origin of the frame poses are in
        arm = _subtree(m, m.body(prefix + model.BASE).id)
        hand = _subtree(m, m.body(prefix + model.HAND).id)
        self._on_arm = np.isin(m.geom_bodyid, list(arm - hand))
        self._on_hand = np.isin(m.geom_bodyid, list(hand))
        self._flange = m.site(prefix + "attachment_site").id
        self._tcp = m.site(prefix + model.TCP_SITE).id
        self._fingers = m.actuator(prefix + model.FINGERS).id
        self._pads = tuple(m.geom(prefix + model.GRIPPER_PREFIX + side[0]).id for side in model.PADS)
        self.planned = sim.joint_pos()[self._drives].copy()  # where the path says the joints should be now
        self.protective_stop = False
        self.stop_reason = ""
        # Where the path stood in each of the last control periods, the newest last: the way the arm came.
        self._way: deque = deque(maxlen=round(BACK_OFF_S / CONTROL_DT))
        self.back_off_due = False  # a contact stop was raised and the arm has not yet backed off
        self._backing = False  # the arm is backing off: these periods are not part of the way it came
        self._wrench_stream = rig.wrench_stream
        self.commanded_mm = self.opening_mm()
        self._arrived = True  # the finger drive has been at the commanded opening since that was commanded
        self._drivers = [m.joint(f"{prefix}{model.GRIPPER_PREFIX}{side}_driver_joint") for side in model.FINGER_SIDES]
        self._locks = [m.equality(prefix + name).id for name in model.DRIVE_LOCKS]
        self._force = DEFAULT_FORCE  # N at each pad that the motor may press with
        self._locked = False  # the screw holds the drive where it stands
        self._still = 0  # control periods in which the drive has not moved towards its goal
        self._drive_was = float(sim.data.actuator_length[self._fingers])
        self._dofs = sim._vadr[self._drives]
        self._flange_body = int(m.site_bodyid[self._flange])
        self._felt = 0.0  # N: the filtered weight on the flange beyond the gripper's own
        self._carried = 0.0  # N: as much of that as has shown itself to be a load, at most the rated payload
        self._lever = np.zeros(3)  # m: where the load's centre of gravity is from the flange, in the flange's axes
        self._compensated = 0.0  # N: what the drives are fed forward for
        self._steady = (0.0, np.zeros(3), 0)  # the reading, the flange's place and the periods since it last changed
        self._lighter = 0  # control periods in which the reading has been under the carried weight

    # -- what the robot knows about itself -------------------------------------

    def joints(self) -> np.ndarray:
        return self.sim.joint_pos()[self._drives].copy()

    def joint_velocities(self) -> np.ndarray:
        return self.sim.joint_vel()[self._drives].copy()

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        """Position (m) and rotation vector (rad) of the tool frame in the frame poses are given in."""
        data = self.sim.data
        return data.site_xpos[self._tcp] - self.base, robot.rotation_vector(data.site_xmat[self._tcp].reshape(3, 3))

    def opening_mm(self) -> float:
        """The opening as the gripper itself knows it: from the position of its finger drive, as the opening that
        position gives with the fingers parallel. Where the pads really are is not measured."""
        centres = float(np.interp(self.sim.data.actuator_length[self._fingers], DRIVE_RAD, PAD_CENTRES_MM))
        return float(np.clip(centres - PAD_THICKNESS_MM, 0.0, robot.STROKE_MM))

    def _short(self) -> bool:
        return abs(self.opening_mm() - self.commanded_mm) > OBJECT_MARGIN_MM

    def object_detected(self) -> bool:
        """The drive stalled on something on its way to the commanded opening and has stood short of it since.
        Once the drive has been there, what pushes or pulls a finger from outside is not an object."""
        return self._short() and not self._arrived

    def gripper(self) -> dict:
        return {"opening_mm": round(self.opening_mm(), 1), "object_detected": self.object_detected()}

    def tool_load(self) -> tuple[np.ndarray, np.ndarray, float]:
        """What the scene presses on the robot with: the force (N) and the torque about the flange (Nm) on the
        tool, in base axes, and the largest single contact force on the arm's links (N)."""
        m, data = self.sim.model, self.sim.data
        force, torque, on_arm = np.zeros(3), np.zeros(3), 0.0
        flange = data.site_xpos[self._flange]
        wrench = np.zeros(6)
        for i, contact in enumerate(data.contact[: data.ncon]):
            first, second = contact.geom1, contact.geom2
            hand = self._on_hand[first], self._on_hand[second]
            arm = self._on_arm[first], self._on_arm[second]
            if (hand[0] or arm[0]) and (hand[1] or arm[1]):
                continue
            mujoco.mj_contactForce(m, data, i, wrench)
            if arm[0] or arm[1]:
                on_arm = max(on_arm, abs(wrench[0]))
            elif hand[0] or hand[1]:
                pressed = contact.frame.reshape(3, 3).T @ wrench[:3]  # on the second geom, world axes
                pressed = pressed if hand[1] else -pressed
                force += pressed
                torque += np.cross(contact.pos - flange, pressed)
        return force, torque, on_arm

    def wrench(self) -> tuple[np.ndarray, np.ndarray]:
        """The flange sensor's reading: external force (N) and torque (Nm) on the tool in base axes, with the
        tool's own weight taken out and the sensor's noise."""
        return self._sensed(self.tool_load())

    def _sensed(self, load) -> tuple[np.ndarray, np.ndarray]:
        noise = np.random.default_rng([self.seed, self._wrench_stream, self.sim.steps])
        return load[0] + noise.normal(0.0, FORCE_SD, 3), load[1] + noise.normal(0.0, TORQUE_SD, 3)

    def observation(self, cameras) -> dict:
        """What a policy is given each period: the named cameras' images (height x width x 3, uint8), the joint
        angles, the tool pose and the gripper."""
        position, vector = self.tcp()
        return {
            "images": {name: self.sim.render(name, *IMAGE_SIZE) for name in cameras},
            "joints": self.joints(),
            "tcp": {"position": position, "rotation_vector": vector},
            "gripper": self.gripper(),
        }

    # -- one control period ----------------------------------------------------

    def _step_sim(self, targets) -> bool:
        self.sim.step(targets)
        return False

    def _period(self, joints=None, velocity=None) -> bool:
        """Run one control period with the path at `joints` (held where it is by default); True when the episode
        has ended or the robot has stopped itself."""
        if joints is not None and not self.protective_stop:
            self.planned = np.asarray(joints, float)
        lead = np.zeros(robot.N) if velocity is None or self.protective_stop else self.lead * np.asarray(velocity)
        ended = self.advance(self.planned + lead)
        if self.back_off_due and not ended:
            ended = self.back_off()
        return ended or self.protective_stop

    def watch(self) -> None:
        """After every control period (the scene's family calls it): run the finger drive, and raise the protective
        stop when something presses on the robot too hard or a joint is held away from its path."""
        self._drive()
        self._arrived = self._arrived or not self._short()
        if not self._backing:
            self._way.append(self.planned)
        load = self.tool_load()
        self._compensate(load)
        if self.protective_stop:
            return
        if self._pressed(load):
            self.stop("contact force above the limit")
            self.back_off_due = True
        elif np.max(np.abs(self.joints() - self.planned)) > DEVIATION_LIMIT:
            self.stop("a joint was held away from its path")

    def _compensate(self, load) -> None:
        """Feed the drives forward for the weight of what the arm carries, as a controller with a payload estimate
        does. The flange sensor's vertical force counts as carried weight once it has stayed steady while the hand
        travelled LOAD_TRAVEL_M, up to the arm's rated payload; the drives then get the torque that holds as much
        of it as the sensor still reads. What the hand presses down on takes the reading and the compensation
        down; what holds the load back from above adds to the reading but changes with the hand's travel and is
        never counted, so a contact loads the drives as it did without this and is felt as before."""
        data = self.sim.data
        force, torque = self._sensed(load)
        down = -float(force[2])
        self._felt += LOAD_FILTER * (down - self._felt)
        at = data.site_xpos[self._flange]
        band = max(LOAD_BAND_N, LOAD_BAND_SHARE * abs(self._felt))
        level, since, periods = self._steady
        if abs(self._felt - level) > band:
            self._steady = (self._felt, at.copy(), 0)
        else:
            self._steady = (level, since, periods + 1)
            travelled = float(np.linalg.norm(at - since)) > LOAD_TRAVEL_M
            if travelled and periods * CONTROL_DT >= LOAD_STEADY_S and self._felt > self._carried + LOAD_BAND_N:
                self._carried = min(self._felt, self.arm.payload_kg * GRAVITY)
                beside = np.array([torque[1], -torque[0], 0.0]) / self._felt  # weight at r turns the flange by r x F
                beside *= min(1.0, LEVER_MAX_M / max(float(np.linalg.norm(beside)), 1e-9))
                self._lever = data.site_xmat[self._flange].reshape(3, 3).T @ beside
        self._lighter = self._lighter + 1 if self._felt < self._carried - LOAD_BAND_N else 0
        if self._lighter * CONTROL_DT >= LOAD_GONE_S:
            self._carried = self._felt if self._felt > LOAD_BAND_N else 0.0
        if self._carried == 0.0 and self._compensated == 0.0:
            return
        wanted = float(np.clip(min(self._felt, down + LOAD_NOISE_N), 0.0, self._carried))
        self._compensated = min(wanted, self._compensated + LOAD_RISE_N_PER_S * CONTROL_DT)
        jacobian = np.zeros((3, self.sim.model.nv))
        point = at + data.site_xmat[self._flange].reshape(3, 3) @ self._lever
        mujoco.mj_jac(self.sim.model, data, jacobian, None, point, self._flange_body)
        data.qfrc_applied[self._dofs] = jacobian[2, self._dofs] * self._compensated

    def _pressed(self, load=None) -> bool:
        """Something presses on a link or on the hand with more than the limit."""
        force, _, on_arm = load or self.tool_load()
        return on_arm > robot.FORCE_LIMIT or float(np.linalg.norm(force)) > robot.FORCE_LIMIT

    def back_off(self) -> bool:
        """After a contact stop: go back along the way the arm came, at the pace it came, until nothing presses on
        it above the limit, and hold there. Without this the arm held where it stopped, and a contact that still
        read above the limit there stopped every later move in its first control period. Bounded by the length of
        `_way` and by BACK_OFF_RAD; what still presses then (something that follows the arm) is left as it is.
        True when the episode ended meanwhile."""
        self.back_off_due, self._backing = False, True
        stood = self.joints()
        newest = list(self._way)[-BACK_OFF_LAG:]  # the path runs ahead of the arm: begin at the point the arm is at
        ahead = len(newest) - 1 - int(np.argmin([np.max(np.abs(point - stood)) for point in newest])) if newest else 0
        for _ in range(ahead):
            self._way.pop()
        ended = False
        while self._way and self._pressed() and not ended:
            back = self._way.pop()
            if np.max(np.abs(back - stood)) > BACK_OFF_RAD:
                break
            self.planned = back
            ended = bool(self.advance(self.planned))
        self._backing = False
        self.relax()
        return ended

    def stop(self, reason: str) -> None:
        self.protective_stop, self.stop_reason = True, reason
        self.relax()
        self._hold_fingers()

    def relax(self) -> None:
        """Take the place where the arm stands as its target."""
        self.planned = self.joints()
        self.sim.target[self._drives] = self.planned

    def servo(self, position, rotation_vector, opening_mm: float, force_n: float = DEFAULT_FORCE) -> str:
        """The streaming entry point: head for an absolute tool pose and a gripper opening for one control period
        (CONTROL_DT). The drives' own speed limits apply; a far target is approached over many periods. Returns
        "ok", "protective_stop", or "unreachable" (nothing commanded this period)."""
        if self.protective_stop:
            self._period()
            return "protective_stop"
        goal = self.solve(robot.pose_matrix(position, rotation_vector))
        if goal is None:
            self._period()
            return "unreachable"
        reach = np.array(self.arm.joint_speed) * CONTROL_DT
        self._finger_target(opening_mm, force_n)
        step = np.clip(goal - self.planned, -reach, reach)
        self._period(self.planned + step, step / CONTROL_DT)
        return "protective_stop" if self.protective_stop else "ok"

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / CONTROL_DT)):
            if self.advance(self.planned):
                return

    def reset_protective_stop(self) -> None:
        if self.back_off_due:  # the stop was raised while nobody commanded the robot
            self.back_off()
        self.wait(RESET_S)
        self.clear_stop()

    def clear_stop(self) -> None:
        self.protective_stop, self.stop_reason = False, ""
        self.relax()

    # -- moves -----------------------------------------------------------------

    def _in_arm(self, pose: np.ndarray) -> np.ndarray:
        """A tool pose in the arm's own base frame."""
        moved = pose.copy()
        moved[:3, 3] -= self.offset()
        return moved

    def solve(self, pose: np.ndarray) -> np.ndarray | None:
        """The joint angles for a tool pose that are nearest to where the path stands, or None."""
        return self.arm.nearest_solution(self._in_arm(pose), self.planned)

    def unreachable_reason(self, pose: np.ndarray) -> str:
        """Why the controller's inverse kinematics has no answer for a tool pose."""
        return "joint limit" if self.arm.solutions(self._in_arm(pose)) else "out of reach"

    def plan_joints(self, goal, speed: float) -> np.ndarray:
        """Minimum-jerk joint path from where the path stands to `goal`, one row per control period."""
        goal = np.asarray(goal, float)
        delta = goal - self.planned
        slowest = float(np.max(np.abs(delta) / (speed * np.array(self.arm.joint_speed))))
        duration = max(MIN_MOVE_S, MIN_JERK_PEAK * slowest)
        return self.planned + np.outer(min_jerk(duration), delta)

    def plan_line(self, pose: np.ndarray, speed: float) -> tuple[np.ndarray | None, str]:
        """Joint path that takes the TCP along a straight line, turning evenly, to `pose`; or None and the reason."""
        start, pose = self.arm.forward(self.planned), self._in_arm(pose)
        offset = pose[:3, 3] - start[:3, 3]
        turn = robot.rotation_vector(start[:3, :3].T @ pose[:3, :3])
        distance, angle = float(np.linalg.norm(offset)), float(np.linalg.norm(turn))
        count = max(2, math.ceil(max(distance / LINE_STEP_M, angle / LINE_STEP_RAD)) + 1)
        points = [self.planned]
        for share in np.linspace(0.0, 1.0, count)[1:]:
            at = np.eye(4)
            at[:3, :3] = start[:3, :3] @ robot.rotation_matrix(share * turn)
            at[:3, 3] = start[:3, 3] + share * offset
            joints = self.arm.nearest_solution(at, points[-1])
            if joints is None:
                return None, "joint limit" if self.arm.solutions(at) else "out of reach"
            if np.max(np.abs(joints - points[-1])) > LINE_JUMP:
                return None, "singularity on the line"
            points.append(joints)
        points = np.array(points)
        duration = max(MIN_MOVE_S, MIN_JERK_PEAK * max(distance / robot.TCP_SPEED, angle / robot.TCP_TURN_SPEED) / speed)
        shares = np.linspace(0.0, 1.0, count)
        for _ in range(3):  # stretch the time until no joint is asked for more than its top speed
            profile = min_jerk(duration)
            path = np.column_stack([np.interp(profile, shares, points[:, j]) for j in range(robot.N)])
            steps = np.abs(np.diff(path, axis=0, prepend=points[:1]))
            excess = float(np.max(steps / (np.array(self.arm.joint_speed) * CONTROL_DT)))
            if excess <= 1.0:
                break
            duration *= 1.05 * excess
        return path, ""

    def follow(self, path: np.ndarray) -> str:
        """Run a joint path and wait for the arm to arrive: "ok", "blocked" (it came to rest short of the goal and
        now targets where it stands) or "protective_stop"."""
        previous = self.planned
        for joints in path:
            ended = self._period(joints, (joints - previous) / CONTROL_DT)
            previous = joints
            if ended:
                return "protective_stop" if self.protective_stop else "ok"
        for _ in range(round(SETTLE_S / CONTROL_DT)):
            error = float(np.max(np.abs(self.joints() - self.planned)))
            if error < ARRIVED and float(np.max(np.abs(self.joint_velocities()))) < STILL:
                return "ok"
            if self._period():
                return "protective_stop" if self.protective_stop else "ok"
        if float(np.max(np.abs(self.joints() - self.planned))) < ARRIVED:
            return "ok"
        self.relax()
        return "blocked"

    # -- gripper ---------------------------------------------------------------

    def _finger_target(self, opening_mm: float, force_n: float) -> None:
        commanded = float(np.clip(opening_mm, 0.0, robot.STROKE_MM))
        force = float(np.clip(force_n, *robot.FORCE_N))
        if (commanded, force) != (self.commanded_mm, self._force):
            self._arrived = self._arrived and commanded == self.commanded_mm
            self.commanded_mm, self._force = commanded, force
            self._unlock()

    def _hold_fingers(self) -> None:
        """Take the opening the finger drive is on its way through as the commanded one: a move of the fingers
        that a protective stop cuts short is given up, not left half done with the old command standing."""
        if self.sim.data.ctrl[self._fingers] != self._drive_goal():
            self.commanded_mm = self.opening_mm()

    def _drive_goal(self) -> float:
        """The drive position (rad) that stands for the commanded opening."""
        return float(np.interp(self.commanded_mm + PAD_THICKNESS_MM, PAD_CENTRES_MM[::-1], DRIVE_RAD[::-1]))

    def _lock(self) -> None:
        """Hold each driver joint where it stands."""
        m, data = self.sim.model, self.sim.data
        for lock, driver in zip(self._locks, self._drivers):
            m.eq_data[lock, 0] = data.qpos[driver.qposadr[0]]
        data.eq_active[self._locks] = 1
        self._locked = True

    def _unlock(self) -> None:
        self.sim.data.eq_active[self._locks] = 0
        self._locked, self._still = False, 0

    def _lock_force(self) -> float:
        """What the locks press on the drive with, as actuator force, positive towards closed."""
        data = self.sim.data
        rows = (data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & np.isin(data.efc_id, self._locks)
        return float(data.efc_force[rows].sum())

    def _drive(self) -> None:
        """One control period of the finger drive: a motor on a screw that outside force cannot turn. The motor
        pushes the drive towards the commanded opening with at most the commanded force. When the drive has stopped
        getting nearer, there or on something in its way, the screw holds it against whatever pushes or pulls,
        and the motor goes on pressing. If then the screw alone is what holds the motor back, what the drive
        stalled on has gone, and the drive runs on."""
        m, data, fingers = self.sim.model, self.sim.data, self._fingers
        at, goal = float(data.actuator_length[fingers]), self._drive_goal()
        limit = self._force * float(np.interp(at, BETWEEN_RAD, OPENING_PER_RAD))
        m.actuator_forcerange[fingers] = [-limit, limit]
        nearer = abs(goal - self._drive_was) - abs(goal - at)
        self._still = self._still + 1 if nearer < DRIVE_STILL_RAD else 0
        self._drive_was = at
        if self._locked:
            held_back = -math.copysign(1.0, goal - at) * self._lock_force()
            if abs(goal - at) < DRIVE_AT_RAD or held_back < HELD_BACK * limit:
                return
            self._unlock()
        reach = (DRIVE_RAD[-1] - DRIVE_RAD[0]) * CONTROL_DT / FINGER_S
        data.ctrl[fingers] += float(np.clip(goal - data.ctrl[fingers], -reach, reach))
        if data.ctrl[fingers] == goal and self._still >= DRIVE_STILL_PERIODS:
            self._lock()

    def set_gripper(self, opening_mm: float, force_n: float) -> str:
        """Move the fingers to an opening and wait until they stand still: "ok" or "protective_stop"."""
        self._finger_target(opening_mm, force_n)
        self._arrived = False
        self._unlock()
        for _ in range(round((FINGER_S + GRIP_SETTLE_S) / CONTROL_DT)):
            if self._period() or self._locked:
                break
        return "protective_stop" if self.protective_stop else "ok"


def min_jerk(duration: float) -> np.ndarray:
    """Shares of the way at each control period of a minimum-jerk move, ending at 1."""
    steps = max(1, math.ceil(duration / CONTROL_DT))
    s = np.arange(1, steps + 1) / steps
    return 10 * s**3 - 15 * s**4 + 6 * s**5

