"""G1: the two-arm robot as its controller offers it. `DualEnv` is two `G1Env` arms on one lift: an arm that is
not commanded holds where its path stands, a protective stop of one arm stops both and the lift, and `follow`
moves any of the three together. As in `env.py`, nothing here knows what else is in the scene."""

import math

import numpy as np

from ternfield.sim import CONTROL_DT

from . import dual_model, robot
from .env import ARRIVED, MIN_JERK_PEAK, MIN_MOVE_S, RESET_S, SETTLE_S, STILL, STREAM_WRENCH, G1Env, Rig, min_jerk

SIDES = dual_model.SIDES
ARM_LEAD = 0.2  # s: kv / kp of the UR5e's drives
ARM_DRIVE_SPEED = tuple(2.5 * v for v in dual_model.ARM.joint_speed)
LIFT_LEAD = dual_model.LIFT_DAMPING / dual_model.LIFT_GAIN
LIFT_DEVIATION = 0.02  # m between the carriage and where its path says it should be: protective stop
LIFT_ARRIVED = 0.001  # m
LIFT_STILL = 0.002  # m/s
# Left: upper arm up and back, hand above the shoulder looking forward and down, clear of a door that swings past the
# robot's left. Right: hand level in front of the chest, pointing forward, elbow up. Each arm is folded the way that
# reaches furthest around its own side without passing a singular pose.
HOME_ARM = {
    "left": (math.pi, -2.2, 1.0, 0.9, math.pi / 2, math.pi),
    "right": (-3.1110, -1.1666, 2.6576, -1.4910, 1.6014, 0.0),
}
HOME_LIFT = 0.35
HOME = (HOME_LIFT, *HOME_ARM["left"], *HOME_ARM["right"])
# A real arm's drives hold their place under a steady load; a plain position drive gives way by load / stiffness,
# 4 mrad at a UR5e wrist that carries a 1 kg carton. While an arm's path stands still its target is therefore
# trimmed towards zero error, at most by TRIM_MAX: 5 N m at a wrist and 20 N m at a shoulder, some 30 N at the
# hand, so that an arm resting against something fixed presses on it far below the force limit.
TRIM_RATE = 5.0  # 1/s
TRIM_MAX = 0.01  # rad
DRIVE_SPEED = (2.5 * dual_model.LIFT_SPEED, *ARM_DRIVE_SPEED, *ARM_DRIVE_SPEED)


class Arm(G1Env):
    """One arm of the two, with the trim of its drives' targets."""

    def __init__(self, *args, **kwargs):
        self.trim = np.zeros(robot.N)
        super().__init__(*args, **kwargs)

    def relax(self) -> None:
        super().relax()
        self.trim[:] = 0.0

    def settle_trim(self) -> None:
        """One control period of standing still under load."""
        self.trim = np.clip(self.trim + TRIM_RATE * CONTROL_DT * (self.planned - self.joints()), -TRIM_MAX, TRIM_MAX)


class DualEnv:
    """`advance(targets) -> bool` runs one control period with the 13 drive targets (lift, left arm, right arm) and
    says whether the episode has ended; by default it steps the simulation and never ends."""

    def __init__(self, sim, seed: int, advance=None):
        self.sim = sim
        self.advance = advance or self._step_sim
        self.lift_planned = self.lift_m()
        self._stopped = False  # the stop of one has been passed on to all
        self.arms = {
            side: Arm(
                sim, seed, advance=lambda targets, side=side: self._advance({side: targets}),
                rig=Rig(dual_model.ARM, f"{side}_", 1 + index * robot.N, ARM_LEAD, STREAM_WRENCH + index),
                offset=lambda side=side: dual_model.mount(side, self.lift_m()),
            )
            for index, side in enumerate(SIDES)
        }  # fmt: skip

    def lift_m(self) -> float:
        return float(self.sim.joint_pos()[0])

    @property
    def protective_stop(self) -> bool:
        return any(arm.protective_stop for arm in self.arms.values())

    @property
    def stop_reason(self) -> str:
        return next((arm.stop_reason for arm in self.arms.values() if arm.protective_stop), "")

    def _step_sim(self, targets) -> bool:
        self.sim.step(targets)
        return False

    def _advance(self, arm_targets: dict | None = None, lift_target: float | None = None) -> bool:
        """One control period: the drives named go to their targets, the others hold where their paths stand."""
        held = {side: arm.planned for side, arm in self.arms.items()} | (arm_targets or {})
        for side, arm in self.arms.items():
            if np.array_equal(held[side], arm.planned) and not arm.protective_stop:
                arm.settle_trim()
        lift = self.lift_planned if lift_target is None else lift_target
        ended = bool(self.advance(np.concatenate([[lift], *(held[side] + self.arms[side].trim for side in SIDES)])))
        for arm in self.arms.values():
            if arm.back_off_due and not ended:
                ended = arm.back_off()
        return ended

    def watch(self) -> None:
        """After every control period (the scene's family calls it): each arm's own watch, and one stop for all."""
        for arm in self.arms.values():
            arm.watch()
        reason = self.stop_reason
        if not reason and abs(self.lift_m() - self.lift_planned) > LIFT_DEVIATION:
            reason = "the lift was held away from its path"
        if reason and not self._stopped:
            self._stop_all(reason)
        self._stopped = bool(reason)

    def _stop_all(self, reason: str) -> None:
        for arm in self.arms.values():
            if not arm.protective_stop:
                arm.stop(reason)
        self._relax_lift()

    def _relax_lift(self) -> None:
        self.lift_planned = self.lift_m()
        self.sim.target[0] = self.lift_planned

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / CONTROL_DT)):
            if self._advance():
                return

    def reset_protective_stop(self) -> None:
        for arm in self.arms.values():
            if arm.back_off_due:  # the stop was raised while nobody commanded the robot
                arm.back_off()
        self.wait(RESET_S)
        for arm in self.arms.values():
            arm.clear_stop()
        self._relax_lift()

    def plan_lift(self, height: float, speed: float) -> np.ndarray:
        """Minimum-jerk path of the carriage from where its path stands, one height per control period."""
        delta = height - self.lift_planned
        duration = max(MIN_MOVE_S, MIN_JERK_PEAK * abs(delta) / (speed * dual_model.LIFT_SPEED))
        return self.lift_planned + min_jerk(duration) * delta

    def plan_all(self, goals: dict, lift: float | None, speed: float) -> tuple[dict, np.ndarray | None]:
        """Paths that take the arms named to their joint goals and the lift to its height together: each as it
        would move alone at `speed`, stretched to the time of the slowest."""
        paths = {side: self.arms[side].plan_joints(goal, speed) for side, goal in goals.items()}
        lift_path = None if lift is None else self.plan_lift(lift, speed)
        steps = max(len(path) for path in [*paths.values(), *([] if lift_path is None else [lift_path])])
        shares = min_jerk(steps * CONTROL_DT)
        for side, goal in goals.items():
            planned = self.arms[side].planned
            paths[side] = planned + np.outer(shares, np.asarray(goal, float) - planned)
        if lift_path is not None:
            lift_path = self.lift_planned + shares * (lift - self.lift_planned)
        return paths, lift_path

    def follow(self, paths: dict, lift_path: np.ndarray | None = None) -> str:
        """Run joint paths of equal length for any of the arms and a path of the lift together, and wait for all
        to arrive: "ok", "blocked" (something came to rest short of its goal; all now hold where they stand) or
        "protective_stop"."""
        steps = len(lift_path) if lift_path is not None else len(next(iter(paths.values())))
        for k in range(steps):
            targets, lift_target = {}, None
            for side, path in paths.items():
                arm = self.arms[side]
                targets[side] = path[k] + arm.lead * (path[k] - arm.planned) / CONTROL_DT
                arm.planned = path[k]
            if lift_path is not None:
                lift_target = lift_path[k] + LIFT_LEAD * (lift_path[k] - self.lift_planned) / CONTROL_DT
                self.lift_planned = float(lift_path[k])
            if self._advance(targets, lift_target) or self.protective_stop:
                return "protective_stop" if self.protective_stop else "ok"
        for _ in range(round(SETTLE_S / CONTROL_DT)):
            if self._arrived(paths, still=True):
                return "ok"
            if self._advance() or self.protective_stop:
                return "protective_stop" if self.protective_stop else "ok"
        if self._arrived(paths, still=False):
            return "ok"
        for side in paths:
            self.arms[side].relax()
        self._relax_lift()
        return "blocked"

    def _arrived(self, paths: dict, still: bool) -> bool:
        arms = [self.arms[side] for side in paths]
        at = all(float(np.max(np.abs(arm.joints() - arm.planned))) < ARRIVED for arm in arms)
        at = at and abs(self.lift_m() - self.lift_planned) < LIFT_ARRIVED
        if not still:
            return at
        slow = all(float(np.max(np.abs(arm.joint_velocities()))) < STILL for arm in arms)
        return at and slow and abs(float(self.sim.joint_vel()[0])) < LIFT_STILL
