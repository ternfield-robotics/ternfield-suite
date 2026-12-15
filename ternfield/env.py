"""Low-level policy interface: joint position targets at 50 Hz."""

from collections import deque

import numpy as np

from ternfield import families
from ternfield.judge import make_judge
from ternfield.perturb import Perturbation, noise_rng
from ternfield.sim import CONTROL_DT, Sim
from ternfield.tasks import TASKS, sample_scene

IMAGE_SIZE = (320, 240)
CAMERAS = ("overhead", "wrist")
ACTION_DIM = 7
POLICY_ERROR_LENGTH = 200


def checked_action(action) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
        raise ValueError("action must be 7 finite numbers")
    return action


class TabletopEnv:
    """`reset(task, seed)` then `step(action)` until `done`.

    An action is 6 joint position targets (rad) followed by the gripper opening (m).
    The episode succeeds as soon as the task condition has held for the task's hold
    time, and fails when the horizon runs out first.

    With `action_delay_steps = k` the simulator applies at step t the action issued at
    step t - k, and holds the initial joint targets for the first k steps.
    """

    def __init__(self, images: bool = False, perturbation: Perturbation = Perturbation()):
        self.images = images
        self.perturbation = perturbation
        self.sim: Sim | None = None

    def reset(self, task: str, seed: int) -> dict:
        if self.sim is not None:
            self.sim.close()
        if families.of_task(task) is not None:
            raise ValueError(f"the {TASKS[task].family} tasks have no policy interface; use the agent interface")
        self.task = task
        self.seed = seed
        self.scene = sample_scene(task, seed, self.perturbation.spawn_scale)
        self.sim = Sim(self.scene, self.perturbation)
        self.judge = make_judge(self.scene, self.sim)
        self.horizon_steps = round(TASKS[task].horizon_s / CONTROL_DT)
        self.done = False
        self.policy_error: str | None = None
        self._noise = noise_rng(seed)
        self._in_transit = deque([self.sim.target.copy()] * self.perturbation.action_delay_steps)
        return self._observation()

    def step(self, action) -> tuple[dict, bool, dict]:
        if self.done:
            raise RuntimeError("episode is over; call reset")
        self._in_transit.append(checked_action(action))
        self.sim.step(self._in_transit.popleft())
        self.judge.update(self.sim)
        self.done = self.judge.succeeded or self.sim.steps >= self.horizon_steps
        return self._observation(), self.done, {"success": self.judge.succeeded}

    def abort(self, policy_error: str) -> None:
        """End the episode as a failure of the policy, which raised or returned an unusable action."""
        if self.done:
            raise RuntimeError("episode is over; call reset")
        self.policy_error = policy_error[:POLICY_ERROR_LENGTH]
        self.done = True

    def result(self) -> dict:
        if not self.done:
            raise RuntimeError("episode still running")
        diagnosis = self.judge.diagnosis(self.sim)
        if self.policy_error is not None:
            end_reason = "policy_error"
        else:
            end_reason = "success_predicate" if self.judge.succeeded else "horizon"
        return {
            "success": self.judge.succeeded,
            "failure_category": "policy_error" if self.policy_error is not None else diagnosis,
            "diagnosis": diagnosis,
            "policy_error": self.policy_error,
            "end_reason": end_reason,
            "steps": self.sim.steps,
            "sim_time": self.sim.time,
            "metrics": self.judge.metrics(self.sim),
            "trajectory_sha256": self.sim.trajectory_hash(),
        }

    def _zones(self) -> list[dict]:
        return [
            {
                "kind": zone.kind,
                "colour": zone.colour,
                "centre_xy": np.array(zone.xy),
                "half_width": zone.half,
                "surface_z": zone.surface_z,
            }
            for zone in self.scene.zones
        ]

    def _belt(self) -> dict | None:
        belt = self.scene.belt
        if belt is None:
            return None
        return {"direction": belt.direction, "speed_m_s": belt.speed, "exit_y": belt.exit_y}

    def _stream(self) -> dict | None:
        stream = self.scene.stream
        if stream is None:
            return None
        return {"wanted_colours": list(stream.wanted), **self.judge.counts(self.sim)}

    def _observation(self) -> dict:
        sim = self.sim
        observed = self.perturbation.noisy
        objects = {
            block.name: {"pos": observed(self._noise, sim.block_pos(block.name)), "quat": sim.block_quat(block.name)}
            for block in sim.present_blocks()
        }
        if self.scene.belt is not None:
            for name, entry in objects.items():
                entry["vel"] = sim.block_velocity(name)
        zones = self._zones()
        obs = {
            "joint_pos": sim.joint_pos(),
            "joint_vel": sim.joint_vel(),
            "tcp_pos": sim.tcp_pos(),
            "tcp_quat": sim.tcp_quat(),
            "gripper_opening": sim.gripper_opening(),
            "objects": objects,
            "zone": zones[0] if len(zones) == 1 else None,
            "zones": zones,
            "belt": self._belt(),
            "stream": self._stream(),
            "markers": [{"colour": m.colour, "xyz": observed(self._noise, m.xyz)} for m in self.scene.markers],
            "instruction": sim.instruction,
            "step": sim.steps,
            "time": sim.time,
        }
        if self.images:
            obs["images"] = {cam: sim.render(cam, *IMAGE_SIZE) for cam in CAMERAS}
        return obs
