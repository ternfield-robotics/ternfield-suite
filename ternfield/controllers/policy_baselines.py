"""Baselines for the low-level policy interface."""

import mujoco
import numpy as np

from ternfield.controllers.reference import plan
from ternfield.env import TabletopEnv
from ternfield.ik import N_ARM
from ternfield.motion import cartesian_path
from ternfield.sim import CONTROL_DT, MAX_OPENING_SPEED

STILL_JOINT_SPEED = 0.02
SETTLE_STEPS = 5
MAX_SETTLE_STEPS = 50
GRIPPER_EXTRA_STEPS = 15


def _state_view(env: TabletopEnv, obs: dict) -> dict:
    """The observation in the layout the reference planner expects.

    Positions and the goal come from the observation. Block names, colours, sizes
    and yaw, and the TCP yaw, are read from the scene and the simulator.
    """
    sim = env.sim
    view = {
        "instruction": obs["instruction"],
        "tcp": {"xyz": obs["tcp_pos"].tolist(), "yaw": sim.tcp_yaw()},
        "blocks": [
            {
                "name": b.name,
                "colour": b.colour,
                "size": list(b.size),
                "xyz": obs["objects"][b.name]["pos"].tolist(),
                "yaw": sim.block_yaw(b.name),
            }
            for b in sim.present_blocks()
        ],
    }
    zones = [{**zone, "centre_xy": zone["centre_xy"].tolist()} for zone in obs["zones"]]
    if len(zones) == 1:
        view["zone"] = zones[0]
    elif zones:
        view["zones"] = zones
    if obs["markers"]:
        view["markers"] = [{"colour": m["colour"], "xyz": m["xyz"].tolist()} for m in obs["markers"]]
    return view


class ReferencePolicy:
    """Tracks the reference planner's primitives with joint targets at 50 Hz."""

    def __init__(self, env: TabletopEnv):
        self.env = env
        self.scratch = mujoco.MjData(env.sim.model)
        self.primitives: list[dict] = []
        self.queue: list[np.ndarray] = []
        self.settling = 0
        self.still = 0
        self.yaw = 0.0
        self.command = env.sim.target.copy()

    def act(self, obs: dict) -> np.ndarray:
        if self.queue:
            self.command = self.queue.pop(0)
            return self.command
        if self.settling > 0:
            self.settling -= 1
            self.still = self.still + 1 if np.max(np.abs(obs["joint_vel"])) < STILL_JOINT_SPEED else 0
            if self.still < SETTLE_STEPS:
                return self.command
        self.settling = MAX_SETTLE_STEPS
        self.still = 0
        if not self.primitives:
            self.primitives = plan(_state_view(self.env, obs), self.env.task)
        if not self.primitives:  # nothing left to do: stand still until the judge or the horizon ends the episode
            return self.command
        self.queue = self._expand(self.primitives.pop(0), obs)
        return self.act(obs)

    def _expand(self, primitive: dict, obs: dict) -> list[np.ndarray]:
        sim, args = self.env.sim, primitive["args"]
        if primitive["tool"] == "set_gripper":
            n = (
                int(abs(args["opening_m"] - self.command[N_ARM]) / (MAX_OPENING_SPEED * CONTROL_DT))
                + GRIPPER_EXTRA_STEPS
            )
            return [np.append(self.command[:N_ARM], args["opening_m"])] * n
        if args["yaw"] is not None:
            self.yaw = args["yaw"]
        goal = [args["x"], args["y"], args["z"]]
        path = cartesian_path(
            sim.model, self.scratch, sim.tcp_site, obs["tcp_pos"], sim.tcp_yaw(), goal, self.yaw, self.command[:N_ARM]
        )
        return [np.append(q, self.command[N_ARM]) for q in path]


def run_reference(env: TabletopEnv, obs: dict) -> list[np.ndarray]:
    policy = ReferencePolicy(env)
    actions = []
    while not env.done:
        action = policy.act(obs)
        obs, _, _ = env.step(action)
        actions.append(action)
    return actions


def run_idle(env: TabletopEnv, obs: dict) -> list[np.ndarray]:
    """Hold the initial joint targets for the whole horizon."""
    action = env.sim.target.copy()
    actions = []
    while not env.done:
        env.step(action)
        actions.append(action)
    return actions


def run_controller(env: TabletopEnv, obs: dict, controller: str) -> list[np.ndarray]:
    if controller == "reference":
        return run_reference(env, obs)
    if controller == "idle":
        return run_idle(env, obs)
    raise ValueError(f"controller {controller!r} is not available on the policy interface")
