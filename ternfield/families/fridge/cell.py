"""fridge: what the workplace does on its own. The door's spring and damper are in the model (scene.py); here is its
magnetic gasket, which holds the door over its last degrees, and the robot's safety system (`DualEnv.watch`)."""

import math
from dataclasses import dataclass

import mujoco

from ternfield.general.dual_env import DualEnv
from ternfield.sim import Sim

from . import layout as L
from .scene import DOOR_JOINT

SETTLE_STEPS = 400  # simulation steps for the stock to settle where the seed stood it, before time 0
GASKET_TORQUE = L.GASKET_PULL * L.HANDLE_Y  # N m at shut
GASKET_RAD = math.radians(L.GASKET_DEG)


@dataclass
class FridgeState:
    """Kept as `sim.state`."""

    robot: DualEnv
    door_qpos: int
    door_dof: int


def door_angle(sim: Sim) -> float:
    """How far the door is open, rad."""
    return float(sim.data.qpos[sim.state.door_qpos])


def _gasket(sim: Sim) -> None:
    """The gasket's pull, falling evenly from its full strength at shut to nothing where it lets go."""
    state = sim.state
    share = max(0.0, 1.0 - float(sim.data.qpos[state.door_qpos]) / GASKET_RAD)
    sim.data.qfrc_applied[state.door_dof] = -GASKET_TORQUE * share


def start(sim: Sim) -> FridgeState:
    joint = sim.model.joint(DOOR_JOINT)
    state = FridgeState(
        robot=DualEnv(sim, sim.scene.seed), door_qpos=int(joint.qposadr[0]), door_dof=int(joint.dofadr[0])
    )
    sim.state = state
    _gasket(sim)
    mujoco.mj_forward(sim.model, sim.data)
    mujoco.mj_step(sim.model, sim.data, SETTLE_STEPS)
    sim.data.time = 0.0
    return state


def on_step(sim: Sim) -> bytes:
    sim.state.robot.watch()
    _gasket(sim)
    return b""
