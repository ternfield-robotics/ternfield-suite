"""pick: what the station does on its own. The tote and the carton stand still; in the stream jobs the returns
belt runs and never stops, and in the dwell jobs the conveyor takes the tote away when its time is up. The robot's safety system is the general interface's (`G1Env.watch`)."""

from dataclasses import dataclass

import mujoco

from ternfield.general.env import G1Env
from ternfield.sim import Sim

from . import belt as B
from . import transfer as T

SETTLE_STEPS = 400  # simulation steps for the packages to settle where the seed laid them, before time 0


@dataclass
class PickState:
    """Kept as `sim.state`."""

    robot: G1Env
    belt: B.Drive | None = None  # the stream jobs: the belt's drive
    transfer: T.Drive | None = None  # the dwell jobs: the drive that takes the tote away


def start(sim: Sim) -> PickState:
    m, data, station = sim.model, sim.data, sim.scene.extra
    state = PickState(robot=G1Env(sim, sim.scene.seed))
    mujoco.mj_forward(m, data)
    mujoco.mj_step(m, data, SETTLE_STEPS)
    data.time = 0.0
    sim.state = state
    if station.belt is not None:
        state.belt = B.start(sim, station.belt, [package.name for package in station.packages])
    if station.dwell_s is not None:
        state.transfer = T.start(sim)
    return state


def on_step(sim: Sim) -> bytes:
    state = sim.state
    state.robot.watch()
    if state.belt is not None:
        B.run(sim, sim.scene.extra.belt, state.belt)
    if state.transfer is not None:
        T.run(sim, state.transfer)
    return b""
