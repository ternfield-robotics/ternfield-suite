"""In the carton means the solid package is within the walls: a can whose narrow cap leans on a wall is inside."""

import math

import mujoco
import numpy as np
import pytest

from ternfield.agent import AgentSession
from ternfield.families.pick import layout as L
from ternfield.families.pick import places as P
from ternfield.families.pick import tasks
from ternfield.families.pick.catalogue import PRODUCTS
from ternfield.families.pick.shapes import SIDE, UPRIGHT, resting_height, rotation

SEED = 31
GAP = 0.001  # m left between the cap and the wall before the package settles


def lay(session, package, local, lie: str, yaw: float, lift: float = 0.002) -> None:
    """Put a package of the scene into the carton at a place in the carton's own frame and let it settle."""
    sim, carton = session.sim, session.scene.extra.carton
    product = PRODUCTS[package.code]
    x, y = carton.to_world(*local)
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation(product, lie, carton.yaw + yaw, 0.0).flatten())
    start = int(sim.model.joint(f"{package.name}_joint").qposadr[0])
    sim.data.qpos[start : start + 7] = [x, y, L.CARTON_FLOOR_Z + resting_height(product, lie) + lift, *quaternion]
    mujoco.mj_forward(sim.model, sim.data)
    session.call("wait", {"seconds": 2.0})


def a_can(session):
    return next(p for p in session.scene.extra.packages if PRODUCTS[p.code].round and PRODUCTS[p.code].design.cap_diameter < PRODUCTS[p.code].design.size[0] - 0.02)


@pytest.mark.parametrize("angle", (0.0, 0.5, 0.9))
def test_a_can_lying_in_the_carton_with_its_cap_at_a_wall_is_in_the_carton(angle):
    session = AgentSession("pick_one", SEED, "state")
    package = a_can(session)
    design = PRODUCTS[package.code].design
    reach = design.size[2] / 2 * math.cos(angle) + design.cap_diameter / 2 * math.sin(angle)
    lay(session, package, (L.CARTON_INNER[0] - reach - GAP, 0.0), SIDE, angle)
    assert P.where(session.sim, session.scene.extra, package) == P.CARTON


def test_a_can_standing_on_the_carton_wall_is_not_in_the_carton():
    session = AgentSession("pick_one", SEED, "state")
    package = a_can(session)
    lay(session, package, (L.CARTON_INNER[0] + L.BOARD / 2, 0.0), UPRIGHT, 0.0, lift=L.CARTON_RIM_Z - L.CARTON_FLOOR_Z)
    assert P.where(session.sim, session.scene.extra, package) != P.CARTON


@pytest.mark.parametrize("text", (tasks.ONE, tasks.ORDER, tasks.STREAM))
def test_the_instruction_says_items_must_lie_below_the_rim(text):
    assert "below its rim" in text
