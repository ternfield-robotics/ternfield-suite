"""At rest is judged over the last second before the judge looks, not at one instant: a package lying in the carton
whose contact chatters for a moment is at rest, and one that slid or tipped in that second is not."""

import mujoco
import numpy as np

from ternfield.agent import AgentSession
from ternfield.families.pick import layout as L
from ternfield.families.pick import places as P
from ternfield.families.pick.catalogue import PRODUCTS
from ternfield.families.pick.shapes import UPRIGHT, resting_height, rotation

SEED = 31


def in_carton():
    """A session with the ordered package lying still on the carton's floor, and where its joint starts."""
    session = AgentSession("pick_one", SEED, "state")
    sim, station = session.sim, session.scene.extra
    package = next(p for p in station.packages if p.code in station.ordered)
    product = PRODUCTS[package.code]
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation(product, UPRIGHT, 0.4, 0.0).flatten())
    joint = sim.model.joint(f"{package.name}_joint")
    start = int(joint.qposadr[0])
    x, y = station.carton.to_world(0.0, 0.0)
    sim.data.qpos[start : start + 7] = [x, y, L.CARTON_FLOOR_Z + resting_height(product, UPRIGHT) + 0.001, *quaternion]
    mujoco.mj_forward(sim.model, sim.data)
    session.call("wait", {"seconds": 2.0})
    return session, package, start, int(joint.dofadr[0])


def test_a_moment_of_chatter_in_a_package_that_has_not_moved_is_at_rest():
    session, package, _, dof = in_carton()
    sim, judge = session.sim, session.judge
    judge.remember(sim)
    sim.data.qvel[dof + 3 : dof + 6] = [0.0, 0.6, 0.0]  # as measured in a wobble of a carton on the carton's floor
    mujoco.mj_forward(sim.model, sim.data)
    assert not P.at_rest(sim, package.name)
    look = judge._look(sim)
    assert look["where"][package.name] == P.CARTON and not look["broken"]["item_not_at_rest"]


def test_a_package_that_slid_in_the_last_second_is_not_at_rest():
    session, package, start, _ = in_carton()
    sim, judge = session.sim, session.judge
    judge.remember(sim)
    sim.data.qpos[start] += 0.012
    mujoco.mj_forward(sim.model, sim.data)
    assert P.at_rest(sim, package.name)
    assert judge._look(sim)["broken"]["item_not_at_rest"]


def test_the_judge_remembers_the_poses_one_second_before_it_looks():
    session, package, _, _ = in_carton()
    session.call("finish", {"message": "done"})
    assert session.judge.found is not None and package.name in session.judge.before
    assert session.judge.succeeded
