"""A package let go above the carton or the tote lands on its floor: it does not sink into the floor or the table."""

import mujoco
import numpy as np
import pytest

from ternfield.agent import AgentSession
from ternfield.families.pick import belt as B
from ternfield.families.pick import layout as L
from ternfield.families.pick import places as P
from ternfield.families.pick.catalogue import PRODUCTS
from ternfield.families.pick.shapes import UPRIGHT, resting_height, rotation, surface_points

SEED = 31
DROP = 0.25  # m between the package's underside and the floor it falls to


def dropped(index: int, place: str, tilt: float, task: str = "pick_one") -> tuple[float, bool]:
    """Let one package of the scene fall, leaning by `tilt` rad; how far its lowest point ends from the floor it
    fell to, and whether it lies still."""
    session = AgentSession(task, SEED, "state")
    sim, station = session.sim, session.scene.extra
    package = station.packages[index]
    product = PRODUCTS[package.code]
    if place == "carton":
        (x, y), floor = station.carton.to_world(0.0, 0.0), L.CARTON_FLOOR_Z
    elif place == "tote":
        (x, y), floor = station.tote.to_world(0.0, 0.0), L.TOTE_FLOOR_Z
    elif place == "table":
        (x, y), floor = (L.TABLE[0][0] + 0.35, L.TABLE[0][1]), L.TABLE_TOP
    else:
        (x, y), floor = (B.HEAD_X - 0.25, B.Y), B.TOP
    lean = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, (lean @ rotation(product, UPRIGHT, 0.75, 0.0)).flatten())
    start = int(sim.model.joint(f"{package.name}_joint").qposadr[0])
    sim.data.qpos[start : start + 7] = [x, y, floor + resting_height(product, UPRIGHT) + DROP, *quaternion]
    mujoco.mj_forward(sim.model, sim.data)
    for _ in range(2):
        session.call("wait", {"seconds": 1.5})
    position, matrix = P.pose(sim, package.name)
    return float(surface_points(product, position, matrix)[:, 2].min() - floor), P.at_rest(sim, package.name)


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("tilt", (0.0, 0.035))
def test_a_package_dropped_into_the_carton_lands_on_its_floor(index, tilt):
    above, still = dropped(index, "carton", tilt)
    assert -0.003 < above < 0.02 and still


@pytest.mark.parametrize("place", ("tote", "table"))
@pytest.mark.parametrize("index", range(5))
def test_a_leaning_package_dropped_on_the_tote_floor_or_the_table_does_not_sink_in(place, index):
    above, _ = dropped(index, place, 0.035)
    assert above > -0.003


@pytest.mark.parametrize("index", range(5))
def test_a_leaning_package_dropped_on_the_belt_does_not_sink_in(index):
    above, _ = dropped(index, "belt", 0.035, task="pick_stream_20")
    assert above > -0.003
