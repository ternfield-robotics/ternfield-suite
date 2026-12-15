"""The pick family: packages that nobody touches stay where they are. Before task version 4 boxes lying flat on the
floor of the tote or of the carton rocked, turned and crept (see scene._solid)."""

import math

import mujoco
import numpy as np
import pytest
from test_pick import put_in_carton, started, units

from ternfield.families.pick import places as P
from ternfield.seeds import PUBLIC_MASTER, episode_seed

TEN_MINUTES = 10  # waits of 60 s
SEED = episode_seed(PUBLIC_MASTER, "public", 0)


def turn_deg(before: np.ndarray, after: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(before.T @ after) - 1.0) / 2.0))))


def stood_askew_in_carton(session) -> list:
    """Up to four ordered units stood in the carton by hand, each turned 4 degrees about an axis a little off the
    vertical, as a gripper leaves them."""
    sim = session.sim
    stood = units(session, ordered=True)[:4]
    put_in_carton(session, stood)
    askew, turned = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(askew, np.array([0.02, 0.01, 1.0]) / np.linalg.norm([0.02, 0.01, 1.0]), math.radians(4.0))
    for package in stood:
        start = int(sim.model.joint(f"{package.name}_joint").qposadr[0])
        mujoco.mju_mulQuat(turned, askew, sim.data.qpos[start + 3 : start + 7])
        sim.data.qpos[start + 3 : start + 7] = turned
    mujoco.mj_forward(sim.model, sim.data)
    session.call("wait", {"seconds": 2.0})
    return stood


def most_moved(session, packages, waits: int, seconds: float) -> tuple[float, float]:
    """The farthest any of the packages moves (mm) and the most any turns (degrees) while the robot waits."""
    before = [P.pose(session.sim, package.name) for package in packages]
    for _ in range(waits):
        session.call("wait", {"seconds": seconds})
    after = [P.pose(session.sim, package.name) for package in packages]
    moved = max(1000.0 * float(np.linalg.norm(now[0] - was[0])) for was, now in zip(before, after))
    return moved, max(turn_deg(was[1], now[1]) for was, now in zip(before, after))


def test_boxes_set_down_askew_in_the_carton_stand_still():
    session = started("pick_order", SEED)
    moved, turned = most_moved(session, stood_askew_in_carton(session), 2, 10.0)
    assert moved < 0.05 and turned < 0.03  # before version 4: 0.3 degrees and more in these 20 s


@pytest.mark.slow
def test_boxes_set_down_askew_in_the_carton_have_not_crept_after_ten_minutes():
    session = started("pick_order", SEED)
    moved, turned = most_moved(session, stood_askew_in_carton(session), TEN_MINUTES, 60.0)
    assert moved < 1.0 and turned < 1.0  # before version 4: up to 70 degrees


@pytest.mark.slow
def test_the_stock_in_the_tote_has_not_crept_after_ten_minutes():
    session = started("pick_order", SEED)
    moved, turned = most_moved(session, session.scene.extra.packages, TEN_MINUTES, 60.0)
    assert moved < 1.0 and turned < 1.0  # before version 4: up to 9 mm and 38 degrees
