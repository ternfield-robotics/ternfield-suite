"""The pick family, pick_pack: an order of five or six boxes that fits its small carton only side by side."""

import math

import mujoco
import numpy as np
import pytest
from test_pick import SEED, finished, started, units

from ternfield import families
from ternfield import run as run_module
from ternfield.families.pick import arrange, controllers, tasks
from ternfield.families.pick import layout as L
from ternfield.families.pick.catalogue import CARTON, PRODUCTS
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER

TEXT = (
    "Pick this order from the stock tote in front of the robot into the order carton on the robot's right:\n{lines}\n"
    "The carton is a small one, so the items fit below its rim only if they are arranged with care. Every item has "
    "to end up inside the carton and below its rim, so that the carton can be closed. Nothing else may go into the "
    "carton. Items that are not on the order stay in the tote."
)
SEEDS = (SEED, SEED + 1, SEED + 2)


def ordered_codes(station) -> list[str]:
    return [code for code, count in station.order for _ in range(count)]


def plan(station) -> tuple[arrange.Slot, ...]:
    return arrange.plan(ordered_codes(station), station.carton, station.carton_walls(), L.CARTON_FLOOR_Z)


def stand(session, package, slot: arrange.Slot, lift: float = 0.004) -> None:
    """Stand a package at a slot of the plan by hand, a little above the carton's floor."""
    sim = session.sim
    _, position, turned = arrange.solid(session.scene.extra.carton, L.CARTON_FLOOR_Z, slot, lift)
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, turned.flatten())
    start = int(sim.model.joint(f"{package.name}_joint").qposadr[0])
    sim.data.qpos[start : start + 7] = [*position, *quaternion]
    mujoco.mj_forward(sim.model, sim.data)


def stood_as_planned(session) -> list:
    """All the ordered units by hand at their slots. Returns each with its slot."""
    left = units(session, ordered=True)
    pairs = []
    for slot in plan(session.scene.extra):
        package = next(package for package in left if package.code == slot.code)
        left.remove(package)
        stand(session, package, slot)
        pairs.append((package, slot))
    return pairs


def test_pick_pack_is_registered_with_the_limits_of_pick_order():
    spec = families.FAMILIES["pick"].tasks["pick_pack"]
    assert (spec.tool_budget, spec.time_limit_s) == (250, 2400)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_order_is_five_or_six_boxes_and_the_text_says_the_carton_is_small(seed):
    scene = tasks.sample("pick_pack", seed)
    station = scene.extra
    counts = [count for _, count in station.order]
    assert 3 <= len(counts) <= 4 and 5 <= sum(counts) <= 6
    assert all(PRODUCTS[code].design.shape == CARTON for code, _ in station.order)
    others = [package for package in station.packages if package.code not in station.ordered]
    assert 2 <= len(others) <= 3 and len(station.packages) == sum(counts) + len(others)
    assert scene.instruction == TEXT.format(lines="\n".join(f"{count} x {PRODUCTS[code].name}" for code, count in station.order))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_carton_is_a_stock_size_that_takes_the_order_side_by_side_and_not_stacked(seed):
    station = tasks.sample("pick_pack", seed).extra
    length, width, height = station.carton_outer
    assert (length, width) in L.PACK_CARTONS and height in L.PACK_HEIGHTS
    codes, depth = ordered_codes(station), height - L.BOARD
    assert max(PRODUCTS[code].height for code in codes) + tasks.HEADROOM <= depth
    lowest_two = sorted(min(PRODUCTS[code].design.size) for code in codes)[:2]
    assert sum(lowest_two) >= depth + tasks.OVER  # any unit on any other stands above the rim
    inner = station.carton_inner
    assert sum(arrange.footprint(code) for code in codes) >= 0.5 * 4 * inner[0] * inner[1]
    slots = plan(station)
    assert sorted(slot.code for slot in slots) == sorted(codes)
    for k, slot in enumerate(slots):
        assert all(abs(at) + half <= side - arrange.GAP + 1e-9 for at, half, side in zip((slot.u, slot.v), slot.half, inner))
        for other in slots[:k]:
            apart = [abs(a - b) - h - g for a, b, h, g in zip((slot.u, slot.v), (other.u, other.v), slot.half, other.half)]
            assert max(apart) >= arrange.GAP - 1e-9


def test_the_tote_and_everything_but_the_carton_are_those_of_the_other_tote_jobs():
    pack, order = tasks.sample("pick_pack", SEED).extra, tasks.sample("pick_order", SEED).extra
    assert (pack.tote, pack.carton, pack.belt, pack.dwell_s) == (order.tote, order.carton, None, None)
    assert order.carton_outer == L.CARTON_OUTER != pack.carton_outer


def test_units_side_by_side_as_planned_pass():
    session = started("pick_pack")
    stood_as_planned(session)
    result = finished(session)
    assert result["success"] and result["diagnosis"] is None
    assert result["metrics"]["units_correct_in_carton"] == len(units(session, ordered=True))


def test_units_set_down_a_little_askew_in_the_small_carton_stay_as_they_stand():
    session = started("pick_pack")
    sim = session.sim
    stood = [package for package, _ in stood_as_planned(session)]
    askew, turned = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(askew, np.array([0.02, 0.01, 1.0]) / np.linalg.norm([0.02, 0.01, 1.0]), math.radians(4.0))
    for package in stood:
        start = int(sim.model.joint(f"{package.name}_joint").qposadr[0])
        mujoco.mju_mulQuat(turned, askew, sim.data.qpos[start + 3 : start + 7])
        sim.data.qpos[start + 3 : start + 7] = turned
    mujoco.mj_forward(sim.model, sim.data)
    session.call("wait", {"seconds": 2.0})
    before = [sim.data.body(package.name).xmat.copy() for package in stood]
    for _ in range(2):
        session.call("wait", {"seconds": 10.0})
    for package, was in zip(stood, before):
        # 0.03 degrees. On a floor without the margin of scene._solid they rock and turn a degree and more.
        assert np.abs(sim.data.body(package.name).xmat - was).max() < 5e-4, package.name


def test_a_unit_on_top_of_another_is_above_the_rim_and_fails():
    session = started("pick_pack")
    (low, slot), (high, _) = stood_as_planned(session)[:2]
    stand(session, high, arrange.Slot(high.code, slot.u, slot.v, slot.quarter, 0.0), PRODUCTS[low.code].height + 0.006)
    result = finished(session)
    assert not result["success"] and result["diagnosis"] == "item_not_inside_carton"
    assert result["metrics"]["units_correct_in_carton"] == len(units(session, ordered=True)) - 1


def test_doing_nothing_fails():
    session = started("pick_pack")
    controllers.CONTROLLERS["idle"](session)
    result = session.result()
    assert not result["success"] and result["diagnosis"] == "order_incomplete"


def test_reference_sets_the_units_down_side_by_side():
    session = started("pick_pack")
    controllers.CONTROLLERS["reference"](session)
    result = session.result()
    assert result["success"] and result["diagnosis"] is None and result["end_reason"] == "finish"
    assert result["metrics"]["units_correct_in_carton"] == len(units(session, ordered=True))
    assert result["metrics"]["packages_dropped"] == 0 and result["tool_calls"] <= 250


def test_letting_every_unit_go_over_the_middle_of_the_carton_fails():
    session = started("pick_pack")
    controllers.CONTROLLERS["naive"](session)
    result = session.result()
    assert not result["success"] and result["end_reason"] == "finish"
    assert result["metrics"]["checks"]["item_not_inside_carton"] and result["metrics"]["packages_lifted"] >= 2


def test_naive_is_enough_for_the_roomy_carton_and_stops_at_a_belt_job():
    session = started("pick_one")
    controllers.CONTROLLERS["naive"](session)
    assert session.result()["success"]
    session = started("pick_stream_20")
    controllers.CONTROLLERS["naive"](session)
    result = session.result()
    assert not result["success"] and result["end_reason"] == "finish" and result["tool_calls"] == 1


@pytest.mark.slow
def test_a_pack_run_replays(tmp_path):
    out = tmp_path / "run"
    argv = ["--task", "pick_pack", "--interface", "agent", "--controller", "reference", "--observation-mode", "state"]
    report = run_module.run(run_module.parser().parse_args([*argv, "--episodes", "1", "--out", str(out)]))
    assert report["episodes"][0]["success"]
    assert verify(report["episodes"][0], replay_episode(out, report, 0, PUBLIC_MASTER)) == []
