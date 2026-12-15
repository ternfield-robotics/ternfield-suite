"""The pick family, static jobs: units picked from a stock tote into an order carton at a fulfilment station."""

import json

import mujoco
import numpy as np
import pytest

from ternfield import families
from ternfield.agent import AgentSession
from ternfield.families.pick import controllers, labels, tasks
from ternfield.families.pick import layout as L
from ternfield.families.pick.catalogue import PRODUCTS, look_alikes
from ternfield.families.pick.shapes import UPRIGHT, resting_height, rotation

SEED = 31
LIMITS = {"pick_one": (80, 900), "pick_order": (250, 2400)}


def started(task: str, seed: int = SEED) -> AgentSession:
    return AgentSession(task, seed, "state")


def finished(session: AgentSession) -> dict:
    session.call("wait", {"seconds": 1.5})
    session.call("finish", {"message": "Done."})
    return session.result()


def put(session: AgentSession, package, x: float, y: float, floor: float) -> None:
    """Stand a package somewhere by hand, a little above the floor given."""
    sim, product = session.sim, PRODUCTS[package.code]
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation(product, UPRIGHT, 0.0, 0.0).flatten())
    start = int(sim.model.joint(f"{package.name}_joint").qposadr[0])
    sim.data.qpos[start : start + 7] = [x, y, floor + resting_height(product, UPRIGHT) + 0.004, *quaternion]
    mujoco.mj_forward(sim.model, sim.data)


def put_in_carton(session: AgentSession, packages) -> None:
    """Stand up to four packages in the corners of the order carton."""
    carton = session.scene.extra.carton
    for package, (u, v) in zip(packages, ((-0.09, -0.07), (0.09, 0.07), (-0.09, 0.07), (0.09, -0.07))):
        put(session, package, *carton.to_world(u, v), L.CARTON_FLOOR_Z)


def units(session: AgentSession, ordered: bool) -> list:
    station = session.scene.extra
    return [package for package in station.packages if (package.code in station.ordered) == ordered]


def test_family_is_registered_with_the_limits_agreed():
    family = families.FAMILIES["pick"]
    assert family.general and set(LIMITS) <= set(family.tasks)
    for name, (calls, seconds) in LIMITS.items():
        assert (family.tasks[name].tool_budget, family.tasks[name].time_limit_s) == (calls, seconds)


@pytest.mark.parametrize("task", list(LIMITS))
def test_doing_nothing_fails(task):
    session = started(task)
    controllers.CONTROLLERS["idle"](session)
    result = session.result()
    assert not result["success"] and result["diagnosis"] == "order_incomplete" and result["tool_calls"] == 1
    assert result["metrics"]["units_correct_in_carton"] == 0 and result["metrics"]["packages_lifted"] == 0


@pytest.mark.parametrize("task", list(LIMITS))
def test_reference_fills_the_order_with_pose_moves(task):
    session = started(task)
    controllers.CONTROLLERS["reference"](session)
    result, order = session.result(), session.scene.extra.ordered
    assert result["success"] and result["diagnosis"] is None and result["end_reason"] == "finish"
    assert result["metrics"]["units_correct_in_carton"] == sum(order.values())
    assert result["metrics"]["units_wrong_in_carton"] == 0 and result["metrics"]["packages_dropped"] == 0


def test_the_ordered_units_in_the_carton_are_a_success_however_they_got_there():
    session = started("pick_order")
    put_in_carton(session, units(session, ordered=True))
    assert finished(session)["success"]


def test_a_look_alike_in_place_of_the_ordered_unit_fails():
    session = started("pick_order")
    station = session.scene.extra
    twin = next(p for p in units(session, ordered=False) if set(look_alikes(p.code)) & set(station.ordered))
    swapped = next(p for p in units(session, ordered=True) if p.code in look_alikes(twin.code))
    put_in_carton(session, [twin, *(p for p in units(session, ordered=True) if p is not swapped)])
    result = finished(session)
    assert not result["success"] and result["diagnosis"] == "wrong_item_in_carton"
    assert result["metrics"]["units_wrong_in_carton"] == 1


def test_an_extra_package_in_the_carton_fails():
    session = started("pick_one")
    put_in_carton(session, [*units(session, ordered=True), units(session, ordered=False)[0]])
    result = finished(session)
    assert not result["success"] and result["diagnosis"] == "wrong_item_in_carton"
    assert result["metrics"]["units_correct_in_carton"] == 1


def test_a_package_on_the_floor_fails_though_the_order_is_filled():
    session = started("pick_one")
    put_in_carton(session, units(session, ordered=True))
    put(session, units(session, ordered=False)[0], 0.75, -0.75, 0.0)
    result = finished(session)
    assert not result["success"] and result["diagnosis"] == "package_dropped" and result["metrics"]["packages_dropped"] == 1


def test_results_carry_no_names_or_places_of_things():
    session = started("pick_order")
    results = [session.call("get_state", {}), session.call("set_gripper", {"opening_mm": 30.0}), session.call("wait", {"seconds": 0.5})]  # fmt: skip
    results.append(session.call("move_pose", {"position": [0.45, 0.0, 0.45], "rotation_vector": [0.0, 3.1416, 0.0], "path": "joint"}))
    said = json.dumps(results).lower()
    words = {"tote", "carton", "package", "belt", "order", "label"}
    for product in PRODUCTS.values():
        words |= {product.code.lower(), product.name.lower()}
    assert not [word for word in words if word in said]


def test_scene_and_labels_are_the_same_for_the_same_seed():
    first, second = tasks.sample("pick_order", SEED), tasks.sample("pick_order", SEED)
    assert first == second and first != tasks.sample("pick_order", SEED + 1)
    code = first.extra.packages[0].code
    for name, face in labels.faces(code).items():
        assert np.array_equal(np.asarray(face), np.asarray(labels.faces(code)[name]))


@pytest.mark.parametrize("task", list(LIMITS))
def test_instruction_names_what_is_ordered_and_the_tote_holds_it(task):
    scene = tasks.sample(task, SEED)
    station = scene.extra
    in_tote = [package.code for package in station.packages]
    for code, count in station.order:
        assert PRODUCTS[code].name in scene.instruction and in_tote.count(code) >= count
    if task == "pick_order":
        assert sum(station.ordered.values()) == 4 and len(station.packages) == 9
        assert all(f"{count} x {PRODUCTS[code].name}" in scene.instruction for code, count in station.order)
        assert any(set(look_alikes(code)) & set(in_tote) for code in station.ordered)
    else:
        assert not set(look_alikes(station.order[0][0])) & set(in_tote)
