"""The pick family, stream jobs: one ordered package taken off a belt that carries five and does not stop."""

import pytest
from test_pick import SEED, finished, put_in_carton, started, units

from ternfield import families
from ternfield.families.pick import belt as B
from ternfield.families.pick import controllers, tasks
from ternfield.families.pick.catalogue import PRODUCTS, look_alikes

TASKS = ("pick_stream_20", "pick_stream_40")
SLOW_TASKS = ("pick_stream_5", "pick_stream_10")


def test_stream_jobs_are_registered_with_the_limits_agreed():
    family = families.FAMILIES["pick"]
    for task in (*SLOW_TASKS, *TASKS):
        assert (family.tasks[task].tool_budget, family.tasks[task].time_limit_s) == (150, 900)


def test_the_two_speeds_draw_the_same_scene_and_the_instruction_names_the_ordered_package():
    slow, fast = (tasks.sample(task, SEED) for task in TASKS)
    assert slow.extra.packages == fast.extra.packages and slow.extra.order == fast.extra.order
    assert slow.instruction == fast.instruction and PRODUCTS[slow.extra.order[0][0]].name in slow.instruction
    assert fast.extra.belt.speed == pytest.approx(2 * slow.extra.belt.speed) and 0.018 <= slow.extra.belt.speed <= 0.022
    riding = [package.code for package in slow.extra.packages]
    assert len(riding) == B.PACKAGES and riding.count(slow.extra.order[0][0]) == 1
    assert set(look_alikes(slow.extra.order[0][0])) & set(riding)


def test_the_slow_speeds_draw_the_scene_of_the_fast_ones_with_a_slower_belt():
    slowest, slow, known = (tasks.sample(task, SEED) for task in (*SLOW_TASKS, "pick_stream_20"))
    for scene in (slowest, slow):
        assert scene.extra.packages == known.extra.packages and scene.extra.order == known.extra.order
        assert scene.instruction == known.instruction and scene.extra.belt.phase == known.extra.belt.phase
    assert slowest.extra.belt.speed == pytest.approx(known.extra.belt.speed / 4)
    assert slow.extra.belt.speed == pytest.approx(known.extra.belt.speed / 2)


@pytest.mark.parametrize("task", (pytest.param("pick_stream_5", marks=pytest.mark.slow), "pick_stream_10", *TASKS))
def test_reference_takes_the_ordered_package_off_the_belt(task):
    session = started(task)
    controllers.CONTROLLERS["reference"](session)
    result = session.result()
    assert result["success"] and result["diagnosis"] is None and result["end_reason"] == "finish"
    metrics = result["metrics"]
    assert metrics["units_correct_in_carton"] == 1 and metrics["packages_lifted"] == 1 and metrics["lifted_before_end"]
    assert metrics["lifted_at_s"] < metrics["time_on_belt_s"]


def test_doing_nothing_fails_with_the_ordered_package_still_on_the_belt():
    session = started("pick_stream_20")
    controllers.CONTROLLERS["idle"](session)
    result = session.result()
    assert not result["success"] and result["diagnosis"] == "ordered_on_belt" and not result["metrics"]["lifted_before_end"]


def test_the_attempt_ends_when_the_ordered_package_falls_off_the_end():
    session = started("pick_stream_40")
    while not session.done:
        session.call("wait", {"seconds": 10.0})
    result = session.result()
    assert not result["success"] and result["end_reason"] == "task_over" and result["diagnosis"] == "ordered_fell_off_end"
    assert result["metrics"]["left_belt"] == "end" and result["metrics"]["packages_dropped"] == 0
    assert result["metrics"]["left_belt_at_s"] == pytest.approx(result["metrics"]["time_on_belt_s"], abs=3.0)


def test_the_look_alike_in_the_carton_fails():
    session = started("pick_stream_20")
    ordered = units(session, ordered=True)[0]
    twin = next(package for package in units(session, ordered=False) if package.code in look_alikes(ordered.code))
    put_in_carton(session, [twin])
    result = finished(session)
    assert not result["success"] and result["metrics"]["units_wrong_in_carton"] == 1
    assert result["metrics"]["checks"]["wrong_item_in_carton"]
