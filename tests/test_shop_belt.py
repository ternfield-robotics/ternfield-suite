"""The belt jobs of the shop family: a sawn blank rides a belt that never stops and has to be taken off in time."""

import pytest

from ternfield.agent import AgentSession
from ternfield.families.shop import belt as B
from ternfield.families.shop import controllers

SLOWEST, FASTEST = "shop_belt_10", "shop_belt_80"
SHOVE = (0.0, 15.0, 4.0)  # N on the 1 kg blank, across the belt and a little up: over the side guide


def session(task: str, seed: int) -> AgentSession:
    return AgentSession(task, seed, "state")


def test_resting_blank_travels_at_belt_speed_while_the_robot_waits_and_while_the_model_thinks():
    run = session(FASTEST, 3)
    belt, blank = run.scene.extra.belt, run.sim.data.body(B.BLANK)
    for pause in (lambda: run.call("wait", {"seconds": 2.0}), lambda: run.think(2.0)):
        x, y, at = blank.xpos[0], blank.xpos[1], run.sim.time
        pause()
        assert (blank.xpos[0] - x) / (run.sim.time - at) == pytest.approx(belt.speed, rel=0.01)
        assert blank.xpos[1] == pytest.approx(y, abs=0.0005)
    assert 0.9 * 0.080 <= belt.speed <= 1.1 * 0.080


def test_untouched_blank_falls_off_the_end_when_expected_and_the_job_fails():
    run = session(FASTEST, 3)
    expected = B.time_on_belt(run.scene.extra.belt, run.sim.data.body(B.BLANK).xpos[0])
    while not run.done:
        run.think(1.0)
    result = run.result()
    assert not result["success"] and result["diagnosis"] == "blank_fell_off_end" and result["end_reason"] == "task_over"
    assert result["failure_category"] == "blank_fell_off_end"  # the job ended by itself: not "finished_early"
    metrics = result["metrics"]
    assert metrics["left_belt"] == "end" and metrics["end_state"] == "in_bin" and not metrics["lifted"]
    assert metrics["time_on_belt_s"] == pytest.approx(expected, abs=0.01)
    assert metrics["left_belt_at_s"] == pytest.approx(expected, abs=0.5)


@pytest.mark.parametrize("task", [SLOWEST, FASTEST])
def test_reference_takes_the_blank_off_at_the_slowest_and_the_fastest_speed(task):
    for seed in (5, 6):
        run = session(task, seed)
        controllers.run_reference(run)
        result = run.result()
        assert result["success"], (seed, result["diagnosis"])
        assert result["metrics"]["end_state"] == "in_tray_pocket" and result["metrics"]["lifted"]


def test_blank_pushed_off_the_side_of_the_belt_is_a_knocked_off_failure():
    run = session(SLOWEST, 3)
    sim = run.sim
    sim.data.xfrc_applied[sim.data.body(B.BLANK).id, :3] = SHOVE
    run.think(0.4)
    sim.data.xfrc_applied[sim.data.body(B.BLANK).id, :3] = 0.0
    while not run.done:
        run.think(1.0)
    result = run.result()
    assert not result["success"] and result["diagnosis"] == "blank_knocked_off"
    assert result["metrics"]["left_belt"] == "side" and result["metrics"]["end_state"] == "on_floor"


def test_every_shop_job_carries_the_common_task_version_and_says_how_the_part_must_lie():
    from ternfield.families.shop import tasks

    assert {spec.version for spec in tasks.TASKS.values()} == {10}
    for text in (tasks.INSTRUCTIONS["shop_unload"], tasks.INSTRUCTIONS["shop_change_part"], tasks.BELT_INSTRUCTION):
        assert "flat on the floor" in text and "same face down" in text
