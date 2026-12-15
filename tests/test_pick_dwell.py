"""The pick family, dwell jobs: pick_one with a deadline. The stock tote stays at the pick position for a set
time; then the conveyor carries it off to the next station, with whatever is still in it."""

import numpy as np
import pytest
from test_pick import SEED, started, units

from ternfield import families
from ternfield import run as run_module
from ternfield.families.pick import arm, controllers, grasp, tasks
from ternfield.families.pick import layout as L
from ternfield.families.pick import places as P
from ternfield.families.pick import transfer as T
from ternfield.general import robot
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER

TASKS = {"pick_dwell_60": 60, "pick_dwell_120": 120, "pick_dwell_240": 240}
SENTENCE = " The tote stays at the station for {seconds} s from now; then the conveyor moves it on to the next station."
RUN_S = T.TRAVEL / T.SPEED + T.SPEED / T.RAMP  # s from the release to the stop at the next station


def waited(session, seconds: float) -> None:
    while seconds > 0.0 and not session.done:
        session.call("wait", {"seconds": min(seconds, 60.0)})
        seconds -= 60.0


def slide(session) -> float:
    return float(session.sim.data.qpos[session.sim.state.transfer.slide_q])


def test_dwell_jobs_are_registered_with_the_limits_agreed():
    family = families.FAMILIES["pick"]
    for task, seconds in TASKS.items():
        assert (family.tasks[task].tool_budget, family.tasks[task].time_limit_s) == (80, seconds + 180)


@pytest.mark.parametrize("task", list(TASKS))
def test_a_dwell_job_draws_the_scene_of_pick_one_and_says_how_long_the_tote_stays(task):
    for seed in (SEED, SEED + 1):
        control, dwell = tasks.sample("pick_one", seed), tasks.sample(task, seed)
        for field in ("tote", "carton", "packages", "order", "belt"):
            assert getattr(dwell.extra, field) == getattr(control.extra, field)
        assert dwell.instruction == control.instruction + SENTENCE.format(seconds=TASKS[task])
        assert dwell.extra.dwell_s == TASKS[task] and control.extra.dwell_s is None


def test_the_tote_stands_until_its_time_is_up_and_then_rides_off_with_what_is_in_it():
    session = started("pick_dwell_60")
    sim, station = session.sim, session.scene.extra
    before = {package.name: P.pose(sim, package.name) for package in station.packages}
    waited(session, 59.9)
    assert slide(session) == pytest.approx(0.0, abs=1e-5)
    speeds = []
    while slide(session) < T.TRAVEL - 0.02:  # the attempt ends when the tote has stopped
        was = slide(session)
        session.call("wait", {"seconds": 0.1})
        speeds.append((slide(session) - was) / 0.1)
    assert max(speeds) == pytest.approx(T.SPEED, abs=0.01) and speeds[-1] < 0.6 * T.SPEED
    assert max(abs(np.diff(speeds))) / 0.1 < 1.5 * T.RAMP  # no jerk at the start or on the way to the stop
    assert len(speeds) * 0.1 == pytest.approx(RUN_S, abs=1.0)
    waited(session, 3.0)
    assert slide(session) == pytest.approx(T.TRAVEL, abs=0.01)
    for package in station.packages:
        place, turned = P.pose(sim, package.name)
        assert P.where(sim, station, package) == P.TOTE
        assert place - before[package.name][0] == pytest.approx([0.0, T.TRAVEL, 0.0], abs=0.01)  # it has not slid in the tote
        assert turned[2, 2] > 0.999  # and stands as it stood
    near_corner = np.hypot(station.tote.x - L.TOTE_OUTER[0] / 2, station.tote.y + T.TRAVEL - L.TOTE_OUTER[1] / 2)
    assert near_corner > robot.REACH + 0.3


def test_doing_nothing_fails():
    session = started("pick_dwell_60")
    controllers.CONTROLLERS["idle"](session)
    result = session.result()
    assert not result["success"] and result["diagnosis"] == "order_incomplete" and result["metrics"]["tote_travel_m"] < 0.1


def test_reference_takes_the_item_before_the_tote_leaves():
    session = started("pick_dwell_60")
    controllers.CONTROLLERS["reference"](session)
    result = session.result()
    assert result["success"] and result["diagnosis"] is None and result["end_reason"] == "finish"
    assert result["metrics"]["lifted_before_release"] and result["metrics"]["units_correct_in_carton"] == 1


@pytest.mark.slow
def test_a_reference_that_starts_too_late_finds_the_tote_gone():
    on_time = started("pick_dwell_60")
    controllers.CONTROLLERS["reference"](on_time)
    needs = on_time.result()["metrics"]["lifted_at_s"]
    late = started("pick_dwell_60")
    waited(late, 60.0 - needs + 30.0)
    controllers.CONTROLLERS["reference"](late)
    result = late.result()
    assert not result["success"] and result["diagnosis"] == "ordered_left_with_tote"
    assert result["metrics"]["checks"]["ordered_left_with_tote"] and result["metrics"]["tote_travel_m"] > T.LEFT
    assert result["metrics"]["units_correct_in_carton"] == 0 and result["metrics"]["packages_dropped"] == 0


def test_the_attempt_ends_when_the_tote_has_gone_with_the_ordered_item_and_the_run_repeats_exactly():
    hashes = []
    for _ in range(2):
        session = started("pick_dwell_60")
        waited(session, 60.0)
        session.call("wait", {"seconds": 5.0})
        assert not session.done  # the tote is on its way
        session.call("wait", {"seconds": 5.0})  # it stops during this call, and the call is the last
        result = session.result()
        assert result["end_reason"] == "task_over" and result["diagnosis"] == "ordered_left_with_tote"
        assert result["sim_time"] == pytest.approx(70.0 + 2.0, abs=0.1) and result["tool_calls"] == 3
        hashes.append(session.sim.trajectory_hash())
    assert hashes[0] == hashes[1]


@pytest.mark.slow
def test_the_item_put_in_the_carton_after_the_tote_has_left_still_counts():
    session = started("pick_dwell_60")
    op = controllers.Operator(session, 0.0)
    package = units(session, ordered=True)[0]
    width = op.take(package, op.way_to(package, (session.scene.extra.tote_walls(),)))
    waited(session, 75.0)
    assert slide(session) == pytest.approx(T.TRAVEL, abs=0.01) and not session.done
    op.put_in_carton(package, width)
    session.call("finish", {"message": "Done."})
    result = session.result()
    assert result["success"] and result["metrics"]["packages_in"] == {"carton": 1, "tote": 4}


@pytest.mark.slow
def test_a_gripper_in_the_tote_holds_it_back_like_any_other_thing_in_its_way():
    """The fingertips reach in as deep as the rim's section is high: the rim runs into them. A gripper that is in
    deeper ends with its linkage under the rim, and lifting it then pulls on a tote that cannot come up."""
    session = started("pick_dwell_60")
    sim, station = session.sim, session.scene.extra
    others = [(P.PRODUCTS[p.code], *P.pose(sim, p.name)) for p in station.packages]
    down = grasp.tool_rotation((0.0, 1.0))
    spots = [(*station.tote.to_world(u, v), L.TOTE_RIM_Z - 0.02) for v in np.arange(-0.2, 0.21, 0.02) for u in np.arange(-0.12, 0.13, 0.02)]
    walls = (station.tote_walls(),)
    spot = next(spot for spot in spots if grasp.fits(spot, down, 0.040, others, walls, room=0.015) and arm.reaches(spot, down, others, walls))
    op = controllers.Operator(session, 0.0)
    op.grip(40.0)
    op.move([spot[0], spot[1], L.CARRY_Z], down, "joint")
    op.move(spot, down)
    waited(session, 80.0 - sim.time)
    held_at = slide(session)
    assert 0.0 < held_at < 2 * L.TOTE_INNER[1] and not sim.state.robot.protective_stop
    assert np.linalg.norm(sim.state.robot.tool_load()[0]) < robot.FORCE_LIMIT / 3
    waited(session, 10.0)
    assert slide(session) == pytest.approx(held_at, abs=0.002)  # it waits
    assert all(P.where(sim, station, package) == P.TOTE for package in station.packages)
    op.move([spot[0], spot[1], L.CARRY_Z], down)
    waited(session, RUN_S + 3.0)
    assert slide(session) == pytest.approx(T.TRAVEL, abs=0.01)
    assert all(P.where(sim, station, package) == P.TOTE for package in station.packages)
    assert all(P.pose(sim, package.name)[1][2, 2] > 0.999 for package in station.packages)  # none was knocked over


def test_a_dwell_run_replays_with_the_tote_leaving_as_it_did(tmp_path):
    out = tmp_path / "run"
    argv = ["--task", "pick_dwell_60", "--interface", "agent", "--controller", "reference", "--observation-mode", "state"]
    report = run_module.run(run_module.parser().parse_args([*argv, "--episodes", "1", "--out", str(out)]))
    assert report["episodes"][0]["success"]
    assert verify(report["episodes"][0], replay_episode(out, report, 0, PUBLIC_MASTER)) == []
