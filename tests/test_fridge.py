"""The fridge family: the door shuts by itself and its gasket holds, the judge counts a unit only where the
instruction says it counts, and the instruction states every number the judge uses."""

import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from ternfield import families
from ternfield import run as run_module
from ternfield.agent import AgentSession
from ternfield.families.fridge import controllers, human_time, judge, tasks, tools
from ternfield.families.fridge import layout as L
from ternfield.families.fridge.catalogue import kind_of
from ternfield.families.fridge.cell import door_angle
from ternfield.general import dual_env, dual_model, robot
from ternfield.general.tools import MAX_WAIT_S
from ternfield.seeds import episode_seed, load_master
from ternfield.summary import build_summary

SEED = 31  # ad hoc
UPRIGHT, ON_ITS_SIDE = (1.0, 0.0, 0.0, 0.0), (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)


def place_one() -> AgentSession:
    return AgentSession("fridge_place_one", SEED, "vision")


def door_session(task: str = "fridge_open_hold") -> AgentSession:
    """A session with the right arm, which starts in front of the door, turned out of the door's way."""
    session = AgentSession(task, SEED, "vision")
    aside = [float(v) for v in np.array(dual_env.HOME_ARM["right"]) + [-1.5, 0, 0, 0, 0, 0]]
    assert session.call("move_joints", {"arm": "right", "joints": aside, "speed": 1.0})["status"] == "ok"
    return session


def wait(session, seconds: float) -> None:
    while seconds > 0:
        session.call("wait", {"seconds": min(seconds, MAX_WAIT_S)})
        seconds -= MAX_WAIT_S


def set_door(session, degrees: float) -> None:
    session.sim.data.qpos[session.sim.state.door_qpos] = math.radians(degrees)
    mujoco.mj_forward(session.sim.model, session.sim.data)


def pull_at_handle(session, newtons: float) -> None:
    """A steady pull square to the door at its handle, as a torque about the hinge."""
    session.sim.data.xfrc_applied[session.sim.model.body("door").id, 5] = newtons * L.HANDLE_Y


def put(session, unit, shelf: int, lane: int, quat=UPRIGHT, x: float | None = None) -> None:
    """Set a unit down in a lane without the robot: at its front, or `x` behind the cabinet's front."""
    kind = kind_of(unit.product)
    lying = quat != UPRIGHT
    x = (controllers.slots(unit.product, 1)[0] if x is None else x) + (kind.height / 2 if lying else 0.0)
    up = kind.width / 2 if lying else kind.height / 2
    at = session.scene.extra.cabinet.to_world((x, L.lane_y(lane), L.SHELF_Z[shelf] + up + 0.002))
    address = session.sim.model.joint(f"{unit.name}_joint").qposadr[0]
    session.sim.data.qpos[address : address + 7] = [*at, *quat]
    mujoco.mj_forward(session.sim.model, session.sim.data)


def verdict(session) -> dict:
    session.call("finish", {"message": "done"})
    return session.result()


def new_unit(session):
    return next(unit for unit in session.scene.extra.units if unit.lane is None)


def test_family_is_registered_with_a_reference_and_every_job_of_version_3():
    family = families.FAMILIES["fridge"]
    assert family.general and "reference" in family.controllers
    untimed = {"fridge_open_hold", "fridge_place_one", "fridge_restock_shelf", "fridge_restock"}
    assert set(family.tasks) == untimed | set(tasks.TIMED_TASKS) and len(tasks.TIMED_TASKS) == 6
    assert set(tasks.REPEATED) == set(tasks.TIMED_TASKS) and set(tasks.REPEATED.values()) < untimed
    assert {spec.version for spec in family.tasks.values()} == {7}


@pytest.mark.parametrize("task", ["fridge_place_120", "fridge_place_240", "fridge_place_480"])
def test_timed_one_bottle_job_is_place_one_with_a_limit_on_the_door_and_the_sentence_that_says_so(task):
    limit = int(task.rsplit("_", 1)[1])
    for seed in (SEED, 501):  # ad hoc
        timed, plain = tasks.sample(task, seed), tasks.sample("fridge_place_one", seed)
        assert timed.extra == replace(plain.extra, open_limit_s=limit)
        said = (
            f" The door may be open for no more than {limit} seconds in total over the whole job, or the job does "
            "not count. Every moment the door stands open by more than 5 degrees counts, each time it is open and "
            "also while you think: the cell's clock does not stop."
        )
        assert timed.instruction == plain.instruction + said
    assert tasks.TASKS[task] == tasks.TASKS["fridge_place_one"]
    assert tasks.LIMITS[task] == (85, 1800.0)
    assert human_time.HUMAN_TIME[task] == human_time.HUMAN_TIME["fridge_place_one"]


@pytest.mark.parametrize("degrees", [3.0, 45.0, 119.0])
def test_door_let_go_at_any_angle_shuts_by_itself(degrees):
    session = door_session()
    set_door(session, degrees)
    wait(session, 4.0)
    assert math.degrees(door_angle(session.sim)) < tasks.SHUT_DEG


def test_door_shuts_from_square_in_two_to_three_seconds_and_stops_at_120_degrees():
    session = door_session()
    set_door(session, 90.0)
    wait(session, 2.0)
    assert math.degrees(door_angle(session.sim)) > tasks.SHUT_DEG
    wait(session, 1.0)
    assert math.degrees(door_angle(session.sim)) < tasks.SHUT_DEG
    pull_at_handle(session, 60.0)
    wait(session, 4.0)
    assert math.degrees(door_angle(session.sim)) == pytest.approx(math.degrees(L.DOOR_STOP), abs=2.0)


def test_gasket_holds_the_shut_door_against_a_light_pull_and_lets_go_to_a_firm_one():
    session = door_session()
    pull_at_handle(session, 8.0)
    wait(session, 3.0)
    assert math.degrees(door_angle(session.sim)) < tasks.SHUT_DEG
    pull_at_handle(session, 25.0)
    wait(session, 3.0)
    assert math.degrees(door_angle(session.sim)) > 45.0


def test_unit_standing_in_the_named_lane_counts():
    session = place_one()
    want = session.scene.extra.wants[0]
    put(session, new_unit(session), want.shelf, want.lane)
    result = verdict(session)
    assert result["success"] and result["metrics"]["units_placed"] == 1


def test_unit_standing_in_the_named_lane_against_the_back_lining_counts():
    """Its foot overhangs the shelf's back edge into the gap before the lining: the instruction names no back edge."""
    session = place_one()
    want = session.scene.extra.wants[0]
    unit = new_unit(session)
    put(session, unit, want.shelf, want.lane, x=L.SHELF_X[1] + 0.007 - kind_of(unit.product).width / 2)
    result = verdict(session)
    assert result["success"] and result["metrics"]["units_placed"] == 1


def test_unit_lying_in_the_named_lane_does_not_count():
    session = place_one()
    want = session.scene.extra.wants[0]
    put(session, new_unit(session), want.shelf, want.lane, ON_ITS_SIDE)
    result = verdict(session)
    assert not result["success"] and result["diagnosis"] == "units_missing"
    assert result["metrics"]["units_placed"] == 0 and result["metrics"]["units_tipped"] == 1


def test_unit_standing_in_another_lane_does_not_count():
    session = place_one()
    want = session.scene.extra.wants[0]
    put(session, new_unit(session), want.shelf, (want.lane + 1) % L.LANES)
    result = verdict(session)
    assert not result["success"] and result["diagnosis"] == "units_missing"
    assert result["metrics"]["units_placed"] == 0 and result["metrics"]["units_tipped"] == 0


def test_two_of_six_units_standing_in_the_lane_read_two_of_six_though_the_job_does_not_count():
    session = AgentSession("fridge_restock_shelf", SEED, "vision")
    want = session.scene.extra.wants[0]
    new = [unit for unit in session.scene.extra.units if unit.lane is None]
    for unit, x in zip(new[:2], controllers.slots(want.product, 2)):
        put(session, unit, want.shelf, want.lane, x=x)
    result = verdict(session)
    assert not result["success"] and result["diagnosis"] == "units_missing"
    assert result["metrics"]["units_placed"] == 2 and result["metrics"]["units_wanted"] == 6


WANTED = {"fridge_open_hold": 0, "fridge_place_one": 1, "fridge_restock_shelf": 6, "fridge_restock": 12}


@pytest.mark.parametrize("task", sorted(families.FAMILIES["fridge"].tasks))
def test_every_job_says_how_many_units_it_wants(task):
    wanted = sum(want.count for want in tasks.sample(task, SEED, 1.0).extra.wants)
    assert wanted == WANTED[tasks.REPEATED.get(task, task)]


def test_run_reports_units_placed_of_units_wanted_and_the_summary_prints_their_sums(tmp_path):
    argv = ["--task", "fridge_restock_shelf", "--interface", "agent", "--controller", "idle", "--episodes", "2"]
    report = run_module.run(run_module.parser().parse_args([*argv, "--out", str(tmp_path / "idle")]))
    assert [(e["metrics"]["units_placed"], e["metrics"]["units_wanted"]) for e in report["episodes"]] == [(0, 6)] * 2
    summary = build_summary(tmp_path)
    assert "| controller | mode | noise mm | success | units |" in summary
    assert "| idle | - | 0 | 0/2 | 0/12 | 0% |" in summary


def test_unit_dropped_on_the_floor_and_a_door_left_open_fail_the_job():
    session = place_one()
    unit = new_unit(session)
    address = session.sim.model.joint(f"{unit.name}_joint").qposadr[0]
    session.sim.data.qpos[address : address + 3] = [0.3, -0.9, 0.15]
    pull_at_handle(session, 30.0)
    wait(session, 2.0)
    result = verdict(session)
    assert result["metrics"]["checks"]["unit_on_floor"] and result["metrics"]["checks"]["door_not_shut"]
    assert result["diagnosis"] == "door_not_shut" and result["metrics"]["units_on_floor"] == 1


def test_timed_job_fails_on_the_door_open_time_alone():
    task, limit = next(iter(tasks.TIMED_TASKS.items()))
    session = door_session(task)
    want = session.scene.extra.wants[0]
    new = [unit for unit in session.scene.extra.units if unit.lane is None]
    for unit, x in zip(new, controllers.slots(want.product, want.count)):
        put(session, unit, want.shelf, want.lane, x=x)
    session.judge.open_s = limit - 3.0  # as if the door had already stood open for all but 3 s of the limit
    pull_at_handle(session, 30.0)
    wait(session, 6.0)
    pull_at_handle(session, 0.0)
    wait(session, 4.0)
    result = verdict(session)
    assert result["metrics"]["units_placed"] == want.count and limit < result["metrics"]["door_open_s"] < limit + 9.0
    assert result["diagnosis"] == "door_open_too_long" and not result["success"]


def test_doing_nothing_fails_every_job():
    for task in ("fridge_open_hold", "fridge_place_one"):
        session = AgentSession(task, SEED, "vision")
        controllers.run_idle(session)
        result = session.result()
        assert not result["success"] and result["diagnosis"] in ("door_not_held", "units_missing")


@pytest.mark.parametrize("task", list(tasks.TASKS))
def test_instruction_states_every_number_the_judge_uses(task):
    told = tasks.sample(task, SEED).instruction
    assert tasks.DOOR in told
    assert f"open less than {tasks.SHUT_DEG:g} degree" in told
    assert "no unit is on the floor" in told and "fallen over or left its lane" in told
    assert "What you report does not count" in told or "what you report does not count" in told
    if task == "fridge_open_hold":
        assert f"{tasks.HOLD_DEG:g} degrees or more for {tasks.HOLD_S:g} seconds without a break" in told
    else:
        assert f"tilted less than {tasks.TILT_DEG:g} degrees" in told and "at rest" in told
        assert "wholly inside the cabinet" in told and "between that lane's dividers" in told
        assert f"looked at {judge.SETTLE_STEPS * 0.02:g} seconds after you finish" in told
    if task in tasks.TIMED_TASKS:
        assert f"no more than {tasks.TIMED_TASKS[task]} seconds in total" in told
        assert f"more than {tasks.OPEN_DEG:g} degrees counts" in told and "also while you think" in told
    else:
        assert "seconds in total" not in told


def test_scene_comes_from_the_seed_alone_and_wanted_lanes_bear_their_labels():
    first, again, other = (tasks.sample("fridge_restock", seed).extra for seed in (SEED, SEED, SEED + 1))
    assert first == again and first != other
    assert {want.shelf for want in first.wants} >= {0, len(L.SHELF_Z) - 1} and sum(w.count for w in first.wants) == 12
    for want in first.wants:
        assert first.labels[want.shelf][want.lane] == want.product
        assert sum(unit.product == want.product and unit.lane is None for unit in first.units) == want.count


def pane_through_the_head_camera(session, size=(320, 240)) -> tuple[np.ndarray, np.ndarray]:
    """What the head camera shows where the glass of the job's door is, as built and with the glass taken away: the
    brightness (0 to 255) of every pixel of the pane, in the two pictures."""
    sim = session.sim
    glass = sim.model.geom("door_glass").id
    assert sim.model.geom_contype[glass] == 0 and sim.model.geom_conaffinity[glass] == 0  # seen, never touched
    outlines = mujoco.Renderer(sim.model, size[1], size[0])
    outlines.enable_segmentation_rendering()
    outlines.update_scene(sim.data, dual_model.HEAD_CAMERA)
    pane = outlines.render()[:, :, 0] == glass
    outlines.close()
    assert pane.mean() > 0.2  # the pane fills a good part of the picture
    built = sim.render(dual_model.HEAD_CAMERA, *size).astype(float).mean(axis=2)[pane]
    sim.model.geom_rgba[glass, 3] = 0.0
    bare = sim.render(dual_model.HEAD_CAMERA, *size).astype(float).mean(axis=2)[pane]
    return built, bare


def test_shut_glass_door_shows_in_the_head_camera_and_the_stock_behind_it_stays_clear():
    session = place_one()
    assert math.degrees(door_angle(session.sim)) < 1.0
    built, bare = pane_through_the_head_camera(session)
    session.close()
    seen = float(np.abs(built - bare).mean())  # how far the glass changes a pixel of the pane, in grey levels
    kept = float(np.cov(built, bare)[0, 1] / bare.var(ddof=1))  # the share of the scene's contrast that comes through
    assert seen > 27.0, (seen, kept)  # 36.0; the 16% tint without sheen of task version 5 gave 17.8
    assert kept > 0.45, (seen, kept)  # 0.59; version 5 gave 0.71


def test_open_hand_has_room_at_every_can_of_the_crate_also_at_one_that_stands_near_a_side_wall():
    """With side walls higher than the hand at a can, the open hand did not fit between the wall and a can that the
    seed stands off its row's middle towards the wall (public slot 0 of fridge_restock_shelf)."""
    session = AgentSession("fridge_restock_shelf", 674, "vision")  # ad hoc: a can 64 mm from a side wall
    operator = controllers.Operator(session, 0.0)
    for unit in operator.new_units(session.scene.extra.wants[0].product):  # each row from its front
        operator.look()
        folds = controllers.R.solutions("left", operator.lift, operator.grasp_pose(unit, 0.0))
        arms = [{"left": fold, "right": operator.joints["right"]} for fold in folds]
        assert any(operator.reach.touching(operator.lift, both, (("left", unit.name),)) is None for both in arms)
        address = session.sim.model.joint(f"{unit.name}_joint").qposadr[0]
        session.sim.data.qpos[address : address + 3] = [0.3, -0.9, 0.15]  # taken out of the crate


def floor_distance(sim, geom: int, point) -> float:
    """How far a point on the floor plan is from the outline of a geom's box, seen from above."""
    centre, half = sim.model.geom_aabb[geom][:3], sim.model.geom_aabb[geom][3:]
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    corners = (sim.data.geom_xpos[geom] + (centre + signs * half) @ sim.data.geom_xmat[geom].reshape(3, 3).T)[:, :2]
    nearest = math.inf
    for k, start in enumerate(corners):
        for end in corners[k + 1 :]:
            along = np.clip((point - start) @ (end - start) / max((end - start) @ (end - start), 1e-12), 0.0, 1.0)
            nearest = min(nearest, float(np.linalg.norm(start + along * (end - start) - point)))
    return nearest


def test_shop_shelving_is_out_of_both_arms_reach_and_the_neighbouring_coolers_are_solid():
    """What an arm can get to must stop it: the coolers beside the job's own do. The shelving touches nothing, so
    it has to stand where no hand comes, at any height of the lift."""
    sim = place_one().sim
    model = sim.model
    hand = robot.UR5E.reach + robot.TCP_OFFSET + robot.PAD_BEYOND_TCP_MM / 1000
    mounts = [dual_model.mount(side, 0.0)[:2] for side in dual_model.SIDES]
    shelving = solid = 0
    for geom in range(model.ngeom):
        body = model.body(model.geom_bodyid[geom]).name
        touches = bool(model.geom_contype[geom] or model.geom_conaffinity[geom])
        if body.endswith("_shelving"):
            shelving += 1
            assert not touches and min(floor_distance(sim, geom, mount) for mount in mounts) > hand + 0.5
        elif body.startswith("cooler"):
            solid += touches
    names = [model.geom(geom).name for geom in range(model.ngeom) if model.geom_contype[geom]]
    assert shelving > 100 and solid >= 3 * 9
    assert {"cooler1_door", "cooler1_bar", "cooler1_wall_handle", "cooler1_plinth"} <= set(names)
    assert "More coolers stand in a row on the hinge side" in tools.SYSTEM_TEXT["code"]


def test_reference_closes_its_hand_on_the_handle_without_a_blow_near_the_force_limit(monkeypatch):
    """The fingers closing at full force on the fixed bar struck it with 150 to 380 N for a few milliseconds: a
    protective stop whenever the robot's force reading fell on that moment (public slot 19 of fridge_open_hold)."""
    session = AgentSession("fridge_open_hold", SEED, "vision")
    hand, peak, step = session.sim.state.robot.arms["right"], [0.0], mujoco.mj_step

    def one_at_a_time(model, data, nstep=1):
        for _ in range(nstep):
            step(model, data)
            peak[0] = max(peak[0], float(np.linalg.norm(hand.tool_load()[0])))

    monkeypatch.setattr(mujoco, "mj_step", one_at_a_time)
    operator = controllers.Operator(session, 0.0)
    operator.take_handle(operator.plan_door(operator.lift))
    assert session.call("get_state", {})["right"]["gripper"]["object_detected"]
    assert peak[0] < 0.6 * robot.FORCE_LIMIT


def test_reference_plans_a_lane_for_a_door_no_wider_open_than_it_then_holds_it():
    """The pull ends a little short of where it aims. Planned for the door at the aim, the first unit's way passed
    the door with less room than the half degree it stood short, and the next units had no way (public slot 0 of
    fridge_restock_shelf)."""
    session = AgentSession("fridge_open_hold", SEED, "vision")
    operator = controllers.Operator(session, 0.0)
    operator.door_thought_open = True
    operator.look()
    door = session.sim.model.joint(controllers.DOOR_JOINT).qposadr[0]
    thought = float(operator.reach.data.qpos[door])
    operator.open_door(operator.plan_door(operator.lift))
    assert door_angle(session.sim) >= thought >= math.radians(tasks.HOLD_DEG)


def test_reference_goes_on_planning_when_the_ways_out_of_the_lane_fail_for_one_way_of_holding(monkeypatch):
    """Public slot 3 of fridge_place_one: no way in had a way out with the hand square on the unit, and the search
    with the hand turned began from nothing in place of the arm's joint angles and crashed."""
    operator = controllers.Operator(place_one(), 0.0)
    want = operator.cooler.wants[0]
    unit, lift = operator.new_units(want.product)[0], controllers.SHELF_LIFTS[want.shelf][0]
    operator.door_thought_open = True
    held = operator.plan_door(lift)["held"]
    front = controllers.slots(want.product, want.count)[-1]
    set_down, lines = operator.slot_pose(want, front, controllers.SET_DOWN), operator.lines
    ways_over, holds = operator._ways_over, []

    def no_way_out_for_the_first_hold(lift, side, start, poses, others, ignore):
        if len(poses) == 2 and np.allclose(poses[0], set_down) and len(holds) < 2:
            return None
        return lines(lift, side, start, poses, others, ignore)

    def counted(*args):
        holds.append(True)
        return ways_over(*args)

    monkeypatch.setattr(operator, "lines", no_way_out_for_the_first_hold)
    monkeypatch.setattr(operator, "_ways_over", counted)
    operator.tucks = operator.tucks[:2]
    assert operator.plan_unit(lift, operator.joints["left"], held, unit, want, front) is not None


def test_reference_takes_another_unit_first_when_it_has_no_way_with_the_next(monkeypatch):
    """Public slot 3 of fridge_restock: the third carton stood at the back of its row behind the next row's carton,
    which the forearm touched on the way down to it; with that carton taken first there is a way."""
    operator = controllers.Operator(AgentSession("fridge_restock", SEED, "vision"), 0.0)
    want = operator.cooler.wants[0]
    waiting = operator.new_units(want.product)[1:3]
    ways = {waiting[0].name: None, waiting[1].name: {"reach": []}}
    monkeypatch.setattr(operator, "plan_unit", lambda lift, left, right, unit, want, x: ways[unit.name])
    assert operator.plan_next(0.3, waiting, want, 0.1) == (waiting[1], {"reach": []})
    assert operator.plan_next(0.3, waiting[:1], want, 0.1) is None


@pytest.mark.slow
def test_reference_holds_the_door_open_with_one_arm_while_the_other_arm_moves():
    session = AgentSession("fridge_open_hold", SEED, "vision")
    operator = controllers.Operator(session, 0.0)
    operator.open_door(operator.plan_door(operator.lift))
    left = np.array(session.call("get_state", {})["left"]["joints"])
    lowest = [math.degrees(door_angle(session.sim))]
    session.sim.on_step = lambda sim: lowest.__setitem__(0, min(lowest[0], math.degrees(door_angle(sim))))
    for turn in (0.5, -0.5, 0.0):
        moved = session.call("move_joints", {"arm": "left", "joints": list(left + [turn, 0, 0, 0, 0, 0]), "speed": 1.0})
        assert moved["status"] == "ok"
    wait(session, 5.0)
    assert lowest[0] >= tasks.HOLD_DEG
    session.call("set_gripper", {"arm": "right", "opening_mm": 85.0})
    wait(session, 4.0)
    assert math.degrees(door_angle(session.sim)) < tasks.SHUT_DEG  # no hold-open position


@pytest.mark.slow
@pytest.mark.parametrize("task", ["fridge_open_hold", "fridge_place_one"])
def test_reference_does_the_job(task):
    session = AgentSession(task, SEED, "vision")
    controllers.run_reference(session)
    result = session.result()
    assert result["success"] and result["metrics"]["protective_stops"] == 0


@pytest.mark.slow
def test_reference_places_the_bottle_in_the_lowest_lane_by_the_handle_with_the_cooler_parked_towards_the_robot():
    """Public slot 45: the hand enters the lane 0.32 m from the left shoulder's axis, where no straight line leads
    from a tuck to the entry pose and the reference gave up with "no way to the lane". About five minutes."""
    session = AgentSession("fridge_place_one", episode_seed(load_master("public"), "public", 45), "state")
    controllers.run_reference(session)
    result = session.result()
    assert result["success"] and result["metrics"]["protective_stops"] == 0
