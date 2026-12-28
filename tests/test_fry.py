"""fry: the fry station. What the oil does to the food, what the judge asks for, and that nothing a model is given
holds a place of anything."""

import math
import re

import mujoco
import numpy as np
import pytest

from ternfield import families
from ternfield import run as run_module
from ternfield.agent import AgentSession
from ternfield.families.fry import cell, controllers, places, tasks
from ternfield.families.fry import layout as L
from ternfield.families.fry.judge import FryJudge
from ternfield.general import modes
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER
from ternfield.sim import CONTROL_DT

DROP, ONE, TWO = tasks.DROP, tasks.ONE, tasks.TWO
SEED = 5
DOWN = [0.0, math.pi, 0.0]
GOOD_S = {L.NUGGETS: 200.0, L.TENDERS: 320.0}


def put(session: AgentSession, name: str, position, quat=None) -> None:
    """Put a basket or a piece somewhere (world), as a hand would, at rest."""
    sim = session.sim
    joint = sim.model.joint(f"{name}_joint")
    at, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    sim.data.qpos[at : at + 3] = position
    if quat is not None:
        sim.data.qpos[at + 3 : at + 7] = quat
    sim.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    baskets = [basket.name for basket in sim.scene.extra.baskets]
    if name in baskets:  # set there as if carried by its handle: the judge fails a basket that got somewhere by itself
        session.judge._lay[baskets.index(name)] = np.array(position, dtype=float)


def seat(session: AgentSession, basket) -> None:
    """Stand a basket in its half of the vat with what is in it, level."""
    carry(session, basket, (L.FRYER[0] + L.SEAT_X, L.FRYER[1] + basket.sign * L.SEAT_Y, L.SUPPORT_Z + 0.002))


def carry(session: AgentSession, basket, stand) -> None:
    """Move a basket with what is in it to a place (world, the middle of its floor), level."""
    origin, frame = places.pose(session.sim, basket.name)
    stand = np.array(stand)
    inside = [(piece.name, frame.T @ (places.pose(session.sim, piece.name)[0] - origin)) for piece in basket.pieces]
    put(session, basket.name, stand, (1.0, 0.0, 0.0, 0.0))
    for name, offset in inside:
        if places.in_basket(session.sim, basket.name, stand + offset):
            put(session, name, stand + offset)


def cooked(session: AgentSession, basket, seconds: float) -> None:
    state = session.sim.state
    for piece in basket.pieces:
        state.cook_steps[state.pieces[piece.name]] = round(seconds / CONTROL_DT)


def panned(session: AgentSession, basket, pan) -> None:
    """Lay a basket's pieces into a pan."""
    for k, piece in enumerate(basket.pieces):
        x, y = (k % 4 - 1.5) * 0.11, (k // 4 - 1.0) * 0.08
        put(session, piece.name, (pan.x + x, pan.y + y, L.COUNTER_TOP + L.PAN_WALL + 0.012), (1.0, 0.0, 0.0, 0.0))


def served(task: str, seconds=GOOD_S) -> AgentSession:
    """The job's end as it should be, made by hand: every piece cooked and in its pan, the baskets on the rail."""
    session = AgentSession(task, SEED, "vision")
    station = session.sim.scene.extra
    for basket in station.baskets:
        cooked(session, basket, seconds[basket.product])
        panned(session, basket, station.pan_for(basket.product))
    return session


def press(session: AgentSession, side: str) -> None:
    """Hold a timer button in for a moment by force, as a finger would."""
    sim = session.sim
    dof = int(sim.model.joint(f"button_{side}").dofadr[0])
    sim.data.qfrc_applied[dof] = 20.0
    session.call("wait", {"seconds": 0.3})
    sim.data.qfrc_applied[dof] = 0.0
    session.call("wait", {"seconds": 0.3})


def ended(session: AgentSession) -> dict:
    session.call("finish", {"message": "done"})
    return session.result()


def test_family_is_registered_and_every_job_is_a_moving_world_at_version_3():
    family = families.FAMILIES["fry"]
    assert family.general and set(family.tasks) == {DROP, ONE, TWO}
    assert all(spec.world_moves and spec.version == 4 for spec in family.tasks.values())
    for task in family.tasks:
        human = family.human_time[task]
        assert human.low < human.seconds < human.high and human.basis.startswith("MTM-1")


def test_every_instruction_says_when_the_station_is_looked_at_and_what_must_be_at_rest_then():
    assert FryJudge.hold_steps * CONTROL_DT == 2.0
    for task in (DROP, ONE, TWO):
        assert (
            "Nothing may be dropped on the floor. The station is looked at 2 seconds after you finish: by then "
            "everything must be at rest and no part of the gripper may be touching a basket."
        ) in tasks.sample(task, SEED).instruction


def test_a_basket_against_a_vat_wall_is_in_the_vat_and_the_rail_and_the_fryer_top_are_told_apart():
    session = AgentSession(DROP, SEED, "vision")
    name = session.sim.scene.extra.baskets[0].name
    assert places.basket_place(session.sim, name) == places.ON_RAIL
    beyond = L.FRYER[1] + L.VAT_HALF_Y + 0.001  # a corner of the floor 1 mm past the vat's side wall
    put(session, name, (L.FRYER[0] + L.SEAT_X, beyond - L.BASKET[1] / 2, L.SUPPORT_Z + 0.002), (1.0, 0.0, 0.0, 0.0))
    assert not places.under_oil(places.basket_low(session.sim, name))
    assert places.basket_place(session.sim, name) == places.IN_VAT
    put(session, name, (L.FRYER[0] + 0.10, 0.0, L.RIM + 0.006), (0.7071068, 0.0, 0.0, 0.7071068))
    session.call("wait", {"seconds": 1.5})
    assert places.basket_place(session.sim, name) == places.ON_FRYER


def test_a_cooked_basket_taken_from_over_the_vat_before_it_has_drained_fails():
    for drained_s, diagnosis in ((L.DRAIN_S[0] - CONTROL_DT, "basket_not_drained"), (L.DRAIN_S[0], None)):
        session = served(ONE)
        log = session.sim.state.baskets[session.sim.scene.extra.baskets[0].name]
        log.lifted_at, log.drain_steps = 200.0, round(drained_s / CONTROL_DT)
        result = ended(session)
        assert result["diagnosis"] == diagnosis and result["metrics"]["served"] == L.PIECES


def test_the_drain_time_is_the_foods_time_over_the_vat_out_of_the_oil_since_it_last_came_out():
    session = AgentSession(ONE, SEED, "vision")
    state, basket = session.sim.state, session.sim.scene.extra.baskets[0]
    log, x, y = state.baskets[basket.name], L.FRYER[0] + L.SEAT_X, L.FRYER[1] + basket.sign * L.SEAT_Y

    def watched(periods: int) -> int:
        for _ in range(periods):
            cell._baskets(session.sim, state)
        return log.drain_steps

    seat(session, basket)
    assert watched(5) == 0 and log.in_oil
    carry(session, basket, (x, y, L.RIM + 0.03))
    assert watched(100) == 100
    carry(session, basket, (x - 0.40, y, L.RIM + 0.03))  # off the vat for a moment: that time does not count
    assert watched(10) == 100
    carry(session, basket, (x, y, L.RIM + 0.03))  # and back over it: the time goes on
    assert watched(200) == 300
    panned(session, basket, session.sim.scene.extra.pan_for(basket.product))
    assert watched(50) == 300  # an empty basket over the vat drains nothing
    seat(session, basket)  # dipped again empty, as when it is hung back clumsily
    watched(5)
    carry(session, basket, (x, y, L.RIM + 0.03))
    assert watched(50) == 300 and log.lifted_at == session.sim.time


def test_a_seed_moves_the_pans_swaps_their_labels_and_the_baskets_sides():
    stations = [tasks.sample(TWO, seed).extra for seed in range(40)]
    assert {station.baskets[0].side for station in stations} == set(L.SIDES)
    assert len({station.pans[0].product for station in stations}) == 2
    assert len({round(station.pans[0].y, 4) for station in stations}) > 30
    assert all(len(basket.pieces) == L.PIECES for station in stations for basket in station.baskets)
    assert tasks.sample(TWO, 3) == tasks.sample(TWO, 3)


@pytest.mark.parametrize("task", [DROP, ONE, TWO])
def test_doing_nothing_fails_every_job(task):
    session = AgentSession(task, SEED, "vision")
    controllers.CONTROLLERS["idle"](session)
    result = session.result()
    assert not result["success"] and result["diagnosis"] is not None and result["tool_calls"] == 1
    metrics = result["metrics"]
    assert metrics["left_in_basket"] == metrics["wanted"] and metrics["on_floor"] == 0  # the scene starts whole
    assert all(entry["basket_end"] == places.ON_RAIL for entry in metrics["baskets"].values())


def test_cook_seconds_gather_only_while_a_piece_is_under_the_oil():
    session = AgentSession(TWO, SEED, "vision")
    state, (first, second) = session.sim.state, session.sim.scene.extra.baskets
    session.call("wait", {"seconds": 2.0})
    assert not cell.cook_s(state).any()  # hanging over the vat, 12 mm above the rim, cooks nothing
    seat(session, first)
    session.call("wait", {"seconds": 3.0})
    seconds = cell.cook_s(state)
    assert all(seconds[state.pieces[piece.name]] == pytest.approx(3.0, abs=0.05) for piece in first.pieces)
    assert not any(seconds[state.pieces[piece.name]] for piece in second.pieces)
    origin = places.pose(session.sim, first.name)[0]
    for piece in first.pieces:  # out of the oil and into a pan: the time stands
        put(session, piece.name, (origin[0], -0.6 + 0.01 * state.pieces[piece.name], L.RIM + 0.05))
    session.call("wait", {"seconds": 1.0})
    assert np.array_equal(cell.cook_s(state), seconds)
    log = state.baskets[first.name]
    assert log.dropped_at == pytest.approx(2.0, abs=0.05) and log.lifted_at is None and log.in_oil


def test_a_piece_darkens_with_its_time_in_the_oil():
    window = L.WINDOW_S[L.NUGGETS]
    assert cell.colour(0.0, window) == pytest.approx(L.FROZEN)
    assert cell.colour(window[0], window) == pytest.approx(L.GOLDEN)
    assert cell.colour(window[1], window) == pytest.approx(L.GOLDEN)
    assert cell.colour(L.DARK_AFTER * window[1], window) == pytest.approx(L.DARK)


@pytest.mark.parametrize("task", [ONE, TWO])
def test_every_piece_cooked_in_its_pan_and_the_baskets_on_the_rail_passes(task):
    result = ended(served(task))
    assert result["success"], result["diagnosis"]
    assert result["metrics"]["served"] == result["metrics"]["wanted"] == L.PIECES * len(tasks.PRODUCTS_OF[task])


@pytest.mark.parametrize(
    "seconds, diagnosis",
    [(180.0, None), (179.98, "piece_undercooked"), (240.0, None), (240.02, "piece_overcooked")],
)
def test_the_window_counts_its_two_ends_in(seconds, diagnosis):
    result = ended(served(ONE, {L.NUGGETS: seconds}))
    assert result["diagnosis"] == diagnosis and result["success"] is (diagnosis is None)


def test_the_tenders_window_is_their_own():
    result = ended(served(TWO, {L.NUGGETS: 200.0, L.TENDERS: 200.0}))
    assert result["diagnosis"] == "piece_undercooked" and result["metrics"]["undercooked"] == L.PIECES


def test_pieces_in_the_other_pan_fail_as_wrong_pan():
    session = served(TWO)
    station = session.sim.scene.extra
    nuggets = next(basket for basket in station.baskets if basket.product == L.NUGGETS)
    tenders_pan = station.pan_for(L.TENDERS)
    for k, piece in enumerate(nuggets.pieces[:3]):
        put(session, piece.name, (tenders_pan.x - 0.2 + 0.06 * k, tenders_pan.y, L.RIM + 0.02))
    result = ended(session)
    assert result["diagnosis"] == "piece_wrong_pan" and result["metrics"]["wrong_pan"] == 3


def test_a_piece_on_the_floor_fails():
    session = served(ONE)
    put(session, session.sim.scene.extra.baskets[0].pieces[0].name, (0.5, -0.5, 0.05))
    result = ended(session)
    assert result["diagnosis"] == "piece_on_floor" and result["metrics"]["on_floor"] == 1


def test_a_piece_left_in_the_basket_fails_as_not_in_pan():
    session = served(ONE)
    basket = session.sim.scene.extra.baskets[0]
    origin, frame = places.pose(session.sim, basket.name)
    put(session, basket.pieces[0].name, origin + frame @ [0.0, 0.0, 0.03])
    result = ended(session)
    assert result["diagnosis"] == "piece_not_in_pan" and result["metrics"]["left_in_basket"] == 1


def test_a_basket_left_in_the_oil_fails_though_every_piece_is_served():
    session = AgentSession(ONE, SEED, "vision")
    station = session.sim.scene.extra
    basket = station.baskets[0]
    seat(session, basket)
    cooked(session, basket, GOOD_S[L.NUGGETS])
    panned(session, basket, station.pan_for(L.NUGGETS))
    result = ended(session)
    assert result["diagnosis"] == "basket_left_in_oil" and result["metrics"]["served"] == L.PIECES
    assert result["metrics"]["baskets"][basket.name]["basket_end"] == places.IN_VAT


def test_a_basket_resting_on_top_of_the_fryer_passes_and_one_on_the_counter_does_not():
    for at, diagnosis in (((L.FRYER[0] + 0.10, 0.0, L.RIM + 0.006), None), ((L.FRYER[0] + 0.3, -0.6, L.RIM + 0.02), "basket_not_put_back")):  # fmt: skip
        session = served(ONE)
        put(session, session.sim.scene.extra.baskets[0].name, at, (0.7071068, 0.0, 0.0, 0.7071068))
        session.call("wait", {"seconds": 1.5})
        assert ended(session)["diagnosis"] == diagnosis


def test_the_robot_in_the_oil_fails_whatever_else_was_done():
    session = served(ONE)
    basket = session.sim.scene.extra.baskets[0]
    free = [L.FRYER[0] + L.SEAT_X, L.FRYER[1] - basket.sign * L.SEAT_Y]  # the half of the vat nothing hangs over
    for z in (L.RIM + 0.15, L.OIL_Z - 0.02):
        pose = {"position": [free[0], free[1], z - L.BASE[2]], "rotation_vector": DOWN}
        assert session.call("move_pose", {**pose, "path": "linear", "speed": 0.5})["status"] == "ok"
    session.call("move_pose", {"position": [free[0], free[1], L.RIM + 0.15 - L.BASE[2]], "rotation_vector": DOWN, "path": "linear", "speed": 0.5})  # fmt: skip
    result = ended(session)
    assert result["diagnosis"] == "robot_in_oil" and result["metrics"]["robot_in_oil_s"] > 0.2
    assert result["metrics"]["served"] == L.PIECES


def test_the_timers_count_cancel_and_tell_done_and_are_no_part_of_the_verdict():
    session = served(ONE)
    timers = session.sim.state.timers
    press(session, L.LEFT)
    assert timers[L.LEFT].state == cell.RUNNING and timers[L.RIGHT].state == cell.IDLE
    press(session, L.LEFT)
    assert timers[L.LEFT].state == cell.IDLE
    press(session, L.RIGHT)
    timers[L.RIGHT].since -= L.TIMER_S[L.RIGHT]  # its time is up
    session.call("wait", {"seconds": 0.1})
    assert timers[L.RIGHT].state == cell.DONE and timers[L.RIGHT].shown == (True, 0)
    result = ended(session)  # with DONE still showing and never acknowledged
    assert result["success"] and result["metrics"]["timer_presses"] == {L.LEFT: 2, L.RIGHT: 1}
    assert ended(served(ONE))["metrics"]["timer_presses"] == {L.LEFT: 0, L.RIGHT: 0}


def test_the_arm_presses_a_timer_button_with_its_fingertips():
    session = AgentSession(ONE, SEED, "vision")
    timers = session.sim.state.timers
    controllers.Operator(session, 0.0).press_timer(L.LEFT)
    assert (timers[L.LEFT].state, timers[L.LEFT].presses) == (cell.RUNNING, 1) and timers[L.RIGHT].presses == 0
    assert not session.sim.state.robot.protective_stop
    session.call("wait", {"seconds": 3.0})
    assert timers[L.LEFT].shown[0] is False and L.TIMER_S[L.LEFT] - 6 < timers[L.LEFT].shown[1] <= L.TIMER_S[L.LEFT] - 3


def test_the_drop_job_wants_the_basket_standing_in_the_oil_by_itself():
    session = AgentSession(DROP, SEED, "vision")
    basket = session.sim.scene.extra.baskets[0]
    seat(session, basket)
    session.call("wait", {"seconds": 1.0})
    result = ended(session)
    assert result["success"], result["diagnosis"]
    assert result["metrics"]["baskets"][basket.name]["basket_end"] == places.IN_VAT


@pytest.mark.parametrize("force", [20.0, 100.0, 235.0])
def test_gripper_closed_on_a_basket_grip_reads_the_grip_at_any_force(force):
    session = AgentSession(ONE, SEED, "vision")
    hand = controllers.Operator(session, 0.0)
    position, turn = controllers.hand_for(*hand.basket_at(session.sim.scene.extra.baskets[0].name))
    hand.grip(controllers.OPEN_MM)
    hand.along([(position - controllers.STAND_OFF * turn[:, 2], turn), (position, turn)], controllers.FAST)
    reading = session.call("set_gripper", {"opening_mm": 0.0, "force_n": force})
    left, right = (session.sim.data.geom_xpos[pad] for pad in session.sim.state.robot._pads)
    true_gap = float(np.linalg.norm(left - right)) * 1000.0 - 8.0
    assert reading["object_detected"] and abs(reading["opening_mm"] - true_gap) < 1.0
    assert true_gap == pytest.approx(L.GRIP[2] * 1000.0, abs=1.0)


def test_reference_drops_a_basket_and_the_run_replays(tmp_path):
    out = tmp_path / "run"
    argv = ["--task", DROP, "--interface", "agent", "--controller", "reference", "--episodes", "1", "--out", str(out)]
    report = run_module.run(run_module.parser().parse_args(argv))
    assert report["episodes"][0]["success"]
    assert verify(report["episodes"][0], replay_episode(out, report, 0, PUBLIC_MASTER)) == []


@pytest.mark.slow
@pytest.mark.parametrize("task", [ONE, TWO])
def test_reference_cooks_serves_and_hangs_the_baskets_back(task):
    session = AgentSession(task, SEED, "vision")
    controllers.CONTROLLERS["reference"](session)
    result = session.result()
    assert result["success"], result["diagnosis"]
    assert all(L.DRAIN_S[0] <= entry["drain_s"] for entry in result["metrics"]["baskets"].values())
    assert result["metrics"]["protective_stops"] == 0 and result["metrics"]["timer_presses"] == {L.LEFT: 0, L.RIGHT: 0}


def test_nothing_the_model_is_given_holds_a_position_of_anything_at_the_station():
    family = families.FAMILIES["fry"]
    texts = {mode.name: family.cell.policy_prompt[mode.name] for mode in modes.MODES}
    assert len(texts) == 3
    for text in texts.values():
        assert L.WORKPLACE in text
        assert not re.search(
            r"(basket|handle|grip|rail|button|pan|LEFT|RIGHT)[^.]{0,60} (is|are|stands?|hangs?) at \(?-?\d", text
        )
    for value in (L.HANGER_X, L.HANG_X, L.SEAT_X, L.SEAT_Y, L.RAIL_Z, L.BUTTON_Y, *L.PAN_X, *L.PAN_Y[0], *L.PAN_Y[1]):
        assert not re.search(rf"(?<![\d.]){re.escape(f'{abs(value):g}')}(?![\d])", L.WORKPLACE), value
    session = AgentSession(TWO, 7, "vision")
    seen = {}
    calls = [("get_state", {}), ("set_gripper", {"opening_mm": 30.0, "force_n": 40.0}), ("wait", {"seconds": 0.2})]
    calls += [("move_pose", {"position": [0.45, 0.0, 0.45], "rotation_vector": DOWN, "path": "linear", "speed": 0.3})]
    for name, args in calls:
        seen[name] = session.call(name, args)
    other = next(AgentSession(TWO, seed, "vision") for seed in range(8, 30) if tasks.sample(TWO, seed).extra.pans[0].product != session.sim.scene.extra.pans[0].product)  # fmt: skip
    for name, args in calls:
        result = other.call(name, args)
        assert set(result) == set(seen[name]) and "instruction" not in result
    assert set(seen["get_state"]) <= {"status", "time_s", "joints", "joint_velocities", "tcp", "gripper", "wrench", "protective_stop", "calls_used", "calls_allowed", "episode_over"}  # fmt: skip
    assert np.allclose(seen["move_pose"]["tcp"]["position"], [0.45, 0.0, 0.45], atol=0.003)
