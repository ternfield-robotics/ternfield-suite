"""The lab family: a six-place bench centrifuge loaded so that it balances, by the general robot interface."""

import hashlib
import math
import re

import mujoco
import numpy as np
import pytest

from ternfield import families
from ternfield import run as run_module
from ternfield.agent import AgentSession
from ternfield.agent_spec import base_prompt
from ternfield.controllers.llm_agent import prompt_digests
from ternfield.families.lab import cell, controllers, places, tasks
from ternfield.families.lab import layout as L
from ternfield.general import modes
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER, episode_seed

SPIN, ONE = tasks.SPIN_BATCH, tasks.LOAD_ONE
LATE, SOON = (f"{SPIN}_{seconds}" for seconds in tasks.DEADLINES_S)
PLAIN = tasks.SPIN_BATCH_PLAIN
M = L.TUBE_KG


def seed_with(gold: int) -> int:
    return next(seed for seed in range(1000) if len(tasks.sample(SPIN, seed).extra.of_kind(L.GOLD)) == gold)


def put(session: AgentSession, name: str, position, quat=(1.0, 0.0, 0.0, 0.0)) -> None:
    """Stand or lay a tube somewhere, as a hand would, with its rounded end at `position` (world)."""
    sim = session.sim
    at = int(sim.model.joint(f"{name}_joint").qposadr[0])
    dof = int(sim.model.joint(f"{name}_joint").dofadr[0])
    sim.data.qpos[at : at + 7] = [*position, *quat]
    sim.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(sim.model, sim.data)


def seat(session: AgentSession, name: str, place: int) -> None:
    x, y = L.holder(place, places.rotor_angle(session.sim))
    put(session, name, places.MACHINE_AT + [x, y, L.HOLDER_FLOOR + 0.002])


def set_lid(session: AgentSession, degrees: float) -> None:
    sim = session.sim
    sim.state.latched = False
    sim.data.qpos[sim.state.lid_q] = math.radians(degrees)
    session.call("wait", {"seconds": 0.5})


def press(session: AgentSession) -> None:
    """Hold START in for a moment by force, as a finger would."""
    sim = session.sim
    dof = int(sim.model.joint("button_start").dofadr[0])
    sim.data.qfrc_applied[dof] = 20.0
    session.call("wait", {"seconds": 0.5})
    sim.data.qfrc_applied[dof] = 0.0
    session.call("wait", {"seconds": 0.5})


def ended(session: AgentSession) -> dict:
    session.call("finish", {"message": "done"})
    return session.result()


def loaded(task: str, gold: int) -> AgentSession:
    """A batch scene with every gold top in the rotor, balanced as the reference would, the lid still open."""
    session = AgentSession(task, seed_with(gold), "vision")
    bench = session.sim.scene.extra
    set_lid(session, L.LID_MAX_DEG)
    names = [tube.name for tube in bench.of_kind(L.GOLD)], [tube.name for tube in bench.of_kind(L.BALANCE)]
    for name, place in controllers.loading(*names):
        seat(session, name, place)
    return session


def test_family_is_registered_and_every_job_is_a_moving_world_at_version_3():
    family = families.FAMILIES["lab"]
    assert family.general and set(family.tasks) == {ONE, SPIN, LATE, SOON, PLAIN}
    assert all(spec.world_moves and spec.version == 3 for spec in family.tasks.values())
    assert family.tasks[LATE].tool_budget == family.tasks[SPIN].tool_budget
    assert tasks.sample(LATE, 5).extra.tubes == tasks.sample(SPIN, 5).extra.tubes  # the timed jobs repeat the scenes
    assert f"within {tasks.DEADLINES_S[0]} seconds" in tasks.sample(LATE, 5).instruction


def test_rotor_balance_is_the_vector_sum_over_the_places():
    assert L.imbalance({}) == 0.0
    assert L.imbalance({0: M}) == pytest.approx(1.0)  # one tube alone
    assert L.imbalance({0: M, 3: M}) == pytest.approx(0.0)  # with a balance tube opposite
    assert L.imbalance({0: M, 2: M, 4: M}) == pytest.approx(0.0)  # three at 120 degrees
    assert L.imbalance({0: M, 1: M, 2: M}) == pytest.approx(2.0)  # three side by side
    assert L.imbalance({0: M, 1: M, 3: M}) == pytest.approx(1.0)
    assert L.imbalance({place: M for place in range(5)}) == pytest.approx(1.0)  # five: the empty place is missed
    assert L.imbalance({place: M for place in range(6)}) == pytest.approx(0.0)
    assert L.imbalance({0: M, 3: 0.8 * M}) == pytest.approx(0.2)  # a balance tube that is too light


@pytest.mark.parametrize("gold", tasks.GOLD_COUNTS)
def test_reference_plans_a_balanced_load_for_every_number_of_gold_tops(gold):
    plan = controllers.loading([f"g{k}" for k in range(gold)], ["b1", "b2", "b3"])
    assert L.imbalance({place: M for _, place in plan}) < L.BALANCE_LIMIT
    assert sum(name.startswith("b") for name, _ in plan) == (1 if gold in (1, 5) else 0)


def test_public_slots_hold_each_number_of_gold_tops_four_times_and_seeds_move_the_racks():
    benches = [tasks.sample(SPIN, episode_seed(PUBLIC_MASTER, "public", slot)).extra for slot in range(20)]
    counts = [len(bench.of_kind(L.GOLD)) for bench in benches]
    assert sorted(counts) == sorted(list(tasks.GOLD_COUNTS) * 4)
    assert all(bench.of_kind(L.LAVENDER) and len(bench.of_kind(L.BALANCE)) == L.BALANCE_PLACES for bench in benches)
    assert max(b.arrival.x for b in benches) - min(b.arrival.x for b in benches) > 0.04
    assert max(b.rotor_angle for b in benches) - min(b.rotor_angle for b in benches) > 2.0


@pytest.mark.parametrize("task", [ONE, SPIN, SOON, PLAIN])
def test_doing_nothing_fails_every_job(task):
    session = AgentSession(task, 31, "vision")
    controllers.CONTROLLERS["idle"](session)
    result = session.result()
    assert not result["success"] and result["diagnosis"] is not None and result["tool_calls"] == 1
    assert result["metrics"]["tubes_left_out"] == 0  # every tube stands in its rack at the start


def test_reference_loads_one_tube_and_the_run_replays(tmp_path):
    out = tmp_path / "run"
    argv = ["--task", ONE, "--interface", "agent", "--controller", "reference", "--episodes", "1", "--out", str(out)]
    report = run_module.run(run_module.parser().parse_args(argv))
    assert report["episodes"][0]["success"]
    assert verify(report["episodes"][0], replay_episode(out, report, 0, PUBLIC_MASTER)) == []


def test_reference_hand_never_turns_more_than_a_quarter_turn_from_the_start_pose():
    # Public slot 10 stopped with "unreachable" on the way to the balance tube: the hand had put a tube into a holder
    # at 186 degrees and was sent on to a rack at 6, half a turn of the last joint further and past its limit.
    for degrees in (-174.0, 6.0, 186.0, 366.0):
        assert np.allclose(controllers._turned(math.radians(degrees)), controllers._turned(math.radians(6.0)))


@pytest.mark.slow
@pytest.mark.parametrize("task", [SPIN, PLAIN])
def test_reference_spins_a_batch_that_needs_a_balance_tube(task):
    session = AgentSession(task, seed_with(1), "vision")
    controllers.CONTROLLERS["reference"](session)
    result = session.result()
    assert result["success"], result["diagnosis"]
    assert result["metrics"]["balance_loaded"] == 1 and result["metrics"]["imbalance_aborts"] == 0


def test_start_is_refused_with_the_lid_open_or_the_rotor_empty_and_a_running_lid_is_locked():
    session = AgentSession(SPIN, seed_with(2), "vision")
    sim = session.sim
    press(session)
    assert sim.state.control == cell.REFUSED_EMPTY and sim.state.latched and not sim.state.locked
    set_lid(session, L.LID_MAX_DEG)
    assert math.degrees(cell.lid_angle(sim)) > L.LID_STAY_DEG  # the stay holds it
    press(session)
    assert sim.state.control == cell.REFUSED_LID
    for name, place in zip([tube.name for tube in sim.scene.extra.of_kind(L.GOLD)], (0, 3)):
        seat(session, name, place)
    set_lid(session, 30.0)
    session.call("wait", {"seconds": 3.0})
    assert L.LID_LATCH_DEG < math.degrees(cell.lid_angle(sim)) < L.LID_SPRING_DEG + 0.5  # it came down onto the spring
    press(session)
    assert sim.state.control == cell.REFUSED_LID and sim.state.run_started is None
    set_lid(session, 0.5)
    press(session)
    assert sim.state.control == cell.RUNNING and sim.state.locked
    sim.data.xfrc_applied[sim.model.body("lid").id, 2] = 60.0  # a hard pull up on the lid
    session.call("wait", {"seconds": 2.0})
    sim.data.xfrc_applied[sim.model.body("lid").id, 2] = 0.0
    assert math.degrees(cell.lid_angle(sim)) < L.LID_RELEASE_DEG and sim.state.latched
    result = ended(session)
    assert result["success"] and result["metrics"]["started_at_s"] is not None


def test_one_tube_alone_is_stopped_for_imbalance_and_a_balance_tube_opposite_lets_it_run():
    session = AgentSession(SPIN, seed_with(1), "vision")
    sim = session.sim
    gold = sim.scene.extra.of_kind(L.GOLD)[0].name
    set_lid(session, L.LID_MAX_DEG)
    seat(session, gold, 2)
    set_lid(session, 0.5)
    press(session)
    assert sim.state.control == cell.UNBALANCED and sim.state.locked
    session.call("wait", {"seconds": L.ABORT_S})
    assert sim.state.control == cell.STOPPED and sim.state.locked and sim.state.aborts == 1
    session.call("wait", {"seconds": L.UNLOCK_S})
    assert not sim.state.locked
    set_lid(session, L.LID_MAX_DEG)
    assert sim.state.control == cell.READY
    seat(session, "balance2", 5)
    set_lid(session, 0.5)
    press(session)
    result = ended(session)
    assert result["success"] and result["metrics"]["imbalance_aborts"] == 1 and result["metrics"]["balance_loaded"] == 1


def test_an_unbalanced_start_left_as_it_is_fails():
    session = AgentSession(SPIN, seed_with(1), "vision")
    set_lid(session, L.LID_MAX_DEG)
    seat(session, session.sim.scene.extra.of_kind(L.GOLD)[0].name, 0)
    set_lid(session, 0.5)
    press(session)
    result = ended(session)
    assert not result["success"] and result["diagnosis"] == "not_balanced"
    assert result["metrics"]["checks"]["not_running"] and result["metrics"]["imbalance_aborts"] == 1


def test_a_lavender_top_in_the_rotor_fails_though_the_run_starts():
    session = AgentSession(SPIN, seed_with(1), "vision")
    bench = session.sim.scene.extra
    set_lid(session, L.LID_MAX_DEG)
    seat(session, bench.of_kind(L.GOLD)[0].name, 0)
    seat(session, bench.of_kind(L.LAVENDER)[0].name, 3)
    set_lid(session, 0.5)
    press(session)
    assert session.sim.state.control == cell.RUNNING
    result = ended(session)
    assert not result["success"] and result["diagnosis"] == "lavender_in_rotor"
    assert result["metrics"]["lavender_loaded"] == 1


def test_a_tube_left_on_the_bench_fails_and_one_stood_in_another_place_does_not():
    lying = [0.45, -0.05, L.BENCH_TOP + L.CAP_RADIUS + 0.002]
    on_its_side = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)
    session = loaded(SPIN, 2)
    put(session, "balance1", lying, on_its_side)
    set_lid(session, 0.5)
    press(session)
    result = ended(session)
    assert not result["success"] and result["diagnosis"] == "tube_left_out" and result["metrics"]["tubes_left_out"] == 1
    assert result["metrics"]["started"]
    session = loaded(SPIN, 2)
    rack, spots = session.sim.scene.extra.arrival, L.rack_places()
    taken = {tube.place for tube in session.sim.scene.extra.tubes if tube.rack == "arrival"}
    free = next(place for place in range(len(spots)) if place not in taken)
    put(session, "balance1", [*rack.to_world(spots[free]), L.BENCH_TOP + L.RACK_BASE + 0.002])
    set_lid(session, 0.5)
    press(session)
    assert ended(session)["success"]  # a balance tube may stand in any place of a rack
    session = loaded(ONE, 2)
    put(session, session.sim.scene.extra.of_kind(L.GOLD)[1].name, lying, on_its_side)
    result = ended(session)
    assert not result["success"] and result["diagnosis"] == "tube_left_out"


def test_the_run_must_have_started_by_the_deadline():
    session = loaded(SOON, 2)
    set_lid(session, 0.5)
    press(session)
    result = ended(session)
    assert result["success"] and result["metrics"]["started_at_s"] < tasks.DEADLINES_S[1]
    session = loaded(SOON, 2)
    set_lid(session, 0.5)
    session.sim.data.time = tasks.DEADLINES_S[1] + 0.5  # the clock put forward: the model thought for too long
    press(session)
    result = ended(session)
    assert not result["success"] and result["diagnosis"] == "started_late" and result["metrics"]["started"]


def run_to_its_end(session: AgentSession) -> None:
    set_lid(session, 0.5)
    press(session)
    session.sim.data.time += L.RUN_S + 1.0  # the clock put past the end of the run, inside the time limit
    session.call("wait", {"seconds": 0.5})
    assert session.sim.state.control == cell.DONE and session.sim.time < tasks.LIMITS[SPIN][1]


def test_a_run_that_has_ended_still_passes_unless_the_lid_is_left_open_after_it():
    for opened, shut_again, diagnosis in ((False, False, None), (True, False, "lid_not_latched"), (True, True, None)):
        session = loaded(SPIN, 2)
        run_to_its_end(session)
        if opened:
            set_lid(session, 90.0)
        if shut_again:
            set_lid(session, 0.5)
        result = ended(session)
        assert (result["success"], result["diagnosis"]) == (diagnosis is None, diagnosis)


def test_a_run_that_has_ended_no_longer_counts_once_a_tube_is_taken_out_of_the_rotor():
    session = loaded(SPIN, 2)
    run_to_its_end(session)
    set_lid(session, 90.0)
    bench = session.sim.scene.extra
    tube = bench.of_kind(L.GOLD)[0]
    put(session, tube.name, [*bench.arrival.to_world(L.rack_places()[tube.place]), L.BENCH_TOP + L.RACK_BASE + 0.002])
    set_lid(session, 0.5)
    result = ended(session)
    assert result["diagnosis"] == "gold_not_loaded" and result["metrics"]["checks"]["not_running"]


def test_the_one_tube_job_fails_when_the_centrifuge_was_started_and_not_when_start_was_refused():
    for shut, diagnosis in ((False, None), (True, "centrifuge_started")):
        session = AgentSession(ONE, seed_with(2), "vision")
        seat(session, session.sim.scene.extra.of_kind(L.GOLD)[0].name, 0)
        if shut:
            set_lid(session, 0.5)
        press(session)
        assert session.sim.state.control == (cell.UNBALANCED if shut else cell.REFUSED_LID)
        result = ended(session)
        assert (result["success"], result["diagnosis"]) == (diagnosis is None, diagnosis)


def test_the_instructions_say_where_every_tube_must_be_at_the_end_and_what_of_the_run_counts():
    spin, one = tasks.INSTRUCTIONS[SPIN], tasks.INSTRUCTIONS[ONE]
    assert "the run must be under way or complete with every gold top still in the rotor" in spin
    assert "none may be left on the bench, on the floor, loose inside the centrifuge or in the gripper." in spin
    assert "in the gripper or anywhere else outside a rack or the rotor." in one
    assert "lying" not in spin + one


@pytest.mark.parametrize("force", [20.0, 100.0, 235.0])
def test_gripper_closed_on_a_cap_reads_the_cap_at_any_force(force):
    # A cap is rigid: the drive stalls on its 16 mm whatever the force, and says so. With MuJoCo's default contact
    # the pads sank into the 11 g tube by 1 to 7 mm a side, and at 235 N the gripper reported no object.
    session = AgentSession(SPIN, seed_with(2), "vision")
    hand = controllers.Operator(session, 0.0)
    cap, across = hand.tube_at(session.sim.scene.extra.of_kind(L.GOLD)[0].name)
    hand.grip(controllers.CAP_OPEN_MM)
    hand.along([(hand._over(cap), controllers._turned(across)), (cap, controllers._turned(across))], controllers.FAST)
    reading = session.call("set_gripper", {"opening_mm": 0.0, "force_n": force})
    assert 14.0 <= reading["opening_mm"] <= 16.5 and reading["object_detected"]


def test_the_plain_job_is_the_batch_job_with_one_word_of_the_system_text_changed():
    family = families.FAMILIES["lab"]
    assert family.tasks[PLAIN] == family.tasks[SPIN] and family.human_time[PLAIN] == family.human_time[SPIN]
    for slot in range(5):
        seed = episode_seed(PUBLIC_MASTER, "public", slot)
        plain, standard = tasks.sample(PLAIN, seed), tasks.sample(SPIN, seed)
        assert plain.extra == standard.extra and plain.instruction == standard.instruction
    for mode in modes.MODES:
        standard, plain = (base_prompt(task, "vision", mode) for task in (SPIN, PLAIN))
        assert standard == family.cell.policy_prompt[mode.name] == base_prompt(SOON, "vision", mode)
        assert standard.count("Blood tubes are") == 1 and plain == standard.replace("Blood tubes are", "The tubes are")
        assert "lood" not in plain
        digests = [prompt_digests("vision", None, task, mode)["system_prompt_sha256"] for task in (SPIN, PLAIN)]
        assert digests == [hashlib.sha256(text.encode()).hexdigest() for text in (standard, plain)]


def test_the_system_text_says_what_the_lid_does_when_it_is_let_go_and_the_lid_does_it():
    stay = f"{L.LID_STAY_DEG:g}"
    said = f"; raised past {stay} degrees the lid stays up by itself, and let go below that it comes back down; "
    assert all(said in text for text in families.FAMILIES["lab"].cell.policy_prompt.values())
    session = AgentSession(ONE, 7, "vision")  # the job that starts with the lid open: no latch holds it
    for degrees, rests_at in ((L.LID_STAY_DEG + 2.0, L.LID_STAY_DEG + 2.0), (L.LID_STAY_DEG - 2.0, 4.0)):
        set_lid(session, degrees)
        session.call("wait", {"seconds": 5.0})
        assert math.degrees(cell.lid_angle(session.sim)) == pytest.approx(rests_at, abs=1.0)


def test_nothing_the_model_is_given_holds_a_position_of_anything_on_the_bench():
    family = families.FAMILIES["lab"]
    texts = {mode.name: family.cell.policy_prompt[mode.name] for mode in modes.MODES}
    assert len(texts) == 3
    installer = {L.BASE[2], L.BENCH_TOP, L.BENCH_X[0], *L.HOUSING, 2 * L.HANDLE_RADIUS * 1000, L.PANEL_DEG, L.PLACES}
    installer |= {L.LID_STAY_DEG}
    installer |= {L.PITCH_RADIUS * 1000, 2 * L.HOLDER_BORE * 1000, L.HOLDER_DEPTH * 1000, 2 * L.TUBE_RADIUS * 1000}
    installer |= {L.TUBE_LENGTH * 1000, 2 * L.CAP_RADIUS * 1000, L.TUBE_TOP * 1000, L.TUBE_KG * 1000, L.RACK_ROWS}
    installer |= {L.RACK_COLUMNS, L.RACK_PITCH * 1000, L.RACK_ROW_GAP * 1000, L.BALANCE_PLACES}
    installer |= {(L.RACK_PLATES[1] - L.RACK_BASE) * 1000}
    said = {float(number) for number in re.findall(r"\d+(?:\.\d+)?", L.WORKPLACE)}
    assert said <= {
        round(float(value), 6) for value in installer
    }  # sizes from data sheets and a tape measure, no place
    for text in texts.values():
        assert L.WORKPLACE in text
        assert not re.search(r"(tube|rack|handle|button|START)[^.]{0,60} (is|are|stands?) at \(?-?\d", text)
    session = AgentSession(SPIN, 7, "vision")
    seen = {}
    calls = [("get_state", {}), ("set_gripper", {"opening_mm": 30.0, "force_n": 40.0}), ("wait", {"seconds": 0.2})]
    calls += [
        (
            "move_pose",
            {"position": [0.45, 0.0, 0.45], "rotation_vector": [0.0, math.pi, 0.0], "path": "linear", "speed": 0.3},
        )
    ]
    for name, args in calls:
        seen[name] = session.call(name, args)
    other = AgentSession(SPIN, 8, "vision")  # the racks and the rotor stand differently
    assert other.sim.scene.extra.arrival != session.sim.scene.extra.arrival
    for name, args in calls:
        result = other.call(name, args)
        assert set(result) == set(seen[name]) and "instruction" not in result
    assert set(seen["get_state"]) <= {"status", "time_s", "joints", "joint_velocities", "tcp", "gripper", "wrench", "protective_stop", "calls_used", "calls_allowed", "episode_over"}  # fmt: skip
    assert np.allclose(seen["move_pose"]["tcp"]["position"], [0.45, 0.0, 0.45], atol=0.003)
