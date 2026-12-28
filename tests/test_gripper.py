"""G1 gripper: the pads stay parallel, outside force does not move the finger drive, the opening is read from the
drive, and an object is one the drive stalled on."""

import numpy as np
import pytest

from ternfield.agent import AgentSession
from ternfield.compare import compare
from ternfield.cells import mill_layout as C
from ternfield.families.shop import controllers
from ternfield.families.shop import layout as L
from ternfield.general import model, robot
from ternfield.perturb import Perturbation
from ternfield.record import make_contract
from ternfield.seeds import PUBLIC_MASTER

SEED = 31
DOWN = [float(v) for v in robot.rotation_vector(controllers.DOWN)]
FRONT = [float(v) for v in robot.rotation_vector(controllers.FRONT)]
PARALLEL_DEG = 0.5


def gripper(session: AgentSession) -> dict:
    return session.call("get_state", {})["gripper"]


def pad_tilt_deg(session: AgentSession) -> float:
    """The larger angle between a pad and the hand's axis."""
    data = session.sim.data
    axis = data.body(model.HAND).xmat.reshape(3, 3)[:, 2]
    pads = (data.body(f"{model.GRIPPER_PREFIX}{side}_pad").xmat.reshape(3, 3)[:, 2] for side in model.FINGER_SIDES)
    return max(float(np.degrees(np.arccos(min(1.0, axis @ pad)))) for pad in pads)


def pads_apart_mm(session: AgentSession) -> float:
    left, right = (session.sim.data.geom_xpos[pad] for pad in session.sim.state.robot._pads)
    return float(np.linalg.norm(left - right)) * 1000.0 - 8.0


def pads_touch(session: AgentSession, body: str) -> bool:
    m, data = session.sim.model, session.sim.data
    pads = {m.geom(model.GRIPPER_PREFIX + name).id for side in model.PADS for name in side}
    other = m.body(body).id
    return any(
        {contact.geom1, contact.geom2} & pads and other in (m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2])
        for contact in data.contact[: data.ncon]
    )


def move(session: AgentSession, position, rotation_vector, speed: float) -> str:
    pose = {"position": [float(v) for v in position], "rotation_vector": rotation_vector}
    return session.call("move_pose", {**pose, "path": "linear", "speed": speed})["status"]


def test_a_part_pressed_on_a_surface_is_let_go_when_the_fingers_open():
    """A model's own way of setting a part down: lower it until the move is blocked, then open a little."""
    session = AgentSession("shop_unload", SEED, "vision")
    place = session.scene.extra
    controllers.Operator(session, 0.0).take("part")
    x, y = next(pocket for k, pocket in enumerate(place.finished_tray.pockets()) if k not in place.taken)
    turn = [float(v) for v in robot.rotation_vector(controllers._turned(place.finished_tray.yaw))]
    top = np.array([x, y, C.POCKET_Z + C.BILLET[2]]) - L.BASE
    move(session, top + [0.0, 0.0, 0.1], turn, 0.5)
    assert move(session, top - [0.0, 0.0, controllers.GRIP_BELOW_TOP + 0.004], turn, 0.1) == "blocked"
    assert gripper(session)["object_detected"] and pads_touch(session, "part")

    opened = session.call("set_gripper", {"opening_mm": 78.0, "force_n": 20.0})
    assert (opened["status"], opened["object_detected"]) == ("ok", False)
    assert opened["opening_mm"] == pytest.approx(78.0, abs=0.4)
    assert pads_apart_mm(session) == pytest.approx(78.0, abs=0.4)
    assert not pads_touch(session, "part") and pad_tilt_deg(session) < PARALLEL_DEG


def test_closed_fingers_pressed_tips_first_with_100_n_stay_parallel_and_read_closed():
    session = AgentSession("shop_unload", SEED, "vision")
    env = session.sim.state.robot
    tips_on_top = session.sim.data.body("part").xpos - env.base + [0.0, 0.0, C.BILLET[2] / 2 + controllers.TIP]
    session.call("set_gripper", {"opening_mm": 0.0})
    drive = float(session.sim.data.actuator_length[env._fingers])
    move(session, tips_on_top + [0.0, 0.0, 0.1], DOWN, 0.5)
    for below in (0.012, 0.016, 0.020, 0.022, 0.024):
        move(session, tips_on_top - [0.0, 0.0, below], DOWN, 0.1)
        if np.linalg.norm(env.tool_load()[0]) >= 100.0:
            break
    assert np.linalg.norm(env.tool_load()[0]) >= 100.0 and not env.protective_stop, "the test's premise"
    assert pad_tilt_deg(session) < PARALLEL_DEG
    assert float(session.sim.data.actuator_length[env._fingers]) == pytest.approx(drive, abs=0.001)
    assert gripper(session) == {"opening_mm": pytest.approx(0.0, abs=0.1), "object_detected": False}


@pytest.mark.parametrize("outward_n", [100.0, -100.0])
def test_force_on_a_pad_from_outside_moves_neither_the_drive_nor_the_reading(outward_n):
    """As when a pad hooks on a button on the way back, or is pushed against something beside it."""
    session = AgentSession("shop_press_start", SEED, "vision")
    env, data = session.sim.state.robot, session.sim.data
    session.call("set_gripper", {"opening_mm": 40.0})
    drive = float(data.actuator_length[env._fingers])
    left, right = (data.geom_xpos[pad] for pad in env._pads)
    data.xfrc_applied[data.body("g_right_pad").id, :3] = outward_n * (right - left) / np.linalg.norm(right - left)
    session.call("wait", {"seconds": 1.0})
    assert float(data.actuator_length[env._fingers]) == pytest.approx(drive, abs=0.001)
    assert pads_apart_mm(session) == pytest.approx(40.0, abs=0.2) and pad_tilt_deg(session) < PARALLEL_DEG
    assert gripper(session) == {"opening_mm": pytest.approx(40.0, abs=0.1), "object_detected": False}


@pytest.mark.parametrize("force_n, held", [(20.0, False), (235.0, True)])
def test_a_part_pulled_along_the_fingers_with_150_n_slips_out_of_a_light_grip_and_stays_in_a_hard_one(force_n, held):
    session = AgentSession("shop_unload", SEED, "vision")
    controllers.Operator(session, 0.0).take("part")
    session.call("set_gripper", {"opening_mm": controllers.GRIP_MM, "force_n": force_n})
    session.sim.data.xfrc_applied[session.sim.data.body("part").id, 2] = -150.0
    session.call("wait", {"seconds": 1.0})
    assert pads_touch(session, "part") is held and gripper(session)["object_detected"] is held


def test_a_held_part_reads_its_width_until_it_is_pulled_out_of_the_closed_fingers():
    session = AgentSession("shop_unload", SEED, "vision")
    controllers.Operator(session, 0.0).take("part")
    held = gripper(session)
    assert held == {"opening_mm": pytest.approx(C.BILLET[0] * 1000.0, abs=1.5), "object_detected": True}

    session.sim.data.joint("part_joint").qpos[:3] += [0.0, 0.5, 0.0]
    session.call("wait", {"seconds": 1.0})
    assert gripper(session) == {"opening_mm": pytest.approx(controllers.GRIP_MM, abs=0.5), "object_detected": False}


def test_a_gripped_door_handle_reads_its_thickness():
    session = AgentSession("shop_open_door", SEED, "vision")
    operator = controllers.Operator(session, 0.0)
    handle = operator.place_of("geom", "door_handle")
    operator.grip(robot.STROKE_MM)
    operator.move(handle - [controllers.STAND_OFF, 0.0, 0.0], controllers.FRONT, "linear", controllers.FAST)
    operator.move(handle, controllers.FRONT, "linear", controllers.STEADY)
    session.call("set_gripper", {"opening_mm": 0.0, "force_n": 60.0})
    assert gripper(session) == {"opening_mm": pytest.approx(19.9, abs=1.5), "object_detected": True}


@pytest.mark.parametrize("past_the_tcp", [-0.013, 0.013])
def test_a_20_mm_bar_gripped_near_the_tips_or_near_the_inner_end_of_the_pads_reads_its_thickness(past_the_tcp):
    session = AgentSession("shop_open_door", SEED, "vision")
    operator = controllers.Operator(session, 0.0)
    handle = operator.place_of("geom", "door_handle")
    operator.grip(robot.STROKE_MM)
    move(session, handle - [controllers.STAND_OFF, 0.0, 0.0], FRONT, controllers.FAST)
    move(session, handle + [past_the_tcp, 0.0, 0.0], FRONT, controllers.STEADY)
    session.call("set_gripper", {"opening_mm": 0.0, "force_n": 60.0})
    assert gripper(session) == {"opening_mm": pytest.approx(19.9, abs=0.4), "object_detected": True}
    assert pads_apart_mm(session) == pytest.approx(19.9, abs=0.4) and pad_tilt_deg(session) < PARALLEL_DEG


def test_shop_runs_carry_the_task_version_and_are_not_compared_with_runs_of_the_first():
    args = ("agent", "vision", "reference", Perturbation(), "public", PUBLIC_MASTER, 1)
    contract = make_contract("shop_unload", *args)
    assert contract["task_version"] == 10
    first = {key: value for key, value in contract.items() if key != "task_version"}
    with pytest.raises(SystemExit, match="task_version"):
        compare({"contract": first, "episodes": []}, {"contract": contract, "episodes": []})


def test_a_close_cut_short_by_a_protective_stop_holds_where_it_is_and_reports_no_object():
    session = AgentSession("shop_press_start", SEED, "vision")
    env, periods = session.sim.state.robot, iter(range(100))

    def advance(targets) -> bool:
        session.sim.step(targets)
        if next(periods) == 9:
            env.stop("a stop made by the test")
        return False

    env.advance = advance
    assert env.set_gripper(0.0, 100.0) == "protective_stop"
    session.call("reset_protective_stop", {})
    state = gripper(session)
    assert 20.0 < state["opening_mm"] < 80.0 and state["object_detected"] is False
    assert env.commanded_mm == pytest.approx(state["opening_mm"], abs=0.5)


def test_fingers_opened_inside_an_empty_tray_pocket_stall_on_its_walls_and_report_an_object():
    """The stall is told the same way opening as closing: the drive stood short of the commanded opening."""
    session = AgentSession("shop_unload", SEED, "vision")
    place = session.scene.extra
    x, y = next(pocket for k, pocket in enumerate(place.finished_tray.pockets()) if k not in place.taken)
    turn = [float(v) for v in robot.rotation_vector(controllers._turned(place.finished_tray.yaw))]
    floor = np.array([x, y, C.POCKET_Z]) - L.BASE
    assert session.call("set_gripper", {"opening_mm": 40.0})["object_detected"] is False
    move(session, floor + [0.0, 0.0, 0.1], turn, 0.5)
    assert move(session, floor + [0.0, 0.0, 0.004], turn, 0.1) == "blocked"
    assert gripper(session)["object_detected"] is False

    opened = session.call("set_gripper", {"opening_mm": 85.0, "force_n": 40.0})
    assert opened["status"] == "ok" and opened["object_detected"] is True
    assert 60.0 < opened["opening_mm"] < 80.0
    assert pads_touch(session, "finished_tray")

    closed = session.call("set_gripper", {"opening_mm": 40.0})
    assert (closed["status"], closed["object_detected"]) == ("ok", False)
    assert closed["opening_mm"] == pytest.approx(40.0, abs=0.5)
