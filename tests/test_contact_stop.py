"""The general robot interface after a contact stop: the controller backs the arm off along the way it came, so
that what it ran into no longer presses on it above the limit and the arm can be moved after the reset. In task
version 5 of the shop family a link that came to rest pressed on a fixed thing above the limit stopped every later
move in its first control period."""

import numpy as np

from ternfield.agent import AgentSession
from ternfield.families.shop import layout as L
from ternfield.general import cameras, modes, robot, text
from ternfield.general.env import BACK_OFF_RAD, BACK_OFF_S

TASK = "shop_press_start"
INTO_THE_FLOOR = [-0.33, 0.83, 0.22, -1.6, 1.57, 1.97]  # the arm stretched down beside its pedestal: wrist 2 meets the floor


def stopped_on_the_floor() -> AgentSession:
    session = AgentSession(TASK, 7, "vision")
    hit = session.call("move_joints", {"joints": INTO_THE_FLOOR, "speed": 1.0})
    assert hit["status"] == "protective_stop" and hit["reason"] == "contact force above the limit"
    return session


def test_after_a_contact_stop_the_link_no_longer_presses_above_the_limit():
    session = stopped_on_the_floor()
    env = session.sim.state.robot
    session.call("wait", {"seconds": 1.0})
    assert env.tool_load()[2] < robot.FORCE_LIMIT  # 872 N before the fix
    assert env.protective_stop  # the back-off does not release the stop


def test_after_the_reset_the_arm_can_be_moved_away_from_what_it_ran_into():
    session = stopped_on_the_floor()
    assert session.call("reset_protective_stop", {})["protective_stop"] is False
    away = session.call("move_joints", {"joints": list(L.START_ARM), "speed": 0.5})
    assert away["status"] == "ok"
    assert np.allclose(away["joints"], L.START_ARM, atol=0.005)


def test_the_back_off_is_short_takes_cell_time_and_is_told_in_the_system_text():
    session = AgentSession(TASK, 7, "vision")
    env = session.sim.state.robot
    furthest = np.zeros(robot.N)
    step = session.sim.on_step

    def follow(sim):
        furthest[:] = np.maximum(furthest, np.abs(env.joints() - L.START_ARM))
        if step is not None:
            step(sim)

    session.sim.on_step = follow
    hit = session.call("move_joints", {"joints": INTO_THE_FLOOR, "speed": 1.0})
    back = furthest - np.abs(np.array(hit["joints"]) - L.START_ARM)
    assert 0.001 < np.max(back) <= BACK_OFF_RAD + 0.01  # it went back, and not far
    assert hit["time_s"] < 3.0
    stated = text.system_text(modes.MANUAL, L.BASE_FRAME, L.CAMERAS, cameras.NAMES)
    assert f"over at most the last {BACK_OFF_S:g} s of that way and no joint further than {BACK_OFF_RAD:g} rad" in stated
