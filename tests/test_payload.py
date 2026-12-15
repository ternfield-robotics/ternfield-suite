"""G1 payload compensation: the arm holds its place under the weight of what it carries, up to its rated payload,
and still feels what is in its way. Before it a UR10e that carried 1.7 kg at arm's length came to rest 3 to 4 mrad
low at the shoulder and reported `blocked` with nothing in its way."""

import numpy as np
import pytest

from ternfield import families
from ternfield.agent import AgentSession
from ternfield.cells import mill_layout as C
from ternfield.families.shop import controllers
from ternfield.families.shop import layout as L
from ternfield.general import robot
from ternfield.general.env import ARRIVED

SEED = 31
G = 9.81
DOWN = [float(v) for v in robot.rotation_vector(controllers.DOWN)]
FAR = np.array([1.1, 0.0, 0.5])  # base frame: 1.1 m out, clear of everything in the shop
SNAG_N_PER_M = 20000.0  # what a held thing caught under an edge pulls back with as the hand rises
# Measured before the compensation with the 1 kg billet held, the same after it (see the tests):
PRESS_BLOCKED_M, PRESS_STOP_M = 0.004, 0.040  # the billet sent this far into the bottom of a tray pocket
SNAG_BLOCKED_M, SNAG_STOP_M = 0.008, 0.070  # the hand sent this far up with the billet caught


def carrying(kg: float) -> AgentSession:
    """The shop's arm in front of itself with a billet in its hand that weighs `kg`."""
    session = AgentSession("shop_unload", SEED, "vision")
    controllers.Operator(session, 0.0).take("part")
    session.call("set_gripper", {"opening_mm": controllers.GRIP_MM, "force_n": robot.FORCE_N[1]})
    part = session.sim.model.body("part")
    session.sim.data.xfrc_applied[part.id, 2] = -(kg - float(part.subtreemass[0])) * G
    return session


def move(session: AgentSession, position, speed: float, rotation_vector=DOWN) -> dict:
    pose = {"position": [float(v) for v in position], "rotation_vector": rotation_vector}
    return session.call("move_pose", {**pose, "path": "linear", "speed": speed})


def hand(session: AgentSession) -> np.ndarray:
    return session.sim.state.robot.tcp()[0].copy()


def watched(session: AgentSession, each) -> None:
    """Call `each()` after every control period, after the family's own hook."""
    step = session.sim.on_step

    def hook(sim):
        if step is not None:
            step(sim)
        each()

    session.sim.on_step = hook


def peak_force(session: AgentSession) -> list[float]:
    """A list whose one entry follows the largest force on the hand from now on (N)."""
    peak = [0.0]
    env = session.sim.state.robot

    def look():
        peak[0] = max(peak[0], float(np.linalg.norm(env.tool_load()[0])))

    watched(session, look)
    return peak


def pressed(kg: float, depth: float) -> tuple[dict, float]:
    """Lower the held billet `depth` further than the bottom of a tray pocket lets it go."""
    session = carrying(kg)
    place = session.scene.extra
    x, y = next(pocket for k, pocket in enumerate(place.finished_tray.pockets()) if k not in place.taken)
    turn = [float(v) for v in robot.rotation_vector(controllers._turned(place.finished_tray.yaw))]
    top = np.array([x, y, C.POCKET_Z + C.BILLET[2]]) - L.BASE
    move(session, top + [0.0, 0.0, 0.1], 0.5, turn)
    peak = peak_force(session)
    return move(session, top - [0.0, 0.0, controllers.GRIP_BELOW_TOP + depth], 0.1, turn), peak[0]


def snagged(kg: float, rise: float) -> tuple[dict, float]:
    """Send the hand `rise` up from arm's length with the held billet caught from above."""
    session = carrying(kg)
    move(session, FAR, 0.3)
    session.call("wait", {"seconds": 1.0})
    data, part = session.sim.data, session.sim.model.body("part").id
    weight, caught_at = float(data.xfrc_applied[part, 2]), float(data.xpos[part, 2])

    def snag():
        data.xfrc_applied[part, 2] = weight - SNAG_N_PER_M * max(0.0, float(data.xpos[part, 2]) - caught_at)

    watched(session, snag)
    peak = peak_force(session)
    return move(session, FAR + [0.0, 0.0, rise], 0.1), peak[0]


@pytest.mark.parametrize("kg", [1.7, 5.0])
def test_a_load_carried_to_arms_length_arrives_within_a_millimetre_and_stays(kg):
    session = carrying(kg)
    assert move(session, FAR, 0.3)["status"] == "ok"
    arrived = hand(session)
    assert np.linalg.norm(arrived - FAR) < 0.001
    furthest = [0.0]

    def creep():
        furthest[0] = max(furthest[0], float(np.linalg.norm(hand(session) - arrived)))

    watched(session, creep)
    session.call("wait", {"seconds": 10.0})
    assert furthest[0] < 0.0005
    assert session.call("get_state", {})["gripper"]["object_detected"]


@pytest.mark.parametrize("kg", [1.0, 5.0])
def test_a_held_part_pressed_on_a_surface_is_blocked_and_pressed_harder_stops_the_arm_at_the_limit(kg):
    blocked, _ = pressed(kg, PRESS_BLOCKED_M)
    assert blocked["status"] == "blocked"
    stopped, peak = pressed(kg, PRESS_STOP_M)
    assert (stopped["status"], stopped["reason"]) == ("protective_stop", "contact force above the limit")
    assert robot.FORCE_LIMIT < peak < robot.FORCE_LIMIT + 30.0


@pytest.mark.parametrize("kg", [1.0, 5.0])
def test_a_held_part_snagged_from_above_is_blocked_and_pulled_harder_stops_the_arm_at_the_limit(kg):
    blocked, _ = snagged(kg, SNAG_BLOCKED_M)
    assert blocked["status"] == "blocked"
    stopped, peak = snagged(kg, SNAG_STOP_M)
    assert (stopped["status"], stopped["reason"]) == ("protective_stop", "contact force above the limit")
    assert robot.FORCE_LIMIT < peak < robot.FORCE_LIMIT + 30.0


@pytest.mark.parametrize("kg", [1.7, 5.0])
def test_letting_go_of_a_load_moves_the_hand_less_than_two_millimetres(kg):
    session = carrying(kg)
    move(session, FAR, 0.3)
    held = hand(session)
    furthest = [0.0]

    def jump():
        furthest[0] = max(furthest[0], float(np.linalg.norm(hand(session) - held)))

    watched(session, jump)
    session.call("set_gripper", {"opening_mm": robot.STROKE_MM, "force_n": 20.0})
    session.call("wait", {"seconds": 2.0})
    assert furthest[0] < 0.002
    assert np.max(np.abs(session.sim.state.robot.joints() - session.sim.state.robot.planned)) < ARRIVED


def test_an_empty_arm_is_driven_as_before():
    """Nothing held: no torque is added, whatever the arm does or runs into."""
    session = AgentSession("shop_press_start", 7, "vision")
    added = [0.0]
    watched(session, lambda: added.__setitem__(0, max(added[0], float(np.max(np.abs(session.sim.data.qfrc_applied))))))
    move(session, [0.6, 0.3, 0.4], 0.8)
    session.call("move_joints", {"joints": [-0.33, 0.83, 0.22, -1.6, 1.57, 1.97], "speed": 1.0})  # into the floor
    assert added[0] == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("task", ["shop_unload", "lab_load_one", "pick_one", "fridge_place_one"])
def test_one_reference_episode_of_each_family_still_passes(task):
    session = AgentSession(task, SEED, "vision")
    families.of_task(task).controllers["reference"](session)
    assert session.result()["success"]
