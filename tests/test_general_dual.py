"""The general interface of the two-arm robot on a lift: what the text states is what the simulator does, an arm
that is not commanded holds its place, a protective stop of one arm stops everything, and the three kinds of
policy drive the same robot."""

import math
import re

import mujoco
import numpy as np
import pytest

from ternfield import agent_spec
from ternfield.agent import AgentSession
from ternfield.families.fridge import views
from ternfield.general import dual_env, dual_model, dual_text, modes, robot
from ternfield.general.env import BACK_OFF_RAD, BACK_OFF_S

TASK = "fridge_open_hold"  # the only family on this robot; nothing here touches the cooler
SEED = 77  # ad hoc
SIDES = dual_model.SIDES
HOME = {side: np.array(joints) for side, joints in dual_env.HOME_ARM.items()}


def turned(side: str, joint: int, by: float) -> list[float]:
    goal = HOME[side].copy()
    goal[joint] += by
    return [float(v) for v in goal]


# The left arm swung down and across: its wrist meets the right arm's forearm a quarter of the way there.
INTO_THE_OTHER_ARM = [-1.216, 2.241, 1.246, -0.346, 2.787, -3.142]
INTO_THE_COLUMN = turned("right", 0, 1.6)  # the right arm turned inward about its base: its hand meets the mast


def joints_session() -> AgentSession:
    return AgentSession(TASK, SEED, "vision")


@pytest.fixture(scope="module")
def still():
    """One session for the tests that only read: its robot is never moved through the interface."""
    return AgentSession(TASK, SEED, "vision")


def test_forward_kinematics_from_the_stated_table_and_bases_is_the_simulated_tcp(still):
    sim, env = still.sim, still.sim.state.robot
    stated = dual_text.robot_paragraph(views.ROBOT_FRAME)
    rows = re.findall(r"a (-?[\d.]+), d (-?[\d.]+), alpha (-?[\d.]+) pi", stated)
    arm = dual_model.ARM
    assert [(float(a), float(d), float(alpha) * math.pi) for a, d, alpha in rows] == list(
        zip(arm.a, arm.d, robot.DH_ALPHA)
    )
    address = {name: int(sim.model.joint(sim.model.actuator(name).trnid[0]).qposadr[0]) for name in dual_model.DRIVES}
    before = sim.data.qpos.copy()
    rng = np.random.default_rng(3)
    for _ in range(10):
        lift = float(rng.uniform(0.0, dual_model.LIFT_STROKE))
        sim.data.qpos[address["lift"]] = lift
        angles = {side: rng.uniform(-math.pi, math.pi, robot.N) for side in SIDES}
        for side in SIDES:
            for name, angle in zip(dual_model.ARM_DRIVES, angles[side]):
                sim.data.qpos[address[f"{side}_{name}"]] = angle
        mujoco.mj_forward(sim.model, sim.data)
        for side in SIDES:
            position, vector = env.arms[side].tcp()
            pose = arm.forward(angles[side])
            assert np.linalg.norm(pose[:3, 3] + dual_model.mount(side, lift) - position) < 0.001
            assert np.allclose(robot.rotation_matrix(vector), pose[:3, :3], atol=1e-3)
    sim.data.qpos[:] = before
    mujoco.mj_forward(sim.model, sim.data)


def test_stated_limits_bases_and_lift_are_the_models(still):
    m = still.sim.model
    stated = dual_text.robot_paragraph(views.ROBOT_FRAME)
    limits = [float(v) for v in re.findall(r"-?\d+", stated.split("in degrees: ")[1].split(".")[0])]
    for side in SIDES:
        for name, limit in zip(dual_model.ARM_DRIVES, limits):
            joint = m.joint(m.actuator(f"{side}_{name}").trnid[0])
            assert np.allclose(np.degrees(joint.range), [-limit, limit], atol=0.5)
        mounted = still.sim.data.site_xpos[m.site(f"{side}_mount").id]
        assert np.allclose(mounted, dual_model.mount(side, dual_env.HOME_LIFT), atol=1e-3)
    lift = m.joint(m.actuator("lift").trnid[0])
    assert np.allclose(lift.range, [0.0, dual_model.LIFT_STROKE])
    assert f"from 0 to {dual_model.LIFT_STROKE:g} m, at up to {dual_model.LIFT_SPEED:g} m/s" in stated
    assert "Two Universal Robots UR5e arms" in stated and "Robotiq 2F-85" in stated


def test_system_text_tells_holding_the_stop_of_everything_and_the_back_off():
    stated = dual_text.system_text(modes.MANUAL, views.ROBOT_FRAME, views.FIXED, views.CAMERAS)
    assert "An arm that is not commanded holds its joint angles against what pushes or pulls on it" in stated
    assert "no collision avoidance, not between the two arms either" in stated
    assert f"more than {robot.FORCE_LIMIT:g} N, the other arm and the robot's own column and base included" in stated
    assert "A stop stops both arms and the lift." in stated
    assert (
        f"over at most the last {BACK_OFF_S:g} s of that way and no joint further than {BACK_OFF_RAD:g} rad" in stated
    )
    for camera in ("wrist_left", "wrist_right", "head", "cam_room"):
        assert f"`{camera}`" in stated
    general = " ".join([dual_text.OPENING, dual_text.robot_paragraph(""), dual_text.CONTROLLER, dual_text.SAFETY])
    for word in ("fridge", "cooler", "handle of", "shelf", "crate", "depth"):
        assert word not in general


def test_tool_list_follows_the_mode_and_has_no_task_tools():
    names = {mode: [spec["name"] for spec in agent_spec.tool_specs(TASK, mode)] for mode in modes.MODES}
    calls = ["get_state", "get_image", "move_pose", "move_joints", "set_gripper", "move_lift", "move_all", "reset_protective_stop", "wait"]  # fmt: skip
    assert names[modes.MANUAL] == [*calls, "finish"] and names[modes.FULL] == [*calls, "run_code", "finish"]
    assert names[modes.CODE] == ["run_code", "finish"]
    for spec in agent_spec.tool_specs(TASK, modes.MANUAL):
        if spec["name"] in ("move_pose", "move_joints", "set_gripper"):
            assert spec["parameters"]["required"][0] == "arm" and list(spec["parameters"]["properties"])[0] == "arm"


def test_state_reports_the_lift_and_each_arm_and_nothing_of_the_scene(still):
    state = still.call("get_state", {})
    assert set(state) == {
        "status",
        "lift_m",
        *SIDES,
        "protective_stop",
        "calls_used",
        "calls_allowed",
        "time_s",
    }
    assert state["lift_m"] == pytest.approx(dual_env.HOME_LIFT, abs=0.002)
    for side in SIDES:
        assert set(state[side]) == {"joints", "joint_velocities", "tcp", "gripper", "wrench"}
        assert np.allclose(state[side]["joints"], HOME[side], atol=0.005)
        assert np.linalg.norm(state[side]["wrench"]["force"]) < 10.0


def test_tools_and_code_move_the_robot():
    by_pose = AgentSession(TASK, SEED, "vision", mode=modes.MANUAL)
    tcp = by_pose.call("get_state", {})["right"]["tcp"]
    up = [tcp["position"][0], tcp["position"][1], tcp["position"][2] + 0.05]
    moved = by_pose.call(
        "move_pose", {"arm": "right", "position": up, "rotation_vector": tcp["rotation_vector"], "path": "linear"}
    )
    assert moved["status"] == "ok" and np.allclose(moved["tcp"]["position"], up, atol=0.002)
    assert (
        by_pose.call("move_pose", {"position": up, "rotation_vector": tcp["rotation_vector"], "path": "linear"})[
            "status"
        ]
        == "invalid"
    )
    assert by_pose.call("run_code", {"code": "pass"})["status"] == "invalid"

    by_joints = joints_session()
    goals = {side: turned(side, 5, 0.3) for side in SIDES}
    moved = by_joints.call("move_all", {**goals, "lift_m": 0.45, "speed": 1.0})
    assert moved["status"] == "ok" and moved["lift_m"] == pytest.approx(0.45, abs=0.002)
    for side in SIDES:
        assert np.allclose(moved[side]["joints"], goals[side], atol=0.005)
    assert moved["time_s"] == pytest.approx(0.1 / dual_model.LIFT_SPEED * 1.875, rel=0.35)  # the lift is the slowest

    by_code = AgentSession(TASK, SEED, "vision", mode=modes.CODE)
    ran = by_code.call(
        "run_code", {"code": "r = robot.move_lift(0.2)\nprint(r['status'], robot.get_state()['lift_m'])"}
    )
    by_code.close()
    assert ran["status"] == "ok" and ran["stdout"].split() == ["ok", "0.2"]


def test_lift_goes_where_it_is_sent_at_no_more_than_its_speed_and_refuses_beyond_its_stroke():
    session = joints_session()
    fastest = [0.0]
    session.sim.on_step = lambda sim: fastest.__setitem__(0, max(fastest[0], abs(float(sim.joint_vel()[0]))))
    low = session.call("move_lift", {"height_m": 0.0, "speed": 1.0})
    assert low["status"] == "ok" and low["lift_m"] == pytest.approx(0.0, abs=0.002)
    assert fastest[0] <= dual_model.LIFT_SPEED * 1.05
    assert session.call("move_lift", {"height_m": dual_model.LIFT_STROKE + 0.01})["status"] == "invalid"
    for side in SIDES:  # the arms rode down with the carriage and kept their shape
        assert np.allclose(session.call("get_state", {})[side]["joints"], HOME[side], atol=0.005)


def test_arm_that_is_not_commanded_holds_its_place_under_load_while_the_other_arm_and_the_lift_move():
    session = joints_session()
    sim = session.sim
    furthest = [0.0]

    def follow(sim):
        furthest[0] = max(furthest[0], float(np.max(np.abs(sim.state.robot.arms["right"].joints() - HOME["right"]))))

    sim.on_step = follow
    hand = sim.model.body("right_wrist_3_link").id
    sim.data.xfrc_applied[hand, :3] = [0.0, 20.0, -20.0]  # as a sprung door and a carried carton would load it
    assert (
        session.call("move_joints", {"arm": "left", "joints": turned("left", 0, -0.6), "speed": 1.0})["status"] == "ok"
    )
    assert session.call("move_lift", {"height_m": 0.6, "speed": 1.0})["status"] == "ok"
    session.call("wait", {"seconds": 10.0})
    assert furthest[0] < 0.03  # rad: the drives give a little under 28 N and no more with time
    assert not session.call("get_state", {})["protective_stop"]


def test_arm_run_into_the_other_arm_stops_both_arms_and_the_lift_and_backs_off():
    session = joints_session()
    hit = session.call("move_joints", {"arm": "left", "joints": INTO_THE_OTHER_ARM, "speed": 1.0})
    assert hit["status"] == "protective_stop" and hit["reason"] == "contact force above the limit"
    env = session.sim.state.robot
    assert all(arm.protective_stop for arm in env.arms.values())
    assert (
        session.call("move_joints", {"arm": "right", "joints": turned("right", 5, 0.2)})["status"] == "protective_stop"
    )
    assert session.call("move_lift", {"height_m": 0.5})["status"] == "protective_stop"
    session.call("wait", {"seconds": 1.0})
    for arm in env.arms.values():
        assert arm.tool_load()[2] < robot.FORCE_LIMIT  # backed off: nothing presses above the limit
    assert session.call("reset_protective_stop", {})["protective_stop"] is False
    away = session.call("move_joints", {"arm": "left", "joints": turned("left", 0, 0.0), "speed": 0.5})
    assert away["status"] == "ok" and np.allclose(away["joints"], HOME["left"], atol=0.005)
    assert session.call("move_lift", {"height_m": 0.4})["status"] == "ok"


def test_arm_run_into_the_column_stops_and_can_be_moved_away_after_the_reset():
    session = joints_session()
    hit = session.call("move_joints", {"arm": "right", "joints": INTO_THE_COLUMN, "speed": 1.0})
    assert hit["status"] == "protective_stop" and hit["reason"] == "contact force above the limit"
    assert session.call("get_state", {})["protective_stop"]
    assert session.call("reset_protective_stop", {})["protective_stop"] is False
    away = session.call("move_joints", {"arm": "right", "joints": turned("right", 0, 0.0), "speed": 0.5})
    assert away["status"] == "ok"
