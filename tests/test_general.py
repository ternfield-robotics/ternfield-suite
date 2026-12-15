"""The general robot interface (ternfield/general): every fact its system text states is checked against the
simulator, and its tools are driven through a session in the shop scene."""

import json
import math
import re

import mujoco
import numpy as np
import pytest

from ternfield import agent_spec
from ternfield.agent import AgentSession
from ternfield.families.shop import layout as L
from ternfield.general import cameras, model, modes, robot, text
from ternfield.sim import CONTROL_DT

TASK = "shop_press_start"
DOWN = [0.0, math.pi, 0.0]  # the tool pointing down, as the arm starts
START = [0.45, 0.0, 0.5]


@pytest.fixture
def session():
    return AgentSession(TASK, 7, "vision")


def numbers(fragment: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+\.?\d*", fragment)]


def test_forward_kinematics_from_the_stated_table_is_the_simulated_tcp(session):
    sim, env = session.sim, session.sim.state.robot
    stated = text.robot_paragraph(L.BASE_FRAME)
    rows = re.findall(r"a (-?[\d.]+), d (-?[\d.]+), alpha (-?[\d.]+) pi", stated)
    assert [(float(a), float(d), float(alpha) * math.pi) for a, d, alpha in rows] == list(zip(robot.DH_A, robot.DH_D, robot.DH_ALPHA))  # fmt: skip
    assert f"{robot.TCP_OFFSET:g} m out from the flange" in stated
    rng = np.random.default_rng(3)
    for _ in range(20):
        joints = rng.uniform(-math.pi, math.pi, robot.N)
        sim.data.qpos[: robot.N] = joints
        mujoco.mj_forward(sim.model, sim.data)
        position, vector = env.tcp()
        pose = robot.forward(joints)
        assert np.linalg.norm(pose[:3, 3] - position) < 0.001
        assert np.allclose(robot.rotation_matrix(vector), pose[:3, :3], atol=1e-3)
        assert any(np.allclose(solution, joints, atol=1e-4) for solution in robot.solutions(pose))


def test_stated_limits_are_the_models_and_the_base_frame_is_where_the_text_says(session):
    m, env = session.sim.model, session.sim.state.robot
    stated = text.robot_paragraph(L.BASE_FRAME)
    limits = numbers(stated.split("in degrees: ")[1].split(".")[0])
    for i, limit in enumerate(limits):
        assert np.allclose(np.degrees(m.jnt_range[i]), [-limit, limit], atol=0.5)
    speeds = numbers(stated.split("degrees per second: ")[1].split(".")[0])
    assert np.allclose(np.radians(speeds), robot.JOINT_SPEED)
    assert np.allclose(env.base, L.BASE)


def test_stated_camera_calibration_is_the_simulators(session):
    sim, env = session.sim, session.sim.state.robot
    stated = text.camera_paragraph(L.CAMERAS)
    mujoco.mj_forward(sim.model, sim.data)
    for camera in L.CAMERAS:
        focal, at, pose = re.search(rf"`{camera.name}`: .*?focal length ([\d.]+) pixels; in the base frame at (\[.*?\]), rotation (\[\[.*?\]\])", stated).groups()  # fmt: skip
        cam = sim.model.camera(camera.name).id
        assert np.allclose(numbers(at), sim.data.cam_xpos[cam] - env.base, atol=1e-4)
        to_image = np.diag([1.0, -1.0, -1.0])  # MuJoCo's camera looks along its -z with y up
        assert np.allclose(np.array(numbers(pose)).reshape(3, 3), sim.data.cam_xmat[cam].reshape(3, 3) @ to_image, atol=1e-3)
        assert float(focal) == pytest.approx(240 / math.tan(math.radians(sim.model.cam_fovy[cam]) / 2), abs=0.06)
    wrist = sim.model.camera(model.WRIST_CAMERA).id
    tool = sim.data.site_xmat[env._tcp].reshape(3, 3)
    in_tool = tool.T @ (sim.data.cam_xpos[wrist] - sim.data.site_xpos[env._tcp])
    assert np.allclose(in_tool, model.WRIST_POSITION, atol=1e-4)
    assert np.allclose(tool.T @ sim.data.cam_xmat[wrist].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), model.wrist_rotation(), atol=1e-4)  # fmt: skip
    assert session.call("get_image", {"camera": "wrist"})["images"]["wrist"][:4] == b"\x89PNG"


def test_system_text_says_what_the_controller_does_and_ends_as_written():
    stated = text.system_text(modes.MANUAL, L.BASE_FRAME, L.CAMERAS, cameras.NAMES)
    assert "no motion planner, no collision avoidance, and no routine for grasping or placing" in stated
    assert stated.endswith("The job follows. When it is done, or you cannot go on, call finish.")
    assert f"more than {robot.FORCE_LIMIT:g} N" in stated
    for word in ("tray", "vise", "billet", "CYCLE"):
        assert word not in stated


def test_tool_list_follows_the_mode_and_has_no_task_tools():
    names = {mode: [spec["name"] for spec in agent_spec.tool_specs(TASK, mode)] for mode in modes.MODES}
    calls = ["get_state", "get_image", "move_pose", "move_joints", "set_gripper", "reset_protective_stop", "wait"]
    assert names[modes.MANUAL] == [*calls, "finish"] and names[modes.FULL] == [*calls, "run_code", "finish"]
    assert names[modes.CODE] == ["run_code", "finish"]
    by_code = AgentSession(TASK, 7, "vision", mode=modes.CODE)
    assert by_code.call("move_pose", {"position": START, "rotation_vector": DOWN, "path": "linear"})["status"] == "invalid"


def test_state_reports_the_robot_and_nothing_of_the_scene(session):
    state = session.call("get_state", {})
    assert set(state) == {"status", "joints", "joint_velocities", "tcp", "gripper", "wrench", "protective_stop", "calls_used", "calls_allowed", "time_s"}  # fmt: skip
    assert np.allclose(state["tcp"]["position"], START, atol=0.002) and state["calls_allowed"] == 60
    assert state["gripper"] == {"opening_mm": pytest.approx(robot.STROKE_MM, abs=0.5), "object_detected": False}
    assert np.linalg.norm(state["wrench"]["force"]) < 10.0  # nothing touches the tool: the sensor's noise only


def test_moves_arrive_refuse_the_unreachable_and_waypoints_stop_at_the_first_fault(session):
    up = [START[0], START[1], START[2] + 0.1]
    one = session.call("move_pose", {"position": up, "rotation_vector": DOWN, "path": "linear"})
    assert one["status"] == "ok" and np.allclose(one["tcp"]["position"], up, atol=0.002)
    far = session.call("move_pose", {"position": [3.0, 0.0, 0.5], "rotation_vector": DOWN, "path": "joint"})
    assert far["status"] == "unreachable" and far["reason"] == "out of reach" and far["joints"] == one["joints"]
    points = [{"position": p, "rotation_vector": DOWN} for p in (START, up, [3.0, 0.0, 0.5], START)]
    used = session.tool_calls
    several = session.call("move_pose", {"waypoints": points, "path": "linear", "speed": 1.0})
    assert several["status"] == "unreachable" and several["waypoints_completed"] == 2
    assert np.allclose(several["tcp"]["position"], up, atol=0.002) and session.tool_calls == used + 1
    for wrong in ({"waypoints": []}, {"waypoints": points * 3}, {"waypoints": points[:1], "position": up}, {"waypoints": [{"position": up}]}):  # fmt: skip
        assert session.call("move_pose", {**wrong, "path": "linear"})["status"] == "invalid"


def test_a_rejected_call_says_which_argument_is_missing_or_unknown(session):
    no_path = session.call("move_pose", {"position": START, "rotation_vector": DOWN, "speed": 0.3})
    assert no_path["status"] == "invalid" and no_path["error"] == "move_pose needs `path`: `linear` or `joint`"
    extra = session.call("move_pose", {"position": START, "rotation_vector": DOWN, "path": "linear", "velocity": 0.3})
    assert extra["error"] == "move_pose does not take `velocity`; it takes position, rotation_vector, waypoints, path, speed"
    assert session.call("set_gripper", {"force_n": 40})["error"] == "set_gripper needs `opening_mm`"
    assert session.call("get_state", {"camera": "wrist"})["error"] == "get_state does not take `camera`; it takes no arguments"


def test_joint_moves_take_waypoints_and_refuse_angles_beyond_the_limits():
    session = AgentSession(TASK, 7, "vision")
    start = session.call("get_state", {})["joints"]
    turned = [start[0] + 0.2, *start[1:]]
    there = session.call("move_joints", {"waypoints": [{"joints": turned}, {"joints": start}, {"joints": turned}]})
    assert there["status"] == "ok" and there["waypoints_completed"] == 3
    assert np.allclose(there["joints"], turned, atol=0.005)
    assert session.call("move_joints", {"joints": [7.0, *start[1:]]})["status"] == "invalid"


def test_running_into_the_machine_raises_the_protective_stop_and_the_reset_takes_five_seconds(session):
    pressed = session.call("move_pose", {"position": [0.9, 0.0, 0.35], "rotation_vector": DOWN, "path": "linear", "speed": 0.2})  # fmt: skip
    assert pressed["status"] == "protective_stop" and pressed["reason"]
    state = session.call("get_state", {})
    assert state["protective_stop"] and np.linalg.norm(state["wrench"]["force"]) < robot.FORCE_LIMIT  # it has backed off
    assert session.call("move_pose", {"position": START, "rotation_vector": DOWN, "path": "linear"})["status"] == "protective_stop"  # fmt: skip
    before = session.sim.time
    assert session.call("reset_protective_stop", {}) == {"status": "ok", "protective_stop": False, "time_s": pytest.approx(before + 5.0, abs=0.05)}  # fmt: skip
    assert session.call("move_pose", {"position": START, "rotation_vector": DOWN, "path": "linear"})["status"] == "ok"


def test_at_most_four_images_per_reply_and_there_is_no_note(session):
    session.think(0.0)
    statuses = [session.call("get_image", {"camera": name})["status"] for name in (*cameras.NAMES, "wrist", "cam_left")]
    assert statuses == ["ok"] * 4 + ["image_limit"]
    session.think(0.0)
    assert session.call("get_image", {"camera": "cam_right"})["status"] == "ok"
    assert session.call("get_image", {"camera": "overview"})["status"] == "invalid"
    assert session.call("write_note", {"text": "green is left"})["status"] == "invalid"
    assert "note" not in session.call("get_state", {})


def test_streaming_entry_point_moves_the_tool_without_any_tool_call(session):
    env = session.sim.state.robot
    start, vector = env.tcp()
    goal = start + [0.0, 0.05, 0.03]
    for _ in range(round(1.5 / CONTROL_DT)):
        assert env.servo(goal, vector, 40.0) == "ok"
    seen = env.observation(("wrist",))
    assert np.linalg.norm(seen["tcp"]["position"] - goal) < 0.003 and seen["images"]["wrist"].shape == (480, 640, 3)
    assert seen["gripper"]["opening_mm"] == pytest.approx(40.0, abs=1.5) and session.tool_calls == 0
    assert env.servo([3.0, 0.0, 0.5], vector, 40.0) == "unreachable"


def test_results_carry_no_names_or_places_of_things(session):
    results = [session.call("get_state", {}), session.call("set_gripper", {"opening_mm": 30.0}), session.call("wait", {"seconds": 1.0})]  # fmt: skip
    results.append(session.call("move_pose", {"position": START, "rotation_vector": DOWN, "path": "joint"}))
    said = json.dumps(results)
    for word in ("door", "handle", "button", "tray", "billet", "part", "vise", "cycle"):
        assert word not in said


def test_free_fingers_report_no_object_closing_or_opening(session):
    for opening in (0, 85, 30, 60, 0, 85):
        result = session.call("set_gripper", {"opening_mm": opening})
        assert result["status"] == "ok" and not result["object_detected"]
        assert result["opening_mm"] == pytest.approx(opening, abs=0.5)
