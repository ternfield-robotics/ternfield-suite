"""The shop family: jobs given in words to the general robot interface, in the cnc_tend machine shop."""

import json
import math

import pytest
import test_llm
from test_llm import tool_calls

from ternfield import families
from ternfield import run as run_module
from ternfield.agent import AgentSession
from ternfield.cells import mill_layout as C
from ternfield.families.shop import controllers, tasks
from ternfield.families.shop import layout as L
from ternfield.record import AGENT_SIDECAR, TRANSCRIPT_SIDECAR
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER, episode_seed

serve = test_llm.serve
SEED = 31
LIMITS = {"shop_press_start": (60, 900), "shop_open_door": (80, 900), "shop_unload": (150, 1800), "shop_change_part": (400, 5400)}  # fmt: skip


def finished(task: str, controller: str, seed: int = SEED) -> dict:
    session = AgentSession(task, seed, "vision")
    controllers.CONTROLLERS[controller](session)
    return session.result()


def push(session: AgentSession, name: str) -> None:
    """Hold a button of the station in for a moment by force, as a finger would."""
    sim = session.sim
    joint = sim.state.button_joint[name]
    sim.data.qfrc_applied[sim.model.jnt_dofadr[joint]] = 20.0
    session.call("wait", {"seconds": 0.5})
    sim.data.qfrc_applied[sim.model.jnt_dofadr[joint]] = 0.0
    session.call("wait", {"seconds": 0.5})


def test_family_is_registered_with_the_limits_agreed():
    family = families.FAMILIES["shop"]
    assert family.general and set(LIMITS) <= set(family.tasks)
    for name, (calls, seconds) in LIMITS.items():
        spec = family.tasks[name]
        assert (spec.tool_budget, spec.time_limit_s) == (calls, seconds)


@pytest.mark.parametrize("task", list(LIMITS))
def test_doing_nothing_fails_every_job(task):
    result = finished(task, "idle")
    assert not result["success"] and result["diagnosis"] is not None and result["tool_calls"] == 1


@pytest.mark.parametrize("task", ["shop_press_start", "shop_open_door", "shop_unload"])
def test_reference_does_the_job_with_pose_moves(task):
    result = finished(task, "reference")
    assert result["success"] and result["diagnosis"] is None and result["end_reason"] == "finish"


@pytest.mark.slow
def test_reference_changes_the_part_with_pose_moves():
    result = finished("shop_change_part", "reference")
    assert result["success"] and result["metrics"]["button_presses"] == {"start": 1, "vise": 2, "estop": 0}


@pytest.mark.slow
def test_reference_loads_the_billet_clear_of_the_fixed_jaw():
    """Public slot 4: brought down flush with the fixed jaw, the billet came to rest on the jaw's top."""
    result = finished("shop_change_part", "reference", episode_seed(PUBLIC_MASTER, "public", 4))
    assert result["success"] and result["diagnosis"] is None and result["end_reason"] == "finish"


def test_start_is_ignored_with_the_door_open_and_the_emergency_stop_latches():
    session = AgentSession("shop_press_start", SEED, "vision")
    sim, state = session.sim, session.sim.state
    sim.data.qpos[state.door_q] = 0.3
    push(session, "start")
    assert state.presses["start"] == 1 and state.cycle == "idle"
    sim.data.qpos[state.door_q] = 0.0
    push(session, "start")
    assert state.cycle == "running"
    push(session, "estop")
    assert state.estop and state.cycle == "stopped"
    push(session, "start")
    assert state.cycle == "stopped" and sim.data.qpos[state.buttons["estop"]] > L.BUTTON_PRESSED  # it stays in
    session.call("finish", {"message": "done"})
    assert session.result()["diagnosis"] == "estop_pressed"


def test_vise_button_closes_and_opens_the_vise_and_the_door_needs_a_real_pull():
    session = AgentSession("shop_unload", SEED, "vision")
    sim, state = session.sim, session.sim.state
    stands = float(sim.data.qpos[state.door_q])
    assert not state.vise_closed and stands > 0.7 * C.DOOR_TRAVEL
    push(session, "vise")
    session.call("wait", {"seconds": 2.0})
    assert state.vise_closed and abs(C.JAW_OPEN - sim.data.qpos[state.jaw_q] - C.BILLET[0]) < 0.001
    push(session, "vise")
    session.call("wait", {"seconds": 2.0})
    assert not state.vise_closed and C.JAW_OPEN - sim.data.qpos[state.jaw_q] > C.BILLET[0] + 0.005
    door = sim.model.jnt_dofadr[sim.model.joint("door_slide").id]
    sim.data.qfrc_applied[door] = -15.0  # less than the slide's friction
    session.call("wait", {"seconds": 2.0})
    assert sim.data.qpos[state.door_q] == pytest.approx(stands, abs=0.002)


def let_go_over_a_pocket(across_mm: float, degrees: float) -> dict:
    """shop_unload with the part let go 2 mm above the floor of a free finished-tray pocket, off by so much."""
    session = AgentSession("shop_unload", SEED, "state")
    sim, place = session.sim, session.scene.extra
    tray = place.finished_tray
    x, y = next(pocket for k, pocket in enumerate(tray.pockets()) if k not in place.taken)
    joint = sim.model.body(tasks.VISE_PART).jntadr[0]
    yaw = tray.yaw + math.radians(degrees)
    middle = [x + across_mm / 1000 * math.cos(tray.yaw), y + across_mm / 1000 * math.sin(tray.yaw), C.POCKET_Z + C.BILLET[2] / 2 + 0.002]
    sim.data.qpos[sim.model.jnt_qposadr[joint] :][:7] = [*middle, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    session.call("wait", {"seconds": 1.5})
    session.call("finish", {"message": "done"})
    return session.result()


def test_part_let_go_a_little_off_seats_in_the_pocket_and_one_far_off_does_not_count():
    seated = let_go_over_a_pocket(3.0, 2.0)
    assert seated["success"] and abs(seated["metrics"]["underside_above_floor_mm"]) < 0.5
    assert seated["metrics"]["pocket_offset_mm"] <= L.POCKET_CLEAR * 1000
    perched = let_go_over_a_pocket(20.0, 0.0)
    assert not perched["success"] and perched["diagnosis"] == "part_not_seated"
    assert perched["metrics"]["checks"] == {"part_forced": False, "part_not_in_tray": False, "part_not_seated": True, "goods_disturbed": False}
    assert perched["metrics"]["underside_above_floor_mm"] > 5.0 and perched["metrics"]["pocket_offset_mm"] > 10.0
    assert finished("shop_unload", "idle")["diagnosis"] == "part_not_in_tray"


def test_seed_sets_where_the_door_handle_is():
    places = [tasks.sample("shop_open_door", seed).extra for seed in range(20)]
    assert all(L.HANDLE_Z[0] <= place.handle_z <= L.HANDLE_Z[1] for place in places)
    assert all(L.HANDLE_FROM_EDGE[0] <= place.handle_from_edge <= L.HANDLE_FROM_EDGE[1] for place in places)
    assert max(place.handle_z for place in places) - min(place.handle_z for place in places) > 0.15


def test_run_records_the_policy_type_the_times_and_replays(tmp_path):
    out = tmp_path / "run"
    argv = ["--task", "shop_press_start", "--interface", "agent", "--controller", "reference", "--episodes", "1", "--out", str(out)]  # fmt: skip
    report = run_module.run(run_module.parser().parse_args(argv))
    episode = report["episodes"][0]
    assert "policy_type" not in report["contract"] and "policy_type" not in episode and episode["success"]
    assert episode["robot_time_s"] == pytest.approx(episode["sim_time"] - episode["think_time_s"], abs=0.01)
    line = json.loads((out / AGENT_SIDECAR).read_text().splitlines()[0])
    assert "policy_type" not in line and "move_pose" in [call["tool"] for call in line["calls"]]
    assert verify(report["episodes"][0], replay_episode(out, report, 0, PUBLIC_MASTER)) == []
    with pytest.raises(SystemExit):
        run_module.run(run_module.parser().parse_args([*argv[:-1], str(tmp_path / "other"), "--mode", "pose"]))


def test_model_gets_the_general_text_the_job_and_every_image_of_a_reply(serve, tmp_path):
    def script(request):
        replies = sum(m["role"] == "assistant" for m in request["messages"])
        if replies == 0:
            return tool_calls(*[("get_image", {"camera": name}) for name in ("wrist", "cam_left", "cam_right", "wrist", "cam_left")])
        return tool_calls(("finish", {"message": "looked"}))

    server = serve(script)
    argv = ["--task", "shop_open_door", "--interface", "agent", "--controller", "llm", "--model", "fake-model", "--base-url", server.url]  # fmt: skip
    argv += ["--episodes", "1", "--out", str(tmp_path / "run"), "--observation-mode", "vision", "--mode", "manual"]
    report = run_module.run(run_module.parser().parse_args(argv))
    assert report["contract"]["policy_type"] == report["episodes"][0]["policy_type"] == "manual"
    first, second = server.requests[0], server.requests[1]
    system, job = first["messages"][0]["content"], first["messages"][1]["content"]
    assert system.endswith("The job follows. When it is done, or you cannot go on, call finish.")
    assert tasks.INSTRUCTIONS["shop_open_door"] in json.dumps(job)
    offered = [tool["function"]["name"] for tool in first["tools"]]
    assert "move_joints" in offered and "run_code" not in offered and "observe" not in offered
    images = [part for m in second["messages"] if isinstance(m["content"], list) for part in m["content"] if part["type"] == "image_url"]  # fmt: skip
    assert len(images) == 4
    statuses = [json.loads(m["content"])["status"] for m in second["messages"] if m["role"] == "tool"]
    assert statuses == ["ok"] * 4 + ["image_limit"]
    sidecar = (tmp_path / "run" / TRANSCRIPT_SIDECAR).read_text()
    assert "base64" not in sidecar and sidecar.count('"sha256:') >= 4


def test_api_failure_is_an_infra_error_of_the_run_and_not_a_crash(serve, tmp_path):
    server = serve(lambda request: (500, None))
    argv = ["--task", "shop_press_start", "--interface", "agent", "--controller", "llm", "--model", "fake-model", "--base-url", server.url]  # fmt: skip
    argv += ["--episodes", "1", "--out", str(tmp_path / "run"), "--observation-mode", "vision", "--mode", "full"]
    report = run_module.run(run_module.parser().parse_args(argv))
    assert report["episodes"] == [] and report["infra_errors"][0]["policy_type"] == "full"
