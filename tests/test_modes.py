"""The three modes of the general robot interface: `code`, `manual` and `full`. One value says which tools a run
offers and what its system text says about working; the robot, its calls, the budget and the record are the same."""

import json

import pytest
import test_llm
from test_llm import tool_calls

from ternfield import agent_spec
from ternfield import run as run_module
from ternfield.agent import THINK_ENTRY, AgentSession
from ternfield.controllers import llm_agent
from ternfield.families.shop import layout as shop_layout
from ternfield.general import code, dual_tools, modes, tools
from ternfield.record import AGENT_SIDECAR
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER

serve = test_llm.serve
SINGLE, DUAL = "shop_press_start", "fridge_open_hold"
START = [float(angle) for angle in shop_layout.START_ARM]


def offered(task: str, mode) -> list[str]:
    return [spec["name"] for spec in agent_spec.tool_specs(task, mode)]


def test_there_are_three_modes_and_each_says_which_tools_it_offers():
    assert modes.NAMES == ("code", "manual", "full")
    assert [modes.named(name) for name in modes.NAMES] == [modes.CODE, modes.MANUAL, modes.FULL]
    with pytest.raises(ValueError):
        modes.named("pose")
    for task, layer in ((SINGLE, tools), (DUAL, dual_tools)):
        assert offered(task, modes.CODE) == ["run_code", "finish"]
        assert offered(task, modes.MANUAL) == [*layer.ROBOT_CALLS, "finish"]
        assert offered(task, modes.FULL) == [*layer.ROBOT_CALLS, "run_code", "finish"]
    assert {"move_lift", "move_all"} <= set(dual_tools.ROBOT_CALLS) and "move_lift" not in tools.ROBOT_CALLS


def test_a_session_refuses_the_tools_its_mode_does_not_offer():
    manual = AgentSession(SINGLE, 7, "vision", mode=modes.MANUAL)
    assert manual.call("run_code", {"code": "pass"})["status"] == "invalid"
    assert manual.call("get_state", {})["status"] == "ok"
    by_code = AgentSession(SINGLE, 7, "vision", mode=modes.CODE)
    assert by_code.call("get_state", {})["status"] == "invalid"
    for session in (manual, by_code):
        assert session.call("write_note", {"text": "x"})["status"] == "invalid"
        session.close()


@pytest.mark.parametrize("task", [SINGLE, DUAL])
def test_system_text_names_no_tool_the_mode_does_not_offer_and_no_note(task):
    told = {mode: llm_agent.system_prompt("vision", None, task, mode) for mode in modes.MODES}
    shared = told[modes.CODE].split("\n\n")[:5]  # opening, robot, what a move does, cameras, safety
    for mode, text in told.items():
        assert text.split("\n\n")[:5] == shared and text.split("\n\n")[5].startswith("How you work.")
        assert "The clock and the limits." in text and "What you keep" in text
        assert "write_note" not in text and "note" not in text
        assert ("run_code" in text) == mode.code and ("`robot`" in text) == mode.code
        specs = json.dumps(agent_spec.tool_specs(task, mode))
        assert "write_note" not in specs and "note" not in specs
    direct = [name for name in agent_spec.tool_specs(task, modes.MANUAL) if name["name"] != "finish"]
    for spec in direct:
        assert f"robot.{spec['name']}(" not in told[modes.MANUAL]
        assert f"robot.{spec['name']}(" in told[modes.CODE] and f"robot.{spec['name']}(" in told[modes.FULL]
        if spec["name"] != "get_image":  # in code it gives an array, which the text of a mode with code says
            assert spec["description"] in told[modes.CODE]  # one source for the words that describe a call
    assert len({llm_agent.prompt_digests("vision", None, task, mode)["system_prompt_sha256"] for mode in modes.MODES}) == 3


def test_get_state_carries_the_calls_and_no_note():
    session = AgentSession(SINGLE, 7, "vision", mode=modes.MANUAL)
    state = session.call("get_state", {})
    assert set(state) == {"status", "joints", "joint_velocities", "tcp", "gripper", "wrench", "protective_stop", "calls_used", "calls_allowed", "time_s"}  # fmt: skip
    session.close()


def test_every_tool_call_counts_one_in_every_mode_and_code_calls_have_their_own_cap():
    full = AgentSession(SINGLE, 7, "vision", mode=modes.FULL)
    full.budget = 4
    assert full.call("get_state", {})["calls_used"] == 1
    assert full.call("get_image", {"camera": "wrist"})["status"] == "ok" and full.tool_calls == 2
    ran = full.call("run_code", {"code": f"print([robot.wait(0.1)['status'] for _ in range({10 * 4 + 1})][-2:])"})
    assert ran["stdout"] == "['ok', 'budget_exhausted']\n" and full.tool_calls == 3
    assert full.call("wait", {"seconds": 0.1})["status"] == "ok"  # the cap is on the calls made from code
    assert full.end_reason == "budget"
    full.close()


SHORT = [
    ("get_state", {}),
    ("get_image", {"camera": "wrist"}),
    ("move_joints", {"joints": [START[0] + 0.2, *START[1:]], "speed": 1.0}),
    ("set_gripper", {"opening_mm": 30.0}),
    ("wait", {"seconds": 0.5}),
]
IN_CODE = f"robot.set_gripper(60.0)\nprint(robot.move_joints({list(START)}, speed=1.0)['status'])"


@pytest.mark.parametrize("mode", [modes.MANUAL, modes.FULL], ids=lambda mode: mode.name)
def test_a_recorded_run_of_direct_tool_calls_replays_to_the_same_end_state(serve, tmp_path, mode):
    steps = [*SHORT, *([("run_code", {"code": IN_CODE})] if mode.code else []), ("finish", {"message": "done"})]

    def script(request):
        return tool_calls(steps[sum(m["role"] == "assistant" for m in request["messages"])])

    server = serve(script)
    out = tmp_path / "run"
    argv = ["--task", SINGLE, "--interface", "agent", "--controller", "llm", "--model", "fake-model", "--base-url", server.url]  # fmt: skip
    argv += ["--episodes", "1", "--out", str(out), "--observation-mode", "vision", "--mode", mode.name]
    report = run_module.run(run_module.parser().parse_args(argv))
    episode = report["episodes"][0]
    assert report["contract"]["policy_type"] == episode["policy_type"] == mode.name
    assert episode["tool_calls"] == len(steps) and episode["invalid_calls"] == 0
    assert episode.get("run_code_calls", 0) == mode.code
    line = json.loads((out / AGENT_SIDECAR).read_text().splitlines()[0])
    assert line["policy_type"] == mode.name
    assert [call["tool"] for call in line["calls"] if call["tool"] != THINK_ENTRY] == [name for name, _ in steps]
    first = server.requests[0]
    assert [tool["function"]["name"] for tool in first["tools"]] == offered(SINGLE, mode)
    assert first["messages"][0]["content"] == llm_agent.system_prompt("vision", None, SINGLE, mode)

    def no_interpreter(*args, **kwargs):
        raise AssertionError("a replay runs no Python")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(code, "Interpreter", no_interpreter)
        assert verify(episode, replay_episode(out, report, 0, PUBLIC_MASTER)) == []


def test_a_model_run_must_be_given_its_mode_and_a_scripted_run_needs_none(tmp_path):
    argv = ["--task", SINGLE, "--interface", "agent", "--episodes", "1", "--out", str(tmp_path / "run")]
    llm = ["--controller", "llm", "--model", "fake-model", "--base-url", "http://127.0.0.1:9", "--observation-mode", "vision"]
    with pytest.raises(SystemExit, match="--mode"):
        run_module.run(run_module.parser().parse_args([*argv, *llm]))
    with pytest.raises(SystemExit):
        run_module.parser().parse_args([*argv, *llm, "--mode", "pose"])
    report = run_module.run(run_module.parser().parse_args([*argv, "--controller", "idle"]))
    assert "policy_type" not in report["contract"] and "policy_type" not in report["episodes"][0]
    assert "robot_time_s" in report["episodes"][0]
