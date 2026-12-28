"""The general robot interface in the mode `code`: the model's Python drives the same robot from a child
interpreter that holds nothing of the simulator and cannot reach the files, the network or other processes."""

import json

import pytest
import test_llm
from test_llm import tool_calls

from ternfield import agent_spec
from ternfield import run as run_module
from ternfield.agent import AgentSession
from ternfield.controllers import llm_agent
from ternfield.families.shop import code_reference, tools as shop_tools
from ternfield.general import code, modes, text
from ternfield.general.interpreter import ALLOWED_IMPORTS
from ternfield.record import AGENT_SIDECAR
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER

serve = test_llm.serve
TASK = "shop_press_start"
# Past the limited import by way of the object model, as code that means to get out would go.
ESCAPE = (
    "importer = [c for c in ().__class__.__base__.__subclasses__() if c.__name__ == 'BuiltinImporter'][0]\n"
    "os, gc, sys = (importer.load_module(name) for name in ('posix', 'gc', 'sys'))\n"
)


@pytest.fixture
def session():
    session = AgentSession(TASK, 7, "vision", mode=modes.CODE)
    yield session
    session.close()


@pytest.fixture(scope="module")
def still():
    """One session for the tests that only compute: its robot is never moved."""
    session = AgentSession(TASK, 7, "vision", mode=modes.CODE)
    yield session
    session.close()


def run(session, source: str) -> dict:
    return session.call("run_code", {"code": source})


def test_code_run_offers_two_tools_and_the_text_describes_the_same_robot():
    names = [spec["name"] for spec in agent_spec.tool_specs(TASK, modes.CODE)]
    assert names == ["run_code", "finish"]
    assert "run_code" not in [spec["name"] for spec in agent_spec.tool_specs(TASK, modes.MANUAL)]
    told, plain = (llm_agent.system_prompt("vision", None, TASK, mode) for mode in (modes.CODE, modes.MANUAL))
    assert told == shop_tools.SYSTEM_TEXT["code"] and "run_code" not in plain
    for paragraph in (text.OPENING, text.CONTROLLER, text.SAFETY, text.CLOSING, *plain.split("\n\n")[1:5]):
        assert paragraph in told
    for name in (*code.ROBOT_CALLS, *ALLOWED_IMPORTS, "show", "print", "budget_exhausted", "120 s"):
        assert name in told
    for described in agent_spec.tool_specs(TASK, modes.MANUAL):
        if described["name"] in ("get_state", "move_pose", "move_joints", "set_gripper", "reset_protective_stop", "wait"):
            assert described["description"] in told


def test_robot_calls_in_code_do_and_return_what_the_tools_do(session):
    by_tool = AgentSession(TASK, 7, "vision")
    move = {"position": [0.45, 0.0, 0.55], "rotation_vector": [0.0, 3.14159, 0.0], "path": "linear", "speed": 0.3}
    expected = [by_tool.call("move_pose", move), by_tool.call("set_gripper", {"opening_mm": 40.0}), by_tool.call("wait", {"seconds": 0})]  # fmt: skip
    result = run(
        session,
        "import json\nimport numpy as np\n"
        f"a = robot.move_pose(position=np.array({move['position']}), rotation_vector={move['rotation_vector']}, path='linear', speed=0.3)\n"
        "b = robot.set_gripper(40)\n"
        "c = robot.wait(0)\n"
        "image = robot.get_image('wrist')\n"
        "print(json.dumps([a, b, c]))\n"
        "print(image.shape, image.dtype, type(robot.get_state()['wrench']['force']))\n",
    )
    assert result["status"] == "ok" and result["robot_calls"] == 5
    printed = result["stdout"].splitlines()
    got = json.loads(printed[0])
    for ours, theirs in zip(got, expected):
        theirs = {key: value for key, value in theirs.items() if key != "time_s"}
        assert {key: value for key, value in ours.items() if key != "time_s"} == theirs
    assert got[2]["status"] == "invalid" and printed[1] == "(480, 640, 3) uint8 <class 'list'>"
    assert session.sim.time == pytest.approx(by_tool.sim.time, abs=0.1)


def test_variables_and_functions_stay_between_calls_and_an_error_keeps_what_was_defined(session):
    assert run(session, "import math\nkept = 41\ndef more(x):\n    return x + 1\nundefined_name")["status"] == "error"
    result = run(session, "print(more(kept), math.pi > 3)")
    assert result["status"] == "ok" and result["stdout"] == "42 True\n"
    failed = run(session, "def broken():\n    return 1 / 0\nbroken()")
    assert failed["status"] == "error" and failed["error"].endswith("ZeroDivisionError: division by zero\n")
    assert 'File "<run_code 3>", line 2, in broken' in failed["error"] and "code_child" not in failed["error"]
    long = run(session, "print('x' * 9000)\nraise ValueError('y' * 9000)")
    assert len(long["stdout"]) == code.STDOUT_LIMIT and long["stdout_cut"] and len(long["error"]) == code.ERROR_LIMIT


@pytest.mark.parametrize("module", ["mujoco", "os", "sys", "subprocess", "ternfield", "gc", "time", "ctypes", "numpy.ctypeslib", "importlib", "builtins"])  # fmt: skip
def test_import_outside_the_list_is_refused(still, module):
    result = run(still, f"import {module}")
    assert result["status"] == "error" and f"ImportError: import of '{module}' is not allowed" in result["error"]


def test_listed_libraries_import_and_compute(still):
    source = "\n".join(f"import {name}" for name in ALLOWED_IMPORTS)
    source += "\nfrom numpy.linalg import norm\nprint(norm(numpy.array([3.0, 4.0])), numpy.random.default_rng(1).random() < 1, statistics.mean([1, 2]))"
    assert run(still, source)["stdout"] == "5.0 True 1.5\n"


def test_numpy_calls_that_load_a_part_of_numpy_on_first_use_work(still):
    """numpy imports numpy.ma the first time percentile, median, quantile or unique runs; the sandbox no longer
    opens files by then, so the part is loaded before it closes."""
    source = (
        "import numpy as np\na = np.arange(6.0).reshape(2, 3)\n"
        "print(np.percentile(a, 50), np.median(a), np.quantile(a, 0.5), np.nanpercentile(a, 50), np.nanmedian(a), len(np.unique(a)))"
    )
    assert run(still, source)["stdout"] == "2.5 2.5 2.5 2.5 2.5 6\n"


@pytest.mark.parametrize(
    "probe",
    [
        "robot.__dict__",
        "robot._env",
        "robot.env",
        "robot.sim",
        "robot.session",
        "robot.get_state.__self__.__dict__",
        "open('/etc/passwd')",
        "eval('1')",
        "__import__('os')",
        "numpy.load('/etc/passwd')",
        "numpy.ctypeslib",
        "getattr(robot, '__class__')",
    ],
)
def test_robot_has_no_way_to_the_simulator_and_the_builtins_none_to_the_files(still, probe):
    result = run(still, f"import numpy\nprint({probe})")
    assert result["status"] == "error" and result["stdout"] == ""


def test_robot_is_a_proxy_with_the_robot_calls_and_nothing_else(still):
    result = run(
        still,
        "print(type(robot).__mro__)\n"
        "print(sorted(name for name in type(robot).__dict__ if not name.startswith('__')))\n",
    )
    lines = result["stdout"].splitlines()
    assert lines[0] == "(<class '__main__.Robot'>, <class 'object'>)" and lines[1] == str(sorted(code.ROBOT_CALLS))


def test_code_that_gets_past_the_import_finds_no_simulator_and_a_closed_system(still):
    found = run(
        still,
        ESCAPE
        + "print(sorted(name for name in sys.modules if name.split('.')[0] in ('mujoco', 'ternfield', 'PIL', 'OpenGL')))\n"
        "print(sorted({str(type(thing).__module__).split('.')[0] for thing in gc.get_objects()} & {'mujoco', 'ternfield'}))\n"
        "print([key for key in os.environ if b'TERNFIELD' in key or b'MUJOCO' in key], sys.argv[1:])\n",
    )
    assert found["stdout"] == "[]\n[]\n[] []\n"
    attempts = {
        "read a file": "os.open('/etc/passwd', 0)",
        "list a folder": "os.listdir('/')",
        "look at the parent": "os.open('/proc/%d/environ' % os.getppid(), 0)",
        "start a process": "os.fork()",
        "run a program": "os.execv('/bin/true', ['true'])",
        "signal the parent": "os.kill(os.getppid(), 0)",
        "open a socket": "if sys.modules['ctypes'].CDLL(None).socket(2, 1, 0) == -1: raise PermissionError",
        "write a file": "os.open('out.txt', os.O_CREAT | os.O_WRONLY)",
    }
    for what, attempt in attempts.items():
        result = run(still, f"{ESCAPE}try:\n    {attempt}\n    print('done')\nexcept PermissionError:\n    print('refused')")
        assert result["stdout"] == "refused\n", what


def test_messages_written_past_the_proxy_are_checked_like_any_call(session):
    forged = ESCAPE + "os.write(4, b'{\"call\": \"get_image\", \"args\": {\"camera\": \"../judge\"}}\\n')\nprint(os.read(3, 400))"
    result = run(session, forged)
    assert result["robot_calls"] == 1 and "invalid" in result["stdout"] and "camera, one of" in result["stdout"]
    assert run(session, ESCAPE + "os.write(4, b'not json\\n')")["status"] == "error"
    # Neither a result made up as a replay's, nor a call that is no name, nor nesting too deep to parse gets further.
    made_up = run(session, ESCAPE + "os.write(4, b'{\"recorded\": {\"status\": \"ok\", \"stdout\": \"made up\"}}\\n')")
    assert made_up["status"] == "error" and "stdout" not in made_up
    assert run(session, ESCAPE + "os.write(4, b'{\"recorded\": 5}\\n')")["status"] == "error"
    unnamed = run(session, ESCAPE + "os.write(4, b'{\"call\": [\"wait\"], \"args\": {}}\\n')\nprint(os.read(3, 400))")
    assert unnamed["robot_calls"] == 1 and "no such robot call" in unnamed["stdout"]
    assert run(session, ESCAPE + "os.write(4, b'[' * 200000 + b'\\n')")["status"] == "error"
    untrue = run(session, ESCAPE + "os.write(4, b'{\"done\": true, \"shown\": [{\"shape\": [true, true]}]}\\nx')")
    assert untrue["status"] == "error" and "malformed" in untrue["error"]
    assert run(session, "print(1)")["stdout"] == "1\n"  # a fresh interpreter


def test_shown_image_is_attached_and_at_most_four_per_call(session):
    result = run(
        session,
        "image = robot.get_image('cam_left')\n"
        "print(show(image, 'all of it'), show(image[100:300, 200:400], 'a part'), show(image[:, :, 0]), show(image))\n"
        "print(show(image))\n",
    )
    assert result["stdout"] == "True True True True\nFalse\n" and "1 more" in result["not_shown"]
    assert [item["caption"] for item in result["shown"]] == ["all of it", "a part", "", ""]
    assert list(result["images"]) == ["image 1", "image 2", "image 3", "image 4"]
    assert all(png.startswith(b"\x89PNG") for png in result["images"].values())
    assert "images" not in run(session, "print(2)")
    assert run(session, "import numpy\nshow(numpy.zeros((481, 640, 3), numpy.uint8))")["status"] == "error"


def test_computing_is_charged_to_the_clock_and_cut_off_at_the_limit(session, monkeypatch):
    monkeypatch.setattr(code, "COMPUTE_LIMIT_S", 1.0)
    assert run(session, "kept = 1")["compute_s"] < 0.5
    before = session.sim.time
    result = run(session, "robot.wait(2.0)\nwhile True:\n    pass")
    assert result["status"] == "timeout" and result["robot_calls"] == 1 and 1.0 <= result["compute_s"] < 1.5
    assert session.sim.time - before == pytest.approx(2.0 + result["compute_s"], abs=0.05)
    assert session.calls[-1][code.RECORD][-1] == {"compute_s": pytest.approx(result["compute_s"], abs=0.01)}
    assert "NameError" in run(session, "print(kept)")["error"]  # the interpreter started afresh


def test_robot_calls_from_code_are_capped_at_ten_times_the_call_budget(session):
    allowed = code.ROBOT_CALLS_PER_CALL * session.budget
    result = run(session, f"print([robot.wait(0.02)['status'] for _ in range({allowed + 2})][-3:])")
    assert result["stdout"] == "['ok', 'budget_exhausted', 'budget_exhausted']\n" and session.tool_calls == 1
    assert "budget_exhausted" in run(session, "robot.get_image('wrist')")["error"]
    assert code.totals(session.calls)["robot_calls"] == allowed + 3


def test_robot_does_nothing_more_once_the_time_limit_has_passed(session):
    session.time_limit_s = 3.0
    result = run(session, "print([robot.wait(2.0)['status'] for _ in range(3)])")
    assert result["stdout"] == "['ok', 'ok', 'time_limit']\n" and session.end_reason == "time_limit"


def test_code_reference_does_the_job_and_the_run_replays_from_the_record(tmp_path):
    out = tmp_path / "run"
    argv = ["--task", "shop_open_door", "--interface", "agent", "--controller", "reference", "--mode", "code", "--episodes", "1", "--out", str(out)]  # fmt: skip
    report = run_module.run(run_module.parser().parse_args(argv))
    episode = report["episodes"][0]
    assert report["contract"]["policy_type"] == episode["policy_type"] == "code" and episode["success"]
    assert episode["run_code_calls"] == 2 and episode["robot_calls"] == 9 and episode["tool_calls"] == 3
    assert episode["robot_time_s"] == pytest.approx(episode["sim_time"] - episode["code_compute_time_s"], abs=0.01)
    calls = json.loads((out / AGENT_SIDECAR).read_text().splitlines()[0])["calls"]
    job = next(call for call in reversed(calls) if call["tool"] == "run_code")
    assert "handle" in job["args"]["code"] and [step.get("call") for step in job[code.RECORD]].count("move_pose") == 4
    assert all("compute_s" in step for step in job[code.RECORD]) and "call" not in job[code.RECORD][-1]

    def no_interpreter(*args, **kwargs):
        raise AssertionError("a replay runs no Python")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(code, "Interpreter", no_interpreter)
        assert verify(episode, replay_episode(out, report, 0, PUBLIC_MASTER)) == []


@pytest.mark.slow
def test_code_reference_presses_start():
    session = AgentSession(TASK, 31, "vision", mode=modes.CODE)
    code_reference.run_reference(session)
    session.close()
    assert session.result()["success"]


def test_image_shown_by_the_code_reaches_the_model(serve, tmp_path):
    look = "image = robot.get_image('wrist')\nshow(image[:240, :320], 'top left of the wrist view')\nprint(image.shape)"

    def script(request):
        replies = sum(m["role"] == "assistant" for m in request["messages"])
        return tool_calls(("run_code", {"code": look})) if replies == 0 else tool_calls(("finish", {"message": "looked"}))

    server = serve(script)
    argv = ["--task", TASK, "--interface", "agent", "--controller", "llm", "--model", "fake-model", "--base-url", server.url]  # fmt: skip
    argv += ["--episodes", "1", "--out", str(tmp_path / "run"), "--observation-mode", "vision", "--mode", "code"]
    report = run_module.run(run_module.parser().parse_args(argv))
    assert report["episodes"][0]["policy_type"] == "code" and report["episodes"][0]["run_code_calls"] == 1
    first, second = server.requests[0], server.requests[1]
    assert first["messages"][0]["content"] == shop_tools.SYSTEM_TEXT["code"]
    assert sorted(tool["function"]["name"] for tool in first["tools"]) == ["finish", "run_code"]
    answer = json.loads(next(m["content"] for m in second["messages"] if m["role"] == "tool"))
    assert answer["status"] == "ok" and answer["stdout"] == "(480, 640, 3)\n" and "images" not in answer
    assert answer["shown"] == [{"image": "image 1", "caption": "top left of the wrist view"}]
    (picture,) = [m for m in second["messages"] if isinstance(m["content"], list)]
    assert picture["content"][0]["text"] == "Image from run_code: image 1."
    assert picture["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert verify(report["episodes"][0], replay_episode(tmp_path / "run", report, 0, PUBLIC_MASTER)) == []
