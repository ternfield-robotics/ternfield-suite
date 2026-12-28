"""A program written beforehand, alone on a job of the general robot interface (`--mode program`)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ternfield import run as run_module
from ternfield.general import code, program
from ternfield.record import AGENT_SIDECAR
from ternfield.replay import replay_episode, verify
from ternfield.seeds import PUBLIC_MASTER

TASK = "shop_press_start"
# Every program says at module level whether its interpreter is a fresh one.
FRESH = "try:\n    left_over\n    print('stale')\nexcept NameError:\n    print('fresh')\nleft_over = 1\n"
NOTHING = FRESH + "def run(robot, instruction):\n    return 'nothing done about: ' + instruction\n"
RAISES = FRESH + (
    "def run(robot, instruction):\n"
    "    show(robot.get_image('wrist'), 'at the start')\n"
    "    robot.wait(1.0)\n"
    "    raise RuntimeError('half way')\n"
)
SPINS = FRESH + "def run(robot, instruction):\n    robot.wait(1.0)\n    while True:\n        pass\n"
BEYOND = FRESH + "def run(robot, instruction):\n    while True:\n        robot.wait(0.02)\n"
COUNTS = FRESH + (
    "def run(robot, instruction):\n"
    "    count = 0\n"
    "    while robot.wait(0.02)['status'] == 'ok':\n"
    "        count += 1\n"
    "    return f'{count} waits'\n"
)


def _run(tmp_path, source: str, *extra):
    file = tmp_path / "program.py"
    file.write_text(source)
    argv = ["--task", TASK, "--interface", "agent", "--controller", "program", "--mode", "program"]
    argv += ["--program-file", str(file), "--slots", "30-31", "--out", str(tmp_path / "run"), *extra]
    return run_module.run(run_module.parser().parse_args(argv))


def _both(report, key):
    return [episode[key] for episode in report["episodes"]]


def test_a_program_that_does_nothing_ends_the_job_and_is_judged_as_the_station_stands(tmp_path):
    report = _run(tmp_path, NOTHING)
    contract = report["contract"]
    assert contract["policy_type"] == "program" and contract["program_sha256"] == program.sha256(NOTHING)
    assert _both(report, "success") == [False, False] and _both(report, "end_reason") == ["finish", "finish"]
    assert _both(report, "program_error") == [None, None] and _both(report, "program_stdout") == ["fresh\n"] * 2
    episode = report["episodes"][0]
    assert episode["program_report"].startswith("nothing done about: The ")
    assert episode["run_code_calls"] == 1 and episode["robot_calls"] == 0 and episode["tool_calls"] == 2


def test_a_program_that_raises_half_way_is_judged_and_its_run_replays_to_the_same_verdict(tmp_path):
    report = _run(tmp_path, RAISES)
    assert _both(report, "success") == [False, False] and _both(report, "program_stdout") == ["fresh\n"] * 2
    episode = report["episodes"][0]
    assert episode["program_error"].endswith("RuntimeError: half way\n") and episode["robot_calls"] == 2
    assert episode["end_reason"] == "finish" and episode["sim_time"] >= 1.0
    calls = json.loads((tmp_path / "run" / AGENT_SIDECAR).read_text().splitlines()[0])["calls"]
    assert [call["tool"] for call in calls] == ["run_code", "finish"]
    assert calls[0]["args"]["code"].startswith(RAISES) and "image_sha256" in calls[0][code.RECORD][0]["result"]

    def no_interpreter(*args, **kwargs):
        raise AssertionError("a replay runs no Python")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(code, "Interpreter", no_interpreter)
        for episode in report["episodes"]:
            assert verify(episode, replay_episode(tmp_path / "run", report, episode["slot"], PUBLIC_MASTER)) == []


def test_a_program_that_computes_without_end_is_stopped_and_the_next_job_starts_afresh(tmp_path, monkeypatch):
    monkeypatch.setattr(code, "COMPUTE_LIMIT_S", 1.0)
    report = _run(tmp_path, SPINS)
    assert _both(report, "program_error") == [program.STOPPED_COMPUTING] * 2
    assert _both(report, "end_reason") == ["finish", "finish"] and _both(report, "robot_calls") == [1, 1]
    assert all(2.0 <= episode["sim_time"] < 3.5 for episode in report["episodes"])
    assert verify(report["episodes"][1], replay_episode(tmp_path / "run", report, 31, PUBLIC_MASTER)) == []


def test_a_program_that_goes_beyond_its_robot_calls_is_stopped_at_the_second_refused_call(tmp_path):
    report = _run(tmp_path, BEYOND)
    allowed = code.ROBOT_CALLS_PER_CALL * run_module.TASKS[TASK].tool_budget
    assert _both(report, "robot_calls") == [allowed + 2] * 2
    assert _both(report, "program_error") == [code.STOPPED[code.BUDGET_EXHAUSTED]] * 2
    assert _both(report, "end_reason") == ["finish", "finish"] and _both(report, "success") == [False, False]


def test_a_program_that_returns_when_the_robot_refuses_keeps_its_report(tmp_path):
    report = _run(tmp_path, COUNTS)
    allowed = code.ROBOT_CALLS_PER_CALL * run_module.TASKS[TASK].tool_budget
    assert _both(report, "program_report") == [f"{allowed} waits"] * 2 and _both(report, "program_error") == [None] * 2
    assert _both(report, "program_stdout") == ["fresh\n"] * 2


def test_a_program_whose_job_runs_out_of_time_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setitem(run_module.TASKS, TASK, replace(run_module.TASKS[TASK], time_limit_s=3.0))
    report = _run(tmp_path, SPINS)
    assert _both(report, "program_error") == [code.STOPPED[code.TIME_LIMIT]] * 2
    assert _both(report, "end_reason") == ["time_limit"] * 2
    assert all(episode["code_compute_time_s"] < 3.0 + code.RETURN_GRACE_S + 1.0 for episode in report["episodes"])
    assert verify(report["episodes"][0], replay_episode(tmp_path / "run", report, 30, PUBLIC_MASTER)) == []


@pytest.mark.parametrize(
    ("source", "said"),
    [
        ("def run(robot, instruction:\n    pass\n", "does not parse"),
        ("import os\ndef run(robot, instruction):\n    pass\n", "import of 'os' is not allowed"),
        (
            "from numpy import linalg\ndef go(robot, instruction):\n    pass\n",
            "does not define run(robot, instruction)",
        ),
        ("def run(robot):\n    pass\n", "does not define run(robot, instruction)"),
    ],
)
def test_a_file_that_is_no_program_is_refused_before_anything_runs(tmp_path, source, said):
    assert said in program.refusal(source)
    with pytest.raises(SystemExit, match="could not load the program"):
        _run(tmp_path, source)
    assert not (tmp_path / "run").exists()


def test_the_example_programs_pass_the_check():
    examples = sorted((Path(__file__).parent.parent / "examples").glob("program_general_*.py"))
    assert examples and all(program.refusal(path.read_text()) is None for path in examples)


def test_program_mode_and_program_controller_go_together(tmp_path):
    (tmp_path / "program.py").write_text(NOTHING)
    common = ["--task", TASK, "--interface", "agent", "--program-file", str(tmp_path / "program.py"), "--out", str(tmp_path / "run")]  # fmt: skip
    for argv in (["--controller", "program"], ["--controller", "reference", "--mode", "program"]):
        with pytest.raises(SystemExit, match="go together"):
            run_module.run(run_module.parser().parse_args([*common, *argv]))
