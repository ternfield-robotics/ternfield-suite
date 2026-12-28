"""Programs written once on the general robot interface (`ternfield.develop_general`), against a scripted local
chat-completions server."""

import hashlib
import json

import pytest
from test_llm import serve, tool_calls  # noqa: F401  (serve is a fixture)

from ternfield import develop_general
from ternfield import develop_general_spec as spec
from ternfield.develop_general_history import windowed
from ternfield.develop_general_trial import protective_stops
from ternfield.general import program
from ternfield.seeds import PUBLIC_MASTER, episode_seed
from ternfield.tasks import sample_scene


def _replies(*replies):
    """A script that answers the n-th request with the n-th reply, and with the last one from then on."""
    count = iter(range(10**6))
    return lambda request: replies[min(next(count), len(replies) - 1)]


def _results(request) -> list[dict]:
    return [json.loads(m["content"]) for m in request["messages"] if m["role"] == "tool"]


def _lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]

TASK = "shop_press_start"
FIRST = (
    "def run(robot, instruction):\n"
    "    print('looking')\n"
    "    show(robot.get_image('wrist'), 'what the wrist sees')\n"
    "    raise RuntimeError('not written yet')\n"
)
FIX = {"old": "    raise RuntimeError('not written yet')\n", "new": "    robot.wait(0.5)\n    return 'looked'\n"}
FIXED = FIRST.replace(FIX["old"], FIX["new"])
SESSION = (
    tool_calls(("write_program", {"source": FIRST}), ("run_trial", {"layout": 0})),
    tool_calls(("edit_program", FIX), ("run_trial", {"layout": 1})),
    tool_calls(("submit", {})),
)


def _develop(tmp_path, server, *extra):
    argv = ["--task", TASK, "--model", "scripted", "--base-url", server.url, "--practice-layouts", "2"]
    argv += ["--out", str(tmp_path / "session"), *extra]
    return develop_general.develop(develop_general.parser().parse_args(argv))


def _images(message: dict) -> list[str]:
    return [part["image_url"]["url"] for part in message["content"] if part["type"] == "image_url"]


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("TERNFIELD_API_KEY", "test-key")


def test_a_session_writes_tries_with_pictures_edits_tries_again_and_submits(serve, tmp_path):  # noqa: F811
    server = serve(_replies(*SESSION))
    report = _develop(tmp_path, server)
    out = tmp_path / "session"

    assert (report["status"], report["infra_error"]) == ("submitted", None)
    assert report == json.loads((out / "develop.json").read_text())
    counts = report["counts"]
    assert (counts["replies"], counts["trials"], counts["trials_passed"], counts["program_versions"]) == (3, 2, 0, 2)
    assert (counts["prompt_tokens"], counts["completion_tokens"], counts["cost_usd"]) == (300, 21, None)
    contract = report["contract"]
    assert (contract["task"], contract["practice_slots"], contract["policy_type"]) == (TASK, [30, 31], "program")
    assert (contract["max_replies"], contract["max_trials"]) == (60, 20)
    assert (out / "final_program.py").read_text() == FIXED
    assert report["final_program_sha256"] == program.sha256(FIXED)
    assert "test-key" not in (out / "develop.json").read_text() + (out / "transcript.jsonl").read_text()

    raised, returned = report["trials"]
    assert (raised["layout"], raised["passed"], raised["trials_left"]) == (0, False, 19)
    assert raised["error"].endswith("RuntimeError: not written yet\n") and raised["stdout"] == "looking\n"
    assert raised["pictures"] == [{"picture": 1, "caption": "what the wrist sees"}]
    assert raised["cameras_at_end"] == ["cam_left", "cam_right"] and raised["robot_calls"] == 1
    assert (returned["layout"], returned["error"], returned["report"], returned["robot_calls"]) == (
        1,
        None,
        "looked",
        2,
    )
    assert returned["failure"] is not None and returned["robot_calls_allowed"] == spec.robot_calls_allowed(TASK)

    # what the model gets: the record as the tool's result, then the pictures: the program's own, then the cameras
    second = server.requests[1]["messages"]
    assert _results(server.requests[1])[1] == raised
    pictures = second[-2]
    assert pictures["role"] == "user" and "what the wrist sees" in pictures["content"][0]["text"]
    assert "`cam_left` at the end of the trial; `cam_right` at the end" in pictures["content"][0]["text"]
    assert len(_images(pictures)) == 3 and all(url.startswith("data:image/png;base64,") for url in _images(pictures))
    assert second[-1] == {"role": "user", "content": "Reply 2 of 60. Trials left: 19."}
    assert [tool["function"]["name"] for tool in server.requests[0]["tools"]] == list(spec.TOOL_NAMES)

    # what is kept: every picture as a file under its SHA-256, and the transcript naming it so
    on_disk = _lines(out / "trials.jsonl")
    assert on_disk[1]["program_sha256"] == program.sha256(FIXED) and on_disk[0]["error_full"] == raised["error"]
    assert list(on_disk[0]["pictures_sha256"]) == ["picture 1", "cam_left", "cam_right"]
    for digest in on_disk[0]["pictures_sha256"].values():
        assert hashlib.sha256((out / "images" / f"{digest}.png").read_bytes()).hexdigest() == digest
    transcript = _lines(out / "transcript.jsonl")
    assert [entry["request"] for entry in transcript] == [1, 2, 3, None]
    kept = _images(transcript[1]["messages"][-2])
    assert kept == [f"sha256:{digest}" for digest in on_disk[0]["pictures_sha256"].values()]
    assert "base64" not in (out / "transcript.jsonl").read_text()
    assert [request["request"] for request in report["requests"]] == [1, 2, 3]
    assert all(request["model_time_s"] >= 0 and request["cost_usd"] is None for request in report["requests"])


def test_the_first_request_describes_the_program_the_station_and_the_job_of_layout_0(serve, tmp_path):  # noqa: F811
    server = serve(_replies(tool_calls(("submit", {}))))
    _develop(tmp_path, server, "--max-replies", "12", "--max-trials", "5")
    system, opening = (message["content"] for message in server.requests[0]["messages"])
    assert "def run(robot, instruction)" in system and "2 practice layouts of the station, numbered 0 to 1" in system
    assert "at most 12 replies and at most 5 trials" in system and "cost" not in system
    instruction = sample_scene(TASK, episode_seed(PUBLIC_MASTER, "public", 30)).instruction
    assert opening.endswith(instruction)
    for said in ("`robot.move_pose(", "`cam_left`", "numpy.fft", "Universal Robots UR10e", "budget_exhausted"):
        assert said in opening
    for unsaid in ("run_code", "finish", "Your tools", "\u2014"):
        assert unsaid not in opening, unsaid


def test_the_cost_budget_ends_the_session_and_the_reply_that_passed_it_is_not_carried_out(serve, tmp_path):  # noqa: F811
    server = serve(_replies(*SESSION))
    server.usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}}
    prices = ["--price-in", "10", "--price-out", "50", "--price-cached-in", "1", "--max-cost-usd", "0.02"]
    report = _develop(tmp_path, server, *prices)
    # one reply: 600 fresh at 10, 400 cached at 1, 100 out at 50, per million
    assert report["requests"][0]["cost_usd"] == pytest.approx(0.0114)
    assert (report["status"], report["counts"]["replies"], report["counts"]["trials"]) == ("cost_budget", 2, 1)
    assert report["counts"]["cost_usd"] == pytest.approx(0.0228) and report["counts"]["cached_prompt_tokens"] == 800
    assert (tmp_path / "session" / "final_program.py").read_text() == FIRST
    assert "cost has passed a limit" in server.requests[0]["messages"][0]["content"]


def test_the_cost_the_api_reports_counts_before_the_prices_given(serve, tmp_path):  # noqa: F811
    server = serve(_replies(*SESSION))
    server.usage = {"prompt_tokens": 3, "completion_tokens": 100, "cost": 0.015}
    report = _develop(tmp_path, server, "--price-in", "10", "--price-out", "50", "--max-cost-usd", "0.02")
    assert [request["cost_usd"] for request in report["requests"]] == pytest.approx([0.015, 0.015])
    assert (report["status"], report["counts"]["cost_usd"]) == ("cost_budget", pytest.approx(0.03))


def test_practice_layouts_among_the_scoring_slots_are_refused_unless_forced(serve, tmp_path):  # noqa: F811
    server = serve(_replies(tool_calls(("submit", {}))))
    with pytest.raises(SystemExit, match="scoring slots 0 to 24"):
        _develop(tmp_path, server, "--first-practice-slot", "24")
    assert not (tmp_path / "session").exists() and server.requests == []
    report = _develop(tmp_path, server, "--first-practice-slot", "24", "--allow-scoring-slots")
    assert report["contract"]["practice_slots"] == [24, 25]


def test_the_reply_and_trial_budgets_hold_and_a_refused_program_uses_no_trial(serve, tmp_path):  # noqa: F811
    refused = "import os\n" + FIXED
    server = serve(
        _replies(
            tool_calls(("write_program", {"source": refused}), ("run_trial", {"layout": 0})),
            tool_calls(
                ("write_program", {"source": FIXED}), ("run_trial", {"layout": 2}), ("run_trial", {"layout": 0})
            ),
            tool_calls(("run_trial", {"layout": 1})),
            (200, {"role": "assistant", "content": "I am done."}),
        )
    )
    report = _develop(tmp_path, server, "--max-trials", "1", "--max-replies", "5")
    assert (report["status"], report["counts"]["replies"], report["counts"]["trials"]) == ("reply_budget", 5, 1)
    first = _results(server.requests[1])
    assert "import of 'os' is not allowed" in first[0]["check"]
    assert (first[1]["failure"], first[1]["trials_left"]) == ("refused", 1) and first[1]["error"] == first[0]["check"]
    assert "whole number from 0 to 1" in _results(server.requests[2])[-2]["error"]
    assert _results(server.requests[3])[-1] == {"status": "error", "error": "no trials left"}
    assert server.requests[4]["messages"][-2] == {"role": "user", "content": spec.NUDGE}


def test_an_api_failure_ends_the_session_as_an_infra_error_and_keeps_the_program(serve, tmp_path):  # noqa: F811
    server = serve(_replies(tool_calls(("write_program", {"source": FIRST})), (400, None)))
    report = _develop(tmp_path, server)
    assert report["status"] == "infra_error" and report["infra_error"].startswith("HTTP 400")
    assert (tmp_path / "session" / "final_program.py").read_text() == FIRST
    with pytest.raises(SystemExit, match="not resumed"):
        _develop(tmp_path, server)


def _exchange(index: int, with_trial: bool) -> list[dict]:
    call = {"id": f"c{index}", "type": "function", "function": {"name": "run_trial", "arguments": '{"layout": 0}'}}
    result = json.dumps({"layout": 0, "passed": False, "failure": "finished_early", "stdout": "x" * 50})
    exchange = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"c{index}", "content": result},
    ]
    picture = {"type": "image_url", "image_url": {"url": f"sha256:{index}"}}
    return exchange + [{"role": "user", "content": [{"type": "text", "text": f"trial {index}"}, picture]}] * with_trial


def test_the_window_keeps_the_last_replies_in_full_and_the_pictures_of_the_last_trials():
    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "o"}]
    messages = head + [message for index in range(6) for message in _exchange(index, True)]
    sent = windowed(messages, 4, 2)
    assert sent[:2] == head
    older = sent[2:6]  # two exchanges, each cut to the call and one line, their pictures gone
    assert [message["role"] for message in older] == ["assistant", "tool"] * 2
    assert "finished_early" in older[1]["content"] and "x" * 50 not in older[1]["content"]
    recent = sent[6:]
    assert [message["content"] for message in recent[2::3]][:2] == [spec.PICTURES_LEFT_OUT] * 2
    assert [message["content"][1]["image_url"]["url"] for message in recent[8::3]] == ["sha256:4", "sha256:5"]
    assert windowed(messages, 8, 3)[2:] != messages[2:] and windowed(messages, 8, 6) == messages


def test_protective_stops_are_counted_once_until_they_are_reset():
    def step(call, status):
        return {"compute_s": 0.0, "call": call, "result": {"status": status}}

    log = [
        step("move_pose", "protective_stop"),
        step("move_pose", "protective_stop"),
        step("reset_protective_stop", "ok"),
    ]
    log += [step("move_pose", "ok"), step("set_gripper", "protective_stop"), {"compute_s": 0.0}]
    assert protective_stops(log) == 2
