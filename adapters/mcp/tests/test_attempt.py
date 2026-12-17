"""The attempt without a server, on a clock the test sets."""

import json

import pytest
from conftest import SLOT, TASK
from ternfield_mcp.attempt import Attempt

from ternfield.agent import THINK_ENTRY
from ternfield.tasks import TASKS

INCOMPLETE_KEYS = (
    "task", "task_version", "split", "slot", "started_at", "reason", "tool_calls", "invalid_calls", "sim_time_s",
    "think_time_s",
)  # fmt: skip


def test_an_attempt_left_before_its_end_is_recorded_as_incomplete(tmp_path):
    attempt = Attempt(TASK, SLOT, "public", None, tmp_path)
    attempt.call("get_state", {})
    attempt.call("wait", {"seconds": "long"})
    attempt.close()
    incomplete = json.loads((tmp_path / "incomplete.json").read_text())
    assert (incomplete["task"], incomplete["split"], incomplete["slot"]) == (TASK, "public", SLOT)
    assert (incomplete["tool_calls"], incomplete["invalid_calls"]) == (2, 1)
    assert incomplete["reason"] == "the harness closed the connection before the attempt ended"
    assert set(incomplete) == set(INCOMPLETE_KEYS)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["incomplete.json"]  # not judged, no run records


def test_an_attempt_that_ended_is_not_recorded_as_incomplete(tmp_path):
    attempt = Attempt(TASK, SLOT, "public", None, tmp_path)
    attempt.call("finish", {"message": "Nothing done."})
    attempt.close()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["report.json", "reward.json", "trajectories.jsonl"]


@pytest.mark.slow
def test_think_time_beyond_the_time_limit_ends_the_attempt(tmp_path):
    now = [0.0]
    attempt = Attempt(TASK, SLOT, "public", None, tmp_path, clock=lambda: now[0])
    limit = TASKS[TASK].time_limit_s
    attempt.tools_listed()
    now[0] += 3.0
    assert attempt.call("get_state", {})["time_s"] == pytest.approx(3.0, abs=0.05)  # the first call's think time
    now[0] += limit + 100.0
    late = attempt.call("get_state", {})
    attempt.close()
    assert late["status"] == "episode_over" and "time_limit" in late["error"]
    reward = json.loads((tmp_path / "reward.json").read_text())
    assert (reward["reward"], reward["end_reason"], reward["tool_calls"]) == (0, "time_limit", 1)
    assert reward["sim_time_s"] == pytest.approx(limit, abs=2.0)
    assert [call["tool"] for call in attempt.session.calls] == [THINK_ENTRY, "get_state", THINK_ENTRY]
