"""The server over stdio against the suite's own manual mode, for shop_press_start on public slot 0."""

import json
import socket
import subprocess
import sys
import time

import anyio
import pytest
from conftest import SLOT, TASK, connect, result_json, server_arguments, server_environment, suite_side
from mcp import Client

from ternfield import replay
from ternfield.agent import THINK_ENTRY
from ternfield.record import load_report, load_trajectory
from ternfield.seeds import PUBLIC_MASTER
from ternfield.tasks import TASKS

pytestmark = pytest.mark.anyio
PNG_SIGNATURE = "iVBORw0KGgo"  # how the base64 of every PNG starts


async def test_tools_and_texts_are_the_suites(tmp_path, manual_mode):
    async with connect(tmp_path) as client:
        listed = (await client.list_tools()).tools
        offered = [{"name": t.name, "description": t.description, "parameters": t.input_schema} for t in listed]
        assert offered == manual_mode["tools"]
        assert [tool.name for tool in listed][-1] == "finish"
        assert client.instructions == manual_mode["instruction"]
    left = json.loads((tmp_path / "incomplete.json").read_text())  # the client went away without a call
    assert left["tool_calls"] == 0 and [path.name for path in tmp_path.iterdir()] == ["incomplete.json"]
    printed = subprocess.run(
        [sys.executable, *server_arguments(tmp_path, "--print-instruction")],
        env=server_environment(), capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert printed.stdout == manual_mode["instruction"] + "\n"
    assert [path.name for path in tmp_path.iterdir()] == ["incomplete.json"]  # printing the text leaves no record


async def test_state_and_image_as_in_manual_mode(tmp_path, manual_mode):
    async with connect(tmp_path) as client:
        state = result_json(await client.call_tool("get_state", {}))
        assert sorted(state) == manual_mode["state_keys"]
        assert (state["status"], state["calls_used"], state["calls_allowed"]) == ("ok", 1, TASKS[TASK].tool_budget)
        camera = (await client.list_tools()).tools[1].input_schema["properties"]["camera"]["enum"][0]
        result = await client.call_tool("get_image", {"camera": camera})
        text, caption, image = result.content
        assert json.loads(text.text).keys() == {"status", "camera", "time_s"}  # the image itself is not in the JSON
        assert caption.text == f"Image from get_image: {camera}."
        assert (image.type, image.mime_type) == ("image", "image/png") and image.data.startswith(PNG_SIGNATURE)
        invalid = result_json(await client.call_tool("wait", {"seconds": "long"}))
        assert invalid["status"] == "invalid" and "error" in invalid  # the suite's own check, and it counts as a call
        assert result_json(await client.call_tool("get_state", {}))["calls_used"] == 4


async def test_a_pause_between_calls_is_charged_to_the_cell_clock(tmp_path):
    async with connect(tmp_path) as client:
        await client.list_tools()
        first = result_json(await client.call_tool("get_state", {}))["time_s"]
        second = result_json(await client.call_tool("get_state", {}))["time_s"]
        await anyio.sleep(2.0)
        third = result_json(await client.call_tool("get_state", {}))["time_s"]
    without_pause, with_pause = second - first, third - second
    assert without_pause < 0.3
    assert with_pause - without_pause == pytest.approx(2.0, abs=0.3)


async def test_finish_writes_the_records_and_ends_the_attempt(tmp_path):
    async with connect(tmp_path) as client:
        await client.list_tools()
        await client.call_tool("get_state", {})
        last = result_json(await client.call_tool("finish", {"message": "Nothing done."}))
        assert last["status"] == "ok" and last["episode_over"] is True
        refused = result_json(await client.call_tool("get_state", {}))
        assert refused["status"] == "episode_over" and "attempt has ended (finish)" in refused["error"]
    reward = json.loads((tmp_path / "reward.json").read_text())
    assert (reward["reward"], reward["success"], reward["task"], reward["slot"]) == (0, False, TASK, SLOT)
    assert (reward["end_reason"], reward["tool_calls"]) == ("finish", 2)
    assert reward["sim_time_s"] >= 0 and isinstance(reward["metrics"], dict)
    calls = load_trajectory(tmp_path, "agent", SLOT)
    assert [call["tool"] for call in calls] == [THINK_ENTRY, "get_state", THINK_ENTRY, "finish"]  # not the refused call
    assert calls[-1]["args"] == {"message": "Nothing done."}
    report = load_report(tmp_path)
    assert report["contract"]["policy_type"] == "manual" and report["contract"]["think_time_scale"] == 1.0
    replayed = replay.replay_episode(str(tmp_path), report, SLOT, PUBLIC_MASTER)  # the suite's own replay
    assert replay.verify(report["episodes"][0], replayed) == []


async def test_the_tool_call_budget_ends_the_attempt(tmp_path):
    budget = TASKS[TASK].tool_budget
    async with connect(tmp_path) as client:
        for _ in range(budget - 1):
            await client.call_tool("get_state", {})
        assert not (tmp_path / "reward.json").exists()
        assert result_json(await client.call_tool("get_state", {}))["episode_over"] is True
    reward = json.loads((tmp_path / "reward.json").read_text())
    assert (reward["reward"], reward["end_reason"], reward["tool_calls"]) == (0, "budget", budget)


async def test_the_tools_are_served_over_http(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    arguments = server_arguments(tmp_path, "--transport", "http", "--port", str(port))
    server = subprocess.Popen([sys.executable, *arguments], env=server_environment())
    try:
        for _ in range(100):  # until it listens
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        async with Client(f"http://127.0.0.1:{port}/mcp") as client:
            assert [tool.name for tool in (await client.list_tools()).tools][-1] == "finish"
            assert result_json(await client.call_tool("get_state", {}))["calls_used"] == 1
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.mark.slow
async def test_the_reference_passes_the_job_through_the_tools(tmp_path):
    reference = suite_side("reference")
    assert reference["success"]
    async with connect(tmp_path) as client:
        await client.list_tools()
        for call in reference["calls"]:
            await client.call_tool(call["tool"], call["args"])
    reward = json.loads((tmp_path / "reward.json").read_text())
    assert (reward["reward"], reward["success"], reward["end_reason"]) == (1, True, "finish")
    assert reward["tool_calls"] == len(reference["calls"])
