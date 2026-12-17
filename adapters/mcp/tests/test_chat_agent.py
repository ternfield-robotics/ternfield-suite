"""The example agent against a model endpoint faked in the test: no request leaves the machine."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from conftest import SLOT, TASK, server_environment

AGENT = Path(__file__).parents[1] / "examples" / "chat_agent.py"
API_KEY = "test-key-not-for-any-file"
USAGE = {"prompt_tokens": 11, "completion_tokens": 7}


def calling(name: str, arguments: dict, call_id: str) -> dict:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": function}],
    }


def camera_parameter(request: dict) -> tuple[str, str]:
    """The camera argument of get_image and one camera it allows, from the tools of a request."""
    (spec,) = [tool["function"] for tool in request["tools"] if tool["function"]["name"] == "get_image"]
    (name, schema), *_ = [item for item in spec["parameters"]["properties"].items() if "enum" in item[1]]
    return name, schema["enum"][0]


def scripted(request: dict, number: int) -> dict:
    """get_state, get_image, then finish."""
    if number == 0:
        return calling("get_state", {}, "call-0")
    if number == 1:
        name, camera = camera_parameter(request)
        return calling("get_image", {name: camera}, "call-1")
    return calling("finish", {}, "call-2")


def plain_text(request: dict, number: int) -> dict:
    return {"role": "assistant", "content": "I would rather talk."}


def run_agent(out_dir: Path, reply) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """Run the agent against an endpoint that answers with `reply`; returns the process and what the endpoint got."""
    received = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append({"path": self.path, "authorization": self.headers["Authorization"], "body": request})
            message = reply(request, len(received) - 1)
            body = json.dumps({"choices": [{"message": message}], "usage": USAGE}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    endpoint = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    threading.Thread(target=endpoint.serve_forever, daemon=True).start()
    try:
        command = [sys.executable, str(AGENT), "--task", TASK, "--slot", str(SLOT), "--model", "fake-model"]
        command += ["--base-url", f"http://127.0.0.1:{endpoint.server_port}/v1", "--out", str(out_dir)]
        environment = {**server_environment(), "PATH": os.environ["PATH"], "TT1_API_KEY": API_KEY, "NO_PROXY": "*"}
        done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=120)
    finally:
        endpoint.shutdown()
        endpoint.server_close()
    return done, received


def test_scripted_model_finishes_the_attempt(tmp_path, manual_mode):
    done, received = run_agent(tmp_path, scripted)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "report.json").exists() and (tmp_path / "reward.json").exists()
    assert not (tmp_path / "incomplete.json").exists()

    assert [request["path"] for request in received] == ["/v1/chat/completions"] * 3
    assert {request["authorization"] for request in received} == {f"Bearer {API_KEY}"}
    first, second, third = (request["body"] for request in received)
    assert first["model"] == "fake-model"
    assert [message["role"] for message in first["messages"]] == ["system", "user"]
    assert "\n\n".join(message["content"] for message in first["messages"]) == manual_mode["instruction"]
    assert [tool["function"] for tool in first["tools"]] == manual_mode["tools"]

    asked, answered = second["messages"][2:]  # the second request carries the result of the first call
    assert asked["tool_calls"][0]["function"]["name"] == "get_state"
    assert answered["role"] == "tool" and answered["tool_call_id"] == "call-0"
    assert "time_s" in json.loads(answered["content"])

    _, camera = camera_parameter(first)
    answered, pictures = third["messages"][5:]  # the image comes as a user message after the result
    assert answered["role"] == "tool" and "images" not in json.loads(answered["content"])
    caption, image = pictures["content"]
    assert pictures["role"] == "user" and caption == {"type": "text", "text": f"Image from get_image: {camera}."}
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/png;base64,iVBOR")

    log_text = (tmp_path / "agent_log.jsonl").read_text()
    log = [json.loads(line) for line in log_text.splitlines()]
    assert [(entry["request"], entry["tool_calls"], entry["usage"]) for entry in log] == [
        (n, 1, USAGE) for n in (1, 2, 3)
    ]
    assert all(entry["wall_s"] >= 0 for entry in log)
    for path in tmp_path.iterdir():  # neither the key nor a header in any file
        assert API_KEY not in path.read_text() and "Authorization" not in path.read_text(), path.name


def test_three_replies_without_a_call_leave_the_attempt_incomplete(tmp_path):
    done, received = run_agent(tmp_path, plain_text)
    assert done.returncode == 0, done.stderr
    assert len(received) == 3
    assert received[1]["body"]["messages"][-1] == {"role": "user", "content": "Call a tool or call finish."}
    assert (tmp_path / "incomplete.json").exists() and not (tmp_path / "reward.json").exists()
    assert len((tmp_path / "agent_log.jsonl").read_text().splitlines()) == 3
