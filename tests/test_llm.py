"""The llm controller against a scripted local chat-completions server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ternfield import chat
from ternfield import run as run_module
from ternfield.record import load_report
from ternfield.summary import build_summary


def tool_calls(*calls):
    """A 200 response whose assistant message calls the given (name, arguments) tools."""
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            for i, (name, arguments) in enumerate(calls)
        ],
    }
    return 200, message


def text(content):
    return 200, {"role": "assistant", "content": content}


class FakeServer:
    """Answers every request with `script(request_body)` -> (status, assistant message)."""

    def __init__(self, script):
        self.script = script
        self.requests = []
        self.headers = []
        self.usage = {"prompt_tokens": 100, "completion_tokens": 7}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                fake.headers.append(self.headers)
                status, message = fake.script(body)
                payload = {"error": "scripted failure"}
                if status == 200:
                    payload = {
                        "model": "fake-model-001",
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": fake.usage,
                    }
                data = json.dumps(payload).encode()
                self.send_response(status)
                if 300 <= status < 400:
                    self.send_header("Location", message)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.headers.append(self.headers)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def serve(monkeypatch):
    """Start a fake server for a script; backoff waits are recorded instead of slept."""
    monkeypatch.setenv("TT1_API_KEY", "test-key")
    waits = []
    monkeypatch.setattr(chat.time, "sleep", waits.append)
    servers = []

    def start(script):
        servers.append(FakeServer(script))
        servers[-1].waits = waits
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def run_llm(server, out, *extra):
    argv = ["--task", "shop_press_start", "--interface", "agent", "--controller", "llm", "--mode", "manual", "--model", "fake-model"]
    argv += ["--base-url", server.url, "--episodes", "1", "--out", str(out), *extra]
    return run_module.run(run_module.parser().parse_args(argv))


def test_default_request_sends_no_sampling_settings_and_custom_auth_header(serve, tmp_path):
    server = serve(lambda request: tool_calls(("finish", {})))
    run_llm(server, tmp_path / "run", "--auth-header", "x-api-key", "--auth-prefix", "")
    assert "temperature" not in server.requests[0] and "max_tokens" not in server.requests[0]
    assert server.headers[0]["x-api-key"] == "test-key"


def test_rate_limit_is_retried_with_backoff(serve, tmp_path):
    replies = [(429, None), (503, None), tool_calls(("finish", {}))]
    server = serve(lambda request: replies.pop(0))
    report = run_llm(server, tmp_path / "run")
    assert report["infra_errors"] == [] and report["episodes"][0]["api_requests"] == 3
    assert server.waits == [1.0, 2.0]


def test_permanent_server_error_is_an_infra_error_and_reruns_on_resume(serve, tmp_path):
    broken = serve(lambda request: (500, None))
    report = run_llm(broken, tmp_path / "run")
    assert report["episodes"] == [] and len(broken.requests) == 6
    assert broken.waits == [1.0, 2.0, 4.0, 8.0, 16.0]
    (error,) = report["infra_errors"]
    assert error["slot"] == 0 and "HTTP 500" in error["infra_error"] and error["api_requests"] == 6
    assert "| 0/0 | - | - | - | - | - | - (plus 1 infra_error, not counted) |" in build_summary(tmp_path)

    # Same contract (the host is part of it), so the script changes rather than the server.
    broken.script = lambda request: tool_calls(("finish", {}))
    report = run_llm(broken, tmp_path / "run")
    assert report["infra_errors"] == [] and [e["slot"] for e in report["episodes"]] == [0]
    assert load_report(tmp_path / "run")["totals"]["api_requests"] == 1


def test_client_error_is_not_retried(serve, tmp_path):
    server = serve(lambda request: (400, None))
    report = run_llm(server, tmp_path / "run")
    assert len(server.requests) == 1 and "HTTP 400" in report["infra_errors"][0]["infra_error"]
    assert "scripted failure" in report["infra_errors"][0]["infra_error"]


def test_redirect_is_not_followed_so_the_key_stays_with_the_configured_host(serve, tmp_path):
    elsewhere = serve(lambda request: text("should never be asked"))
    server = serve(lambda request: (302, elsewhere.url + "/chat/completions"))
    report = run_llm(server, tmp_path / "run")
    assert len(server.requests) == 1 and elsewhere.headers == []
    assert "HTTP 302" in report["infra_errors"][0]["infra_error"]


@pytest.mark.parametrize("base_url", ["http://api.example.com/v1", "ftp://127.0.0.1/v1"])
def test_plain_http_is_refused_except_for_a_local_server(base_url):
    with pytest.raises(ValueError, match="https"):
        chat.ChatClient(base_url=base_url, model="m", api_key="k")
    chat.ChatClient(base_url="http://localhost:8000/v1", model="m", api_key="k")
    chat.ChatClient(base_url="https://api.example.com/v1", model="m", api_key="k")


def test_request_without_tools_leaves_the_field_out(serve):
    server = serve(lambda request: text("hello"))
    client = chat.ChatClient(server.url, "fake-model", "test-key")
    message, latency = client.complete([{"role": "user", "content": "hi"}], [], chat.new_stats())
    assert message["content"] == "hello" and latency > 0
    assert "tools" not in server.requests[0]
