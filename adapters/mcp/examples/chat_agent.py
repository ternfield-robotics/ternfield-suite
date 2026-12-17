"""An outside agent for one attempt of a Ternfield job: a chat model drives the robot through the MCP server.

python chat_agent.py --task shop_press_start --slot 0 --model MODEL --base-url https://host/v1 --out DIR

The model is asked over the OpenAI-compatible chat completions API with tool calling, in the wire format of the
suite's own client (`ternfield/chat.py`, `ternfield/controllers/llm_agent.py`): POST to `/chat/completions` under
the base URL, the API key from the environment variable `TT1_API_KEY` as a bearer token, tools as function specs,
a tool result as a `tool` message holding its JSON, images in a `user` message after the results of a reply.
The server keeps the cell's clock: the time a reply takes is charged because the next call arrives that much later.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters

from ternfield import history  # the suite's rule for what of a conversation is sent, on plain chat messages

ENDPOINT = "/chat/completions"
API_KEY_ENV = "TT1_API_KEY"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
REQUEST_TIMEOUT_S = 120.0
SYSTEM_TEXT_URI = "ternfield://system-text"
JOB_MESSAGE_URI = "ternfield://job-message"
WINDOW = history.DEFAULT_WINDOW  # the replies sent in full, as the suite does for jobs on the general interface
NUDGE = "Call a tool or call finish."  # the suite's answer to a reply without a tool call
MAX_REPLIES_WITHOUT_CALL = 3
NOT_AN_OBJECT = "the arguments must be a JSON object"
LOG_NAME = "agent_log.jsonl"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the API key to another address, so it is an error instead."""

    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def endpoint_url(base_url: str) -> str:
    url = urllib.parse.urlsplit(base_url)
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOCAL_HOSTS):
        raise SystemExit(f"base URL must use https (plain http only for a local server): {base_url}")
    base_url = base_url.rstrip("/")
    return base_url if base_url.endswith(ENDPOINT) else base_url + ENDPOINT


def complete(url: str, api_key: str, model: str, messages: list[dict], tools: list[dict]) -> tuple[dict, dict, float]:
    """One chat completion: the assistant message, the usage the endpoint reported, and the seconds it took."""
    payload = {"model": model, "messages": messages, "tools": tools}
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    sent = time.perf_counter()
    try:
        with OPENER.open(request, timeout=REQUEST_TIMEOUT_S) as response:
            body = json.loads(response.read())
        message = body["choices"][0]["message"]
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"the model endpoint answered HTTP {error.code}: {error.read().decode(errors='replace')[:500]}"
        )
    except (OSError, ValueError, LookupError, TypeError) as error:
        raise SystemExit(f"no usable answer from the model endpoint: {type(error).__name__}: {error}")
    return message, body.get("usage") or {}, time.perf_counter() - sent


def function_specs(listed) -> list[dict]:
    """The server's tools as the function specs of a chat request."""
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
        for t in listed
    ]


def image_message(caption: str, images) -> dict:
    """The user message that carries the images of a tool result, as the suite words and encodes it."""
    content = [{"type": "text", "text": caption}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": f"data:{image.mime_type};base64,{image.data}"}})
    return {"role": "user", "content": content}


async def carry_out(client: Client, tool_call: dict) -> tuple[dict, dict | None, dict]:
    """One tool call of a reply: the `tool` message that answers it, the message with its images if it has any,
    and the result itself."""
    function = tool_call.get("function") or {}
    answer = {"role": "tool", "tool_call_id": tool_call.get("id")}
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except (TypeError, ValueError):
        arguments = None
    if not isinstance(arguments, dict):  # MCP takes an object only, so this call never reaches the server
        result = {"status": "invalid", "error": NOT_AN_OBJECT}
        return {**answer, "content": json.dumps(result)}, None, result
    blocks = (await client.call_tool(str(function.get("name")), arguments)).content
    result_text, images = blocks[0].text, [block for block in blocks if block.type == "image"]
    pictures = image_message(blocks[1].text, images) if images else None
    return {**answer, "content": result_text}, pictures, json.loads(result_text)


async def resource_text(client: Client, uri: str) -> str:
    return (await client.read_resource(uri)).contents[0].text


def server_parameters(args: argparse.Namespace) -> StdioServerParameters:
    arguments = ["-m", "ternfield_mcp", "--task", args.task, "--slot", str(args.slot), "--out", str(args.out)]
    environment = {name: value for name, value in os.environ.items() if name != args.api_key_env}
    return StdioServerParameters(command=sys.executable, args=arguments, env=environment)


async def run(args: argparse.Namespace, url: str, api_key: str) -> str:
    """Drive the attempt to its end; returns why the agent stopped."""
    args.out.mkdir(parents=True, exist_ok=True)
    async with Client(server_parameters(args)) as client:
        messages = [
            {"role": "system", "content": await resource_text(client, SYSTEM_TEXT_URI)},
            {"role": "user", "content": await resource_text(client, JOB_MESSAGE_URI)},
        ]
        tools = function_specs((await client.list_tools()).tools)  # listed last: the first think time starts here
        requests = without_call = 0
        with open(args.out / LOG_NAME, "a") as log:
            while without_call < MAX_REPLIES_WITHOUT_CALL:
                sent = history.windowed(messages, WINDOW, [], history.GENERAL_SHORTENED_NOTE)
                reply, usage, seconds = await anyio.to_thread.run_sync(complete, url, api_key, args.model, sent, tools)
                tool_calls = reply.get("tool_calls") or []
                requests += 1
                entry = {"request": requests, "wall_s": round(seconds, 3), "tool_calls": len(tool_calls)}
                log.write(json.dumps({**entry, "usage": usage}) + "\n")
                log.flush()
                messages.append(reply)
                if not tool_calls:
                    without_call += 1
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                without_call = 0
                pictures = []
                for tool_call in tool_calls:
                    answer, picture, result = await carry_out(client, tool_call)
                    messages.append(answer)
                    pictures += [] if picture is None else [picture]
                    if result.get("episode_over") or result.get("status") == "episode_over":
                        return f"the attempt ended with the call {tool_call['function']['name']}"
                messages += pictures  # after the results of the reply, as the suite sends them
    return f"{MAX_REPLIES_WITHOUT_CALL} replies in a row without a tool call; the attempt is left unfinished"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True)
    p.add_argument("--slot", required=True, type=int)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path, help="where the server's records and agent_log.jsonl go")
    p.add_argument(
        "--base-url", required=True, help=f"API base, e.g. https://host/v1; {ENDPOINT} is appended if missing"
    )
    p.add_argument("--api-key-env", default=API_KEY_ENV, help="environment variable holding the API key")
    args = p.parse_args()
    if args.api_key_env not in os.environ:
        raise SystemExit(f"the API key is read from ${args.api_key_env}, which is not set")
    print(anyio.run(run, args, endpoint_url(args.base_url), os.environ[args.api_key_env]))


if __name__ == "__main__":
    main()
