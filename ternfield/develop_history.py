"""The stubs that the older exchanges of a program-writing session are cut down to (`develop_general_history`).

An exchange is one reply of the model with the tool results (or the nudge) that answer it. A stub keeps the reply's
tool calls by name with their arguments left out, and each result becomes one line naming the tool and, for
run_trial, `passed` and `failure`.
"""

import json

from ternfield.history import NO_TOOL_CALL

RUN_TRIAL = "run_trial"
ARGUMENTS_LEFT_OUT = json.dumps({"shortened": True})


def _exchanges(messages: list[dict]) -> list[list[dict]]:
    groups = []
    for message in messages:
        if message["role"] == "assistant":
            groups.append([])
        groups[-1].append(message)
    return groups


def _stub_exchange(exchange: list[dict]) -> list[dict]:
    reply, answers = exchange[0], exchange[1:]
    calls = reply.get("tool_calls") or []
    if not calls:
        return [{"role": "assistant", "content": NO_TOOL_CALL}, *answers]
    names = {call.get("id"): str((call.get("function") or {}).get("name")) for call in calls}
    short_calls = [
        {**call, "function": {"name": names[call.get("id")], "arguments": ARGUMENTS_LEFT_OUT}} for call in calls
    ]
    stubs = [{"role": "assistant", "content": None, "tool_calls": short_calls}]
    for message in answers:
        tool = names.get(message.get("tool_call_id"))
        result = json.loads(message["content"])
        short = {"tool": tool, "shortened": True}
        if tool == RUN_TRIAL and "passed" in result:
            short = {"tool": tool, "passed": result["passed"], "failure": result["failure"], "shortened": True}
        stubs.append({**message, "content": json.dumps(short)})
    return stubs
