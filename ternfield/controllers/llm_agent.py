"""Drive an AgentSession with a chat model through function calling."""

import base64
import hashlib
import json
import time
from dataclasses import dataclass

from ternfield import history
from ternfield.agent import AgentSession
from ternfield.agent_spec import TOOL_SPECS, base_prompt, family_prompt, token_rate_prompt, tool_specs
from ternfield.chat import ChatClient, InfraError, new_stats

NUDGE = "Call a tool or call finish."
FAILED_ATTEMPT_TIME = ("charged", "excluded")
NO_TOKEN_COUNT = "the reply carried no output token count, which the token-rate clock charges by"


@dataclass(frozen=True)
class TokenRate:
    """The token-rate clock: a reply is charged for its length, not for the time it took to arrive."""

    tokens_per_s: float
    first_token_delay_s: float = 0.0

    def seconds(self, output_tokens: int) -> float:
        return self.first_token_delay_s + output_tokens / self.tokens_per_s


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def system_prompt(
    observation_mode: str, token_rate: TokenRate | None = None, task: str | None = None, mode=None
) -> str:
    """The system prompt of a run; with `task`, followed by the paragraph of the task's registered family."""
    if token_rate is None:
        prompt = base_prompt(task, observation_mode, mode)
    else:
        prompt = token_rate_prompt(observation_mode, token_rate.tokens_per_s, token_rate.first_token_delay_s, task)
    return prompt + family_prompt(task, observation_mode)


def opening_message(session: AgentSession, token_rate: TokenRate | None, stated_reply_time_s: float | None) -> str:
    opening = f"Instruction: {session.scene.instruction}\nTool call budget: {session.budget}."
    if session.time_limit_s is not None:
        opening += f"\nTime limit: {session.time_limit_s:g} s of simulated time."
        if token_rate is None:
            opening += f"\nThink time scale: {session.think_time_scale:g}."
    if stated_reply_time_s is not None:
        opening += f"\nYour replies in this run have taken about {stated_reply_time_s:g} seconds each."
    return opening


def prompt_digests(
    observation_mode: str, token_rate: TokenRate | None = None, task: str | None = None, mode=None
) -> dict:
    """What the model is told, pinned in the run contract."""
    specs = TOOL_SPECS if task is None else tool_specs(task, mode)
    return {
        "system_prompt_sha256": _sha256(system_prompt(observation_mode, token_rate, task, mode).encode()),
        "tool_specs_sha256": _sha256(json.dumps(specs, sort_keys=True).encode()),
    }


def _arguments(raw):
    """Parsed tool arguments; anything unparseable is passed on for the session to reject."""
    try:
        return json.loads(raw or "{}")
    except (TypeError, ValueError):
        return raw


def _image_message(images: dict[str, bytes], tool: str | None, logged: bool) -> dict:
    """User message carrying the camera images of an observe result (`tool` None) or those `tool` returned; the
    logged form holds their SHA-256 instead of the bytes."""
    content = [{"type": "text", "text": history.image_caption(list(images), tool)}]
    for png in images.values():
        url = f"sha256:{_sha256(png)}" if logged else "data:image/png;base64," + base64.b64encode(png).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}


def _closed(stats: dict) -> dict:
    """The statistics as they go into the episode record."""
    failed = any(not attempt["returned"] for attempt in stats["attempts"])
    return {**stats, "retry_wait_s": round(stats["retry_wait_s"], 3), "had_failed_attempts": failed}


def run_llm(
    session: AgentSession,
    client: ChatClient,
    failed_attempt_time: str = "charged",
    history_option: str = history.FULL,
    token_rate: TokenRate | None = None,
    stated_reply_time_s: float | None = None,
) -> tuple[dict, list[dict], str | None]:
    """One conversation for one episode.

    Returns the usage statistics, the message transcript (images as SHA-256) and,
    when the API failed for good, the error text; the episode is then unfinished.

    The latency of every completion is charged to the session as think time
    before that reply's tool calls run. The tool calls of one reply then run
    back to back with no think time between them, so a model that plans several
    calls ahead in one reply loses less time than one that asks after each call.

    With `failed_attempt_time="charged"` and the clock running, the time of every
    attempt that failed before the reply came (an HTTP error, a timeout, a broken
    connection) is charged in the same way, one think entry per attempt, so a
    reply that only arrived on a second try costs what the controller waited
    for it. The waits between attempts are never charged. `"excluded"` charges
    the returned attempt alone, as tt1-0.3 did.

    With `token_rate` the clock is charged by the length of a reply instead:
    the first-token delay plus the reply's output tokens, as the API counted
    them, divided by the rate. The measured latency is recorded and moves
    nothing, failed attempts carry no tokens and charge nothing, and a reply
    without a token count ends the episode as an API failure. The think entry
    then also holds the token count and the measured seconds.

    `stated_reply_time_s` adds a line to the opening message that tells the
    model how long its replies take; nothing else depends on it.

    `history_option` says how much of the conversation each request carries
    (see `ternfield.history`); the transcript always holds all of it.
    """
    window = history.parse(history_option)
    latest_observe = []
    if failed_attempt_time not in FAILED_ATTEMPT_TIME:
        raise ValueError(f"failed_attempt_time must be one of {FAILED_ATTEMPT_TIME}")
    started = time.perf_counter()  # only the origin of the attempts' start_s; never charged to the clock
    if token_rate is not None and session.think_time_scale != 1:
        raise ValueError("the token-rate clock needs a session with think_time_scale 1")
    stats = {**new_stats(), "latencies_s": []}
    if token_rate is not None:
        stats["reply_output_tokens"] = []
    messages = [
        {"role": "system", "content": system_prompt(session.observation_mode, token_rate, session.task, session.mode)},
        {"role": "user", "content": opening_message(session, token_rate, stated_reply_time_s)},
    ]
    transcript = list(messages)
    tools = [{"type": "function", "function": spec} for spec in tool_specs(session.task, session.mode)]
    general = session.family is not None and session.family.general
    shortened_note = history.GENERAL_SHORTENED_NOTE if general else history.SHORTENED_NOTE

    def say(message: dict, logged: dict | None = None) -> None:
        messages.append(message)
        transcript.append(logged or message)

    while not session.done:
        earlier = len(stats["attempts"])
        try:
            sent = messages if window is None else history.windowed(messages, window, latest_observe, shortened_note)
            reply, latency = client.complete(sent, tools, stats, started)
        except InfraError as error:
            return _closed(stats), transcript, str(error)
        stats["latencies_s"].append(round(latency, 3))
        if token_rate is not None:
            output_tokens = stats["reply_output_tokens"][-1]
            if output_tokens is None:
                return _closed(stats), transcript, NO_TOKEN_COUNT
            session.think(
                token_rate.seconds(output_tokens),
                {"output_tokens": output_tokens, "wall_s": stats["latencies_s"][-1]},
            )
        else:
            if failed_attempt_time == "charged" and session.clock_running:
                for attempt in stats["attempts"][earlier:-1]:
                    session.think(attempt["seconds"])
            session.think(stats["latencies_s"][-1])
        say(reply)
        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            session.call(None, {})
            say({"role": "user", "content": NUDGE})
            continue
        pictures = []  # (images, tool) of every result that had any; tool None: of an observe result
        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            name = str(function.get("name"))
            result = session.call(name, _arguments(function.get("arguments")))
            observed = "instruction" in result  # only an observe result carries it
            if "images" in result:
                pictures.append((result.pop("images"), None if observed else name))
            say({"role": "tool", "tool_call_id": tool_call.get("id"), "content": json.dumps(result)})
            if observed:
                latest_observe = [messages[-1]]
        latest = max((i for i, (_, tool) in enumerate(pictures) if tool is None), default=None)
        for index, (images, image_tool) in enumerate(pictures):
            say(_image_message(images, image_tool, logged=False), _image_message(images, image_tool, logged=True))
            if index == latest:  # they belong to the latest observe result
                latest_observe.append(messages[-1])
    return _closed(stats), transcript, None
