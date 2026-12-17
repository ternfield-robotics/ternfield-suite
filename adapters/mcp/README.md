# MCP adapter for the general robot interface

Serves the robot calls of one job of the Ternfield Robotics suite as tools of the Model Context Protocol (MCP),
so that an agent harness outside the suite can drive the simulated robot. The suite's own `AgentSession` simulates
the cell, counts the calls, keeps the clock and judges the end state. One server process is one attempt of one job
on one seed slot.

It works for every job on the general interface (families `shop`, `pick`, `fridge`, `lab`, `fry`), the two-arm
robot included: the tools are whatever the suite offers the job in `manual` mode.

Written against the `mcp` Python SDK 2.3.0 on Python 3.12.

## Install and run

```sh
cd adapters/mcp && uv sync
export MUJOCO_GL=osmesa        # camera images are rendered offscreen
uv run python -m ternfield.fetch_assets      # once: the robot models that are not in git
uv run python -m ternfield_mcp --task shop_press_start --slot 0
```

| option | default | meaning |
|---|---|---|
| `--task` | required | a job on the general interface, e.g. `shop_press_start` |
| `--slot` | required | the seed slot: which layout of the job |
| `--split` | `public` | `public` or `hidden`; `hidden` needs `--master-file` |
| `--transport` | `stdio` | `stdio`, or `http` (streamable HTTP at `/mcp`, see `--host` and `--port`) |
| `--host`, `--port` | `127.0.0.1`, `8000` | where the `http` transport listens |
| `--out` | `/logs/verifier` if it exists and can be written, else `./mcp-out` | where the records go |
| `--print-instruction` | | print the text for the model and stop |

`--out` must not already hold an attempt; the server refuses to start if it does.

## What the model is told

`python -m ternfield_mcp --task TASK --slot N --print-instruction` prints the system text of `manual` mode, an
empty line, and the first job message with the instruction and the limits, both made by the suite's own functions
(`llm_agent.system_prompt` and `llm_agent.opening_message`). The server gives the same text as its MCP
`instructions`. Nothing starts a model and no clock runs for this.

A harness that sends the two parts apart, as the suite does (a system message and a first user message), reads
them as the MCP resources `ternfield://system-text` and `ternfield://job-message`. Joined with an empty line they
are the `instructions`. Reading them charges nothing.

## Tools and results

The tool names, descriptions and argument schemas are read from the suite (`agent_spec.tool_specs(task, MANUAL)`)
when the server starts; none is written out here. The server does not check arguments against the schema. Every call goes to
the session, which answers a wrong call with the status `invalid` and counts it, as in the suite.

A tool result holds the suite's result as one text block of JSON. A result with images (`get_image`) has two more
blocks: the caption the suite puts before its images (`Image from get_image: <camera>.`) and the image as MCP
image content (PNG).

## The clock

The rule is the suite's, from `ternfield.controllers.llm_agent.run_llm`: before the tool calls of a reply are
carried out, the time the reply took is charged with `AgentSession.think(seconds)`, at think time scale 1. The
adapter calls the same method:

- For every call, the wall-clock time between handing out the previous result and receiving this call is charged
  with `session.think` before the call runs.
- For the first call, the time counts from the last `tools/list` request before it. That is the nearest thing to
  the moment the suite sends its first request. A client that never lists the tools is charged nothing for its
  first call.
- A call that arrives while another is carried out has waited nothing: calls run one after the other, and the
  wait is measured from the result before it.
- The time the simulator needs to compute is not charged, as in the suite.

The job's time limit and tool-call budget are those of the session and end the attempt exactly as in the suite.
A limit is noticed with a call: when the think time before a call has used up the time limit, that call is refused
and the attempt ends with `end_reason` `time_limit`.

## Records

When the model calls `finish` or a limit ends the attempt, the server writes into `--out`:

- `report.json` and `trajectories.jsonl`, the run directory `python -m ternfield.run` writes (through the suite's
  `make_contract` and `RunRecorder`), with `controller` `mcp` and `policy_type` `manual`. The think entries are in
  the trajectory, so `python -m ternfield.replay OUT --slots N` simulates the attempt again and compares the hash.
- `reward.json`: `reward` (1 or 0), `success`, `task`, `task_version`, `split`, `slot`, `end_reason`,
  `failure_category`, `diagnosis`, `sim_time_s`, `think_time_s`, `robot_time_s`, `tool_calls`, `invalid_calls`,
  `metrics` (the judge's) and `trajectory_sha256`.

Every later call returns `{"status": "episode_over", "error": "the attempt has ended (<end_reason>); ..."}` and is
not recorded.

An attempt the harness leaves without `finish` and before a limit is not judged and gets none of these files: the
suite counts an unfinished episode as unfinished, not as a failure. When the server shuts down (stdio closed, or the
HTTP server stopped) it writes `incomplete.json` instead: `task`, `task_version`, `split`, `slot`, `started_at`,
`reason` ("the harness closed the connection before the attempt ended"), and `tool_calls`, `invalid_calls`,
`sim_time_s` and `think_time_s` so far. It is written even if no call was made, so an attempt that was left can be
told from one that never started. A server that is killed outright writes nothing.

## What differs from the suite's manual mode

- The first think time is measured from `tools/list`, so it holds whatever the harness does between listing the
  tools and the model's first call, not the model's reply time alone.
- The suite runs the tool calls of one reply back to back. MCP does not show where a reply ends, so every gap
  between calls is charged; for calls sent together the gap is a few milliseconds.
- For the same reason the limit of 4 images per reply never applies: each call starts a new count. The tool
  description still states the limit.
- The suite sends a model its last 8 replies in full and shortens older ones. Here the harness decides what the
  model is sent. The system text still has the suite's sentence on this ("What you keep: ..."), because the text
  is printed as the suite makes it.
- The suite sends images in a user message after the tool results of a reply; here they are in the tool result.
- A reply without a tool call counts as an invalid call in the suite. The server never sees such a reply.
- A call after the end returns the suite's status `episode_over` with an added `error` text.
- While the simulator computes, the server answers nothing else. After a long silence the next call first makes up
  the cell time (about 0.1 s of computing per second of cell time on the 3-core machine this was written on).

## Example agent

`examples/chat_agent.py` is one file that drives one attempt with a chat model. It starts the server over stdio,
reads the two resources, lists the tools, and then asks the model and carries out its tool calls until the attempt
ends. It needs the `mcp` SDK and the suite (for `ternfield.history`, the suite's rule for what of a conversation
is sent: the last 8 replies in full, the 24 before as time and status).

```sh
export TT1_API_KEY=...          # or name another variable with --api-key-env
python examples/chat_agent.py --task shop_press_start --slot 0 --model MODEL --base-url https://host/v1 --out DIR
```

The request is the suite's: a POST to `/chat/completions` under `--base-url` (appended if missing) with the key
as a bearer token, tools as function specs, a tool result as a `tool` message with the suite's JSON, images as
`image_url` parts with a PNG data URL in a user message after the results of a reply. As in the suite,
`--base-url` is required and has no environment variable, plain http is accepted for a local address only, and
a redirect is an error. The key is not passed on to the server process. One request is open at a time.

`DIR` gets the server's records and `agent_log.jsonl`: one line per model request with its number, the wall
seconds, the number of tool calls in the reply and the usage the endpoint reported. The agent stops when a result
ends the attempt, or after three replies in a row without a tool call. Then it closes the connection and the
server writes `incomplete.json`.

With this agent the conversation the model sees is the suite's. These differences from `manual` mode remain:

- Think time is the wall-clock gap the server measures, at scale 1: the request time plus a few milliseconds of
  the agent's own work. The suite's options that set think time another way (a token rate, a stated reply time)
  do not exist here.
- The first think time starts at `tools/list`, which the agent sends last before its first request.
- The calls of one reply are carried out one after the other and the few milliseconds between them are charged.
- The limit of 4 images per reply is not applied.
- A reply without a tool call gets the suite's answer "Call a tool or call finish." but is not counted as an
  invalid call and uses none of the tool-call budget. Its time is still charged, with the next call. After three
  such replies in a row the agent stops and the attempt stays incomplete. The suite goes on until a limit ends it.
- Arguments that are not a JSON object cannot be sent over MCP. The agent answers them itself with status
  `invalid`, without `time_s`; the session does not count them.
- Tool calls that follow an ending call in the same reply are not sent. The suite sends them and each gets
  `episode_over`.
- One try per request and no waiting. An error of the endpoint stops the agent and the attempt stays incomplete.
  The suite tries up to 6 times and can charge the time of failed tries.
- No options for temperature, output token limit, extra request fields or another key header.
- No transcript is written, only `agent_log.jsonl`.

## Tests

```sh
cd adapters/mcp && uv run pytest -q              # about 30 s
uv run pytest -q -m slow                         # about 2 min
```

The tests start the server as a process of its own over stdio (one over HTTP) for `shop_press_start` on public
slot 0 and compare it with the suite's manual mode, which `tests/suite_side.py` runs in another process: the
tools and texts, the keys of `get_state`, an image, a 2 s pause on the cell clock, the records after `finish`
(read back with `record.load_trajectory` and replayed with `replay.replay_episode`), the refusal after the end and
the tool-call budget. The slow tests replay the calls of the suite's scripted reference through the MCP tools to a
pass (reward 1), and end an attempt by think time beyond the time limit on a clock the test sets. `incomplete.json`
is tested on an attempt in the test's own process, and for a client that leaves a stdio server without a call.

`tests/test_chat_agent.py` runs the example agent against a model endpoint that the test itself serves on
127.0.0.1: a scripted `get_state`, `get_image` and `finish` to the records, and three replies without a tool call
to `incomplete.json`. It checks what reaches the endpoint: the two texts, the tools, the tool result and the image.

Not covered by these tests: an agent harness other than the example agent, the example agent on a conversation
long enough to be shortened, the `hidden` split, jobs other than `shop_press_start` (the two-arm robot included),
and the `http` transport beyond listing the tools and one call. A model has driven the server only in the run
described in the next section.

## Checked against the suite's own loop

On 2026-12-17 GPT-6.2 Sol ran `shop_press_start` on public slots 0 to 4, one attempt per slot, two ways: in the
suite's `manual` mode, and through this server with `examples/chat_agent.py`. Both sides had the same suite
source, the same system text and job message, and the same first camera image (equal image hash).

| | passes | tool calls per attempt | cell time per attempt |
|---|---|---|---|
| suite, `manual` mode | 5 of 5 | 12 to 16 | 71 to 97 s |
| example agent over MCP | 5 of 5 | 13 to 29 | 82 to 176 s |

In two of the MCP attempts (slots 0 and 4) a press move ended in a protective stop for contact force. The model
reset the stop and pressed again. No attempt on the suite side had a protective stop. Five attempts a side cannot
show whether that difference comes from the adapter or from chance, and one easy job says nothing about the
harder ones.
