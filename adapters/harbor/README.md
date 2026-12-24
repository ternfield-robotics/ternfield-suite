# Harbor tasks for the general robot interface

`make_task.py` writes one job of the Ternfield Robotics suite on one public seed slot as a task directory in the
[Harbor](https://github.com/laude-institute/harbor) format. The agent drives the robot through the MCP server of
[`adapters/mcp`](../mcp/README.md), which the task declares over stdio.

If you only want to run the jobs, use the finished set instead: 60 tasks with a prebuilt image, in
[ternfield-harbor](https://github.com/ternfield-robotics/ternfield-harbor) and on the
[Harbor hub](https://hub.harborframework.com/datasets/ternfield/workplace-jobs).

The format was taken from Harbor 0.28.0 (its `examples/tasks/hello-mcp`, `docs-mintlify/tasks/` and
`src/harbor/models/task/config.py`).

```sh
cd adapters/mcp && uv sync && export MUJOCO_GL=osmesa
uv run python ../harbor/make_task.py shop_press_start 0 OUT_DIR
```

## What is written

| file | content |
|---|---|
| `instruction.md` | one sentence that names the MCP server, then the text of `python -m ternfield_mcp --print-instruction` |
| `task.toml` | the MCP server (`[[environment.mcp_servers]]`, stdio, records to `/logs/ternfield`), the agent's timeout, 2 CPUs, 4096 MB, `network_mode = "no-network"`, and the job's name, version, slot and limits under `[metadata]` |
| `environment/Dockerfile` | Python 3.12, `libosmesa6`, `MUJOCO_GL=osmesa`, the suite and the MCP adapter installed with pip, the robot models fetched at the pinned commit |
| `environment/suite/` | a copy of the files the image installs (`ternfield/`, `adapters/mcp/`, `pyproject.toml`, `README.md`, `LICENSE`), as git tracks them; about 7 MB |
| `tests/test.sh` | copies the records to `/logs/verifier/ternfield/` and writes `reward` of `reward.json` to `/logs/verifier/reward.txt`; 0 when there is no `reward.json` (the records then hold `incomplete.json`, or nothing if the server never started) |

The agent's timeout is twice the job's time limit plus 300 s. The cell's clock ends an attempt at the time limit,
and thinking is charged at scale 1, so thinking and moving together last at most the time limit; the simulator's
own computing is not charged and comes on top.

The server does not write into `/logs/verifier` in a Harbor task: Harbor deletes `reward.json` and `reward.txt`
there before it runs the tests, and it accepts only numbers in a `reward.json` of its own.

`examples/shop_press_start-0/` is the task for `shop_press_start` on slot 0, written with `--no-suite`:
`environment/suite/` is left out of git. Write the task again without that flag to get a directory that can be
built.

## What was and was not tested

Tested here:

- `make_task.py` ran for `shop_press_start` slot 0.
- Harbor 0.28.0 from PyPI loaded the written directory: `TaskConfig` accepted `task.toml` (stdio MCP server,
  `no-network`, timeout 2100 s) and `harbor.models.task.task.Task` read the directory.
- `tests/test.sh` ran by hand with its two directories set through `TERNFIELD_RECORDS_DIR` and
  `HARBOR_VERIFIER_DIR`: reward 1 from a `reward.json`, reward 0 with only an `incomplete.json` (copied to the
  verifier directory), reward 0 with no records.
- The MCP server itself has the tests of `adapters/mcp`.

Not tested here, because the machine has no Docker:

- The Dockerfile was never built. The package names (`libosmesa6`, `libgl1`), the pip install of the suite from
  the copy, `python -m ternfield.fetch_assets` during the build and rendering with OSMesa in that image are
  untried.
- No Harbor run was made: not with an agent, and not the verifier step in a container.
- No agent has been connected to the server through Harbor's MCP registration.

## Things to know before a run

- The server runs in the agent's container, so the agent can read the suite's files there, the judge included, and
  can write to `/logs/ternfield`. A run that must rule this out needs the server in a container of its own
  (streamable HTTP, `--transport http`) and the records brought to the verifier; this adapter does not do that.
- With `no-network` an agent that runs inside the container cannot reach a model either. Whoever runs the task
  must decide how the agent reaches its model, for example with Harbor's `allowlist` mode.
- The image build needs the network once, for pip and for the robot models from GitHub.
- An attempt that the agent leaves without `finish` and before a limit is not judged. The server writes
  `incomplete.json` when it shuts down and the task scores 0. Harbor's reward does not tell this from a failed
  attempt; `/logs/verifier/ternfield/incomplete.json` does.
