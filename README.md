# Ternfield suite

## What the suite measures

The suite measures whether a language model can do a job at a simulated industrial workplace with a robot arm,
given the job in plain words, the robot's cameras and the robot's own state. Nothing is prepared for a job: there
are no taught positions, no object lists and no commands made for a task. An attempt either leaves the workplace
in the state the job asks for or it does not, and the suite reports the share of attempts that do. Five workplaces
are in this release: a CNC mill that the robot tends (`shop`, task version 9), an order picking station (`pick`,
task version 8), a display cooler with a self-closing door that the robot restocks (`fridge`, task version 7), a
bench centrifuge that the robot loads with blood tubes (`lab`, task version 3) and a fry station (`fry`, task
version 3). The simulator is MuJoCo. In `shop`, `pick`, `lab` and `fry` the robot is a Universal Robots UR10e with
a Robotiq 2F-85 gripper. In `fridge` it is two Universal Robots UR5e arms, each with a Robotiq 2F-85 gripper, on a
vertical lift.

## Results so far

![Bar chart of attempts passed on the six shortest jobs, 30 attempts per model. GPT-6.3 Astra 30. Claude Opus 5.6 30. Claude Sonnet 5.6 28. Gemini 4 Neon 27. GPT-6.2 Sol 24. Claude Haiku 5.5 1.](docs/img/six-shortest-jobs-2026-12-23.png)

Eight models have been run on the jobs in code mode: 378 counted attempts as of 23 December 2026, 216 of them
passed. The chart shows the six shortest jobs, the ones that six models have run on all five layouts. The longer
jobs are where attempts fail. "Change the part and restart" has 2 passes in 18 attempts, "Fry one batch" 4 in 25,
"Restock a lane with six cans" 3 in 9 and "Fry two batches with different times" 1 in 6. Not every model has run
every job. A model stops after two jobs in a row without a pass, and the two newest models have run only the
seven shortest jobs.

- Leaderboard, with a page and films for every job: https://www.ternfieldrobotics.com/leaderboard
- Report: https://www.ternfieldrobotics.com/research/job-panel-2026-12/ternfield-workplace-jobs-2026-12.pdf
- Every attempt as one row (model, job, layout, result, calls, time, cost):
  https://www.ternfieldrobotics.com/research/job-panel-2026-12/attempts.csv

![One frame of a film of an attempt. A UR10e arm at a CNC mill, the list of robot calls the model made, and the model's final report.](docs/img/change-the-part-pass.jpg)

A frame from the film of one attempt: GPT-6.3 Astra changing the part at the mill. The right side lists the calls
the model made and its own report at the end. All of this is simulation.

## The robot interface

The code is in `ternfield/general/`. `docs/general-interface.md` has the full description.

**What the model sees.** Colour images of 640 x 480 pixels from the cameras of the workplace: `wrist` on the
gripper, and `cam_left` and `cam_right` in `shop`, `pick` and `lab`; `wrist`, `cam_fryer`, `cam_station` and
`cam_panel` in `fry`; `wrist_left`, `wrist_right`, `head` on the robot and `cam_room` in `fridge`. There is no
depth image. The robot's state: joint angles
and velocities, the pose of the tool centre point, the gripper's opening and whether its drive stalled on an
object, the force and torque at the flange, and whether a protective stop is active. The two-arm robot gives these for each arm, and the height of its lift.
No tool result names an
object or gives the position of one. The system text gives the arm's kinematic table, its limits, and the pose and
focal length of each camera.

**What the model can command.** The mode is chosen with `--mode`. A model run must name one.

| Mode | Tools | How the robot is driven |
|---|---|---|
| `manual` | `get_state`, `get_image`, `move_pose`, `move_joints`, `set_gripper`, `reset_protective_stop`, `wait`, `finish` | Each robot call is a tool. `move_pose` takes a position and a rotation vector of the tool, or 1 to 8 waypoints, on a `linear` or `joint` path. `move_joints` takes six joint angles, or 1 to 8 joint vectors. |
| `code` | `run_code`, `finish` | The model writes Python. The code calls `robot.get_state`, `robot.get_image`, `robot.move_pose`, `robot.move_joints`, `robot.set_gripper`, `robot.reset_protective_stop` and `robot.wait`, and shows images to the model with `show`. |
| `full` | the tools of `manual`, `run_code`, `finish` | Both. |

On the two-arm robot `move_pose`, `move_joints` and `set_gripper` name the arm, `left` or `right`. It has two more
calls: `move_lift` sets the height of the lift, and `move_all` moves both arms and the lift together.

The robot controller does the inverse kinematics and the interpolation of a move. There is no motion planner, no
collision avoidance and no grasp or place routine. `set_gripper` takes an opening of 0 to 85 mm and a force of 20
to 235 N.

With `code` and `full`, one Python interpreter lives for the attempt, so variables stay between calls. It runs in a child
process behind a seccomp filter and has no access to files, the network or the simulator. It may import `math`,
`json`, `itertools`, `functools`, `collections`, `dataclasses`, `typing`, `random`, `statistics` and `numpy`. The
filter needs Linux on x86_64; elsewhere a `code` or `full` run stops with an error.

**The clock.** The workplace has its own clock. It runs during the robot's motions and waits. It also runs while
the model thinks: the time each reply takes to arrive passes at the workplace before the reply's tool calls are
carried out, and so does the time of a failed HTTP try. With `code` and `full`, the time the code computes
between robot calls passes as well. Belts keep running and a tote leaves on time whatever the model does. `--think-time-scale 0`
freezes the workplace during thinking. `--token-rate R` charges each reply its output tokens divided by R in
place of the measured time.

**Context.** Each request carries the system text, the opening message with the job, the last 8 replies with
their results and images in full, and of the 24 replies before those only the time and status of each result.
Nothing older is sent. `--history full` sends the whole conversation and `--history window_M` changes the 8.
There is no note tool.

**Limits.** At most 4 images are sent per reply. A `wait` lasts at most 60 s. A `run_code` call may compute for
120 s, motion not counted. It returns the last 4000 characters of its output and the last 1500 characters of a
traceback. Each job has a call limit and a time limit (next section). A `run_code` call counts as one call, and
the robot calls made from code are capped at 10 times the job's call limit per attempt. An attempt ends when the
model calls `finish`, at the call limit or at the time limit.

## The jobs

The `shop_*` jobs are at task version 9, the `pick_*` jobs at 8, the `fridge_*` jobs at 7 and the `lab_*` and
`fry_*` jobs at 3. Runs of different task versions are not comparable. The instructions, scenes and judges are
described in `docs/families/shop.md`, `pick.md`, `fridge.md`, `lab.md` and `fry.md`.

| Job id | What has to be true at the end | Call limit | Time limit |
|---|---|---|---|
| `shop_press_start` | The machine's cycle is running. The emergency stop has not been pressed. | 60 | 900 s |
| `shop_open_door` | The machine door is open (90 % of its travel). The emergency stop has not been pressed. | 80 | 900 s |
| `shop_unload` | The finished part is seated flat in a free pocket of the finished-parts tray. | 150 | 1800 s |
| `shop_change_part` | The finished part is seated in a free pocket of the finished-parts tray, a raw billet is clamped in the vise against the work stop, the door is shut and the next cycle is running. | 400 | 5400 s |
| `shop_belt_10`, `shop_belt_20`, `shop_belt_40`, `shop_belt_80` | The blank that came along the belt is seated flat in a free pocket of the raw-parts tray. The number is the belt's nominal speed in mm/s. | 150 | 900 s |
| `pick_one` | Exactly the one ordered package is in the order carton, inside its walls, below its rim and at rest. The gripper touches no package. Every other package is still in the tote. | 80 | 900 s |
| `pick_order` | As `pick_one`, for an order of three lines and four units out of nine packages. | 250 | 2400 s |
| `pick_pack` | As `pick_order`, for five or six units in a small carton that takes them only side by side. | 250 | 2400 s |
| `pick_dwell_60`, `pick_dwell_120`, `pick_dwell_240` | As `pick_one`. The tote leaves the station after the number of seconds in the job id. | 80 | 240 s, 300 s, 420 s |
| `pick_stream_5`, `pick_stream_10`, `pick_stream_20`, `pick_stream_40` | The one ordered package, taken off a moving belt, is in the order carton as in `pick_one`. The other packages are on the belt or in the returns bin. The number is the belt's nominal speed in mm/s. | 150 | 900 s |
| `fridge_open_hold` | The cooler door has stood open by 80 degrees or more for 20 s without a break and is shut at the end. No unit is on the floor, and no stock in the cooler has fallen over or left its lane. | 50 | 1200 s |
| `fridge_place_one` | One 500 ml bottle from the crate stands upright and at rest in the lane whose label names it, wholly inside the cabinet. The door is shut. No unit is on the floor, and no stock that was in the cooler has fallen over or left its lane. | 85 | 1800 s |
| `fridge_restock_shelf` | As `fridge_place_one`, for six 330 ml cans in one named lane. | 270 | 5100 s |
| `fridge_restock` | As `fridge_place_one`, for twelve units of three products in three named lanes on three shelves. The reference does not finish every public seed slot of this job; see `docs/families/fridge.md`. | 550 | 10200 s |
| `fridge_open_500`, `fridge_open_1000`, `fridge_open_2000` | As `fridge_restock_shelf`. The door has been open by more than 5 degrees for no more than the number of seconds in the job id in total. | 270 | 5100 s |
| `fridge_place_120`, `fridge_place_240`, `fridge_place_480` | As `fridge_place_one`, with the same kind of limit on the time the door is open. | 85 | 1800 s |
| `lab_load_one` | Exactly one tube is in the centrifuge's rotor and it is a gold-top tube. Every other tube is upright in the place it started in. The centrifuge has not been started. | 40 | 480 s |
| `lab_spin_batch` | Every gold-top tube is seated in the rotor and the load is balanced, with balance tubes where needed. Every lavender-top tube is upright in the place it started in. The lid is latched and the run has started with this load. Every tube stands in a rack or in the rotor. | 150 | 1800 s |
| `lab_spin_batch_90`, `lab_spin_batch_150` | As `lab_spin_batch`. The run started within the number of seconds in the job id. | 150 | 1800 s |
| `lab_spin_batch_plain` | As `lab_spin_batch`, on the same scenes. The workplace text says "The tubes" where that of the other jobs says "Blood tubes". | 150 | 1800 s |
| `fry_drop_basket` | The basket of nuggets is in the vat, at rest and not held, with every nugget in the basket and under the oil. Nothing is on the floor. The robot has not been in the oil. | 40 | 480 s |
| `fry_one_batch` | Every nugget lies at rest in the pan labelled NUGGETS, cooked for 180 to 240 s. The basket was drained for at least 5 s and hangs on the rail or rests on top of the fryer, out of the oil, at rest and not held. Nothing is on the floor. The robot has not been in the oil. | 80 | 1000 s |
| `fry_two_batches` | As `fry_one_batch`, for a basket of nuggets and a basket of tenders, the tenders cooked for 300 to 360 s and each piece in its own pan. | 150 | 1800 s |

## Install

The suite needs Python 3.12, [uv](https://docs.astral.sh/uv/) and git.

```sh
uv sync
uv run python -m ternfield.fetch_assets
```

`fetch_assets` clones the UR10e, UR5e and 2F-85 models from MuJoCo Menagerie at a pinned commit into `assets_external/`.
Set `TERNFIELD_ASSETS` to a directory to have them put there and read from there. See `THIRD_PARTY.md` for the
licences.

Environment variables:

| Variable | Purpose |
|---|---|
| `MUJOCO_GL` | Rendering without a display: `osmesa` (software, tested) or `egl` (not tested here). |
| `LD_LIBRARY_PATH` | Only when the OSMesa library is not in a standard place: the directory that holds `libOSMesa.so`. |
| `TERNFIELD_ASSETS` | Optional. Where the Menagerie models are, if not in `assets_external/`. |
| `TERNFIELD_FONTS` | Optional. A directory with `SchibstedGrotesk-Regular.ttf`, `SchibstedGrotesk-SemiBold.ttf` and `IBMPlexMono-Regular.ttf` for the captions of a film. Without it Pillow's built-in font is used. |
| `TT1_API_KEY` | The API key for a model run. Another variable can be named with `--api-key-env`. |
| `TERNFIELD_API_KEY` | The API key for `ternfield.develop_general` (below). Another variable can be named with `--api-key-env`. |

A reference run of two attempts takes up to about 1 GB of memory. A process that runs `fridge` jobs takes more
with every attempt.

## Run the reference

The reference is a scripted controller. It reads from the simulator where things are, which a model is never
told, and acts through the same tools. It shows that a job can be done within its limits.

```sh
export MUJOCO_GL=osmesa
uv run python -m ternfield.validate runs/check --tasks shop_open_door pick_one --only reference --episodes 2 --workers 1
```

This runs the reference on public seed slots 0 and 1 of each job and writes one directory per job under
`runs/check/` and a table in `runs/check/SUMMARY.md`. One job on its own:

```sh
uv run python -m ternfield.run --task pick_one --interface agent --controller reference --episodes 2 --out runs/pick_one-reference
```

## Run a model

The model is called through an OpenAI-compatible chat completions endpoint with tool calls.

```sh
export TT1_API_KEY=...
uv run python -m ternfield.run --task shop_open_door --interface agent --controller llm --mode code \
    --model MODEL_ID --base-url https://HOST/v1 --episodes 10 --out runs/shop_open_door-code
```

`--episodes 10` runs public seed slots 0 to 9. `--slots A-B` runs a range. `--concurrency N` runs N attempts side
by side. `--extra-body JSON` merges a JSON object into every request. The report is written after every attempt,
and the same command run again continues an interrupted run. An attempt whose requests fail after `--max-tries`
HTTP tries is recorded as an infrastructure error, is not counted, and is retried by the next run of the command.

In the release tree this command was run only with one attempt against a closed local port, where it stops at the
first request and records an infrastructure error. The reference runs of the release tree and of the tree it was
cut from were compared on public seed slots 0 and 1 of every job and are identical.

## Run a program written beforehand

`--mode program` runs one Python file that defines `run(robot, instruction)` with no model there: the file drives
the robot through the same sandbox and the same calls as the code of the mode `code`.

```
uv run python -m ternfield.run --task lab_load_one --interface agent --controller program --mode program \
    --program-file examples/program_general_lab_load_one.py --slots 0-24 --out runs/lab-program
```

`python -m ternfield.develop_general` has a model write such a file in one conversation, with trials on practice
layouts. Both are described in `docs/general-interface.md`.

## Driving the robot from another agent harness

`adapters/mcp` serves the robot calls of one job as Model Context Protocol tools, so an agent harness outside the
suite can make an attempt that the suite times and judges. `adapters/harbor` writes a job as a task directory in
the Harbor format on top of that server. The Harbor task has not been built or run in a container yet; its README
lists what was tested.

## Replay and film an attempt

A run directory holds every tool call of every attempt. A replay simulates an attempt again from its record and
compares the outcome and the trajectory hash. It calls no model and runs no model-written code.

```sh
uv run python -m ternfield.replay runs/pick_one-reference --slots 0
uv run python -m ternfield.replay runs/pick_one-reference --slots 0 --video pick_one-0.mp4 --video-speed 4 --video-label "reference"
```

The film shows the workplace, the images the controller asked for, and the list of its actions
on the workplace clock with their arguments and statuses. Thinking time appears in the list as an action.

## Scoring

An attempt is judged from the state of the simulated workplace shortly after it ends. The verdict is pass or
fail. A failed attempt gets a failure category and a diagnosis code, for example `door_not_open` or
`order_incomplete`. The model is never shown the judge's checks.

Each run directory holds:

- `report.json`: the contract of the run (suite version, task and task version, mode, seed commitment,
  model settings, a hash of the source) and one record per attempt with `success`, `failure_category`,
  `diagnosis`, `tool_calls`, `sim_time`, `think_time_s`, `robot_time_s`, the judge's metrics and a trajectory
  hash;
- `trajectories.jsonl`: every tool call with its arguments and result;
- `transcripts.jsonl` for model runs: the conversation, with images kept as hashes.

```sh
uv run python -m ternfield.summary runs/check
uv run python -m ternfield.compare runs/a/report.json runs/b/report.json
```

`summary` prints a table with the success count, rate and 95 % Wilson interval of every run under a directory.
`compare` gives the paired difference of two runs of the same job on the same seeds.

## Held-out seeds

Held-out seeds are not in this repository. To have a model scored on them, write to colin@ternfieldrobotics.com.

## Tests

Run the test files one at a time. All of them in one process need more memory than a small machine has. The
largest, `tests/test_fridge.py`, takes about 2 GB. The tests marked `slow` are left out of this run;
`uv run pytest -q -m slow tests/test_shop.py` runs those of one file.

```sh
for f in tests/test_*.py; do uv run pytest -q "$f" || break; done
```

## Limits

- Everything is simulated. No result here has been checked on a real robot.
- All bodies are rigid. Packages, cartons, tubes, baskets and belts do not deform. The cut in the mill is not
  simulated, the centrifuge's rotor is not spun, and the oil in the fryer is not a fluid.
- The robot has one arm, or in `fridge` two, each with one two-finger gripper. Its fingers stay parallel and cannot
  fold around a part.
- Contact: the arm is driven by position drives and gives roughly 5 to 8 N per mm against a hard stop. A move that
  meets something ends `blocked` or in a protective stop.
- Protective stop: the arm stops when it presses on anything with more than 150 N, or when a joint is held 0.2 rad
  off its path. After a stop for contact force the controller takes the arm back along the way it came until
  nothing presses on it with more than that, and holds it there. It moves again after `reset_protective_stop`,
  which takes 5 s.
- The cameras are ideal: no blur, no delay, no noise. An image takes no workplace time.
- The gripper's speed against force and the give of its linkage are not modelled.
- `docs/general-interface.md` and the five pages under `docs/families/` list further known limits.

## Known leftovers

The core package still carries modules from earlier tabletop jobs that the released families import at load time. They are not registered as jobs in this release. The `--controller` option also lists baselines written for those jobs; on the released jobs use `reference` or a model.

## Licence

MIT. See `LICENSE`. Third-party material is listed in `THIRD_PARTY.md`.

## Contact

colin@ternfieldrobotics.com
