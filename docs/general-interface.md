# The general robot interface (G1)

A task family built on G1 gives a model a job in plain words and a robot, and nothing made for the job: no taught
or named poses, no home or park command, no helper for a task or a machine, no list of objects. The code is in
`ternfield/general/`; the first family on it is `shop` (`docs/families/shop.md`). A second robot, with two arms
on a lift, is described under "The two-arm robot on a lift".

## The three modes (`--mode`)

A run on a general family is in one of three modes (`modes.py`). The mode decides which tools the model is
offered and which paragraphs of the system text it gets; the robot calls, their results, the clock, the budgets
and the handling of the conversation are the same in all three.

| Mode | Tools offered | What it is |
|---|---|---|
| `manual` | the robot calls below and `finish` | the model moves the robot call by call |
| `code` | `run_code` and `finish` | the model writes Python, and the Python makes the robot calls |
| `full` | the robot calls, `run_code` and `finish` | both, mixed as the model likes |

`--mode` is required with `--controller llm`. A scripted controller (`reference`, `idle`) runs without it: its
session offers every tool and no mode is recorded; it may be given one, and is then held to that mode's tools.
A call of a tool the mode does not offer is `invalid` and counts. There is no scratchpad on this interface:
what the model wants to keep it writes in its replies, of which the last 8 stay in full.

The words that describe a call are written once (`tools.py`, `dual_tools.py`). In `manual` they reach the model
as the tool descriptions; in `full` likewise, and the system text lists the `robot.` signatures and says that
each does and returns what the tool of the same name does; in `code`, which has no such tools, the system text
carries the descriptions. Everything else in the system text (the robot's frame, the cameras' calibration, the
kinematic table, the protective stop, the clock and the limits, what is kept of the conversation) is the same
text in all three.

## What the model has

Perception is colour images and the robot's own state. There is no depth image.

| Tool | Arguments | Result fields (besides `status` and `time_s`) | Cell time |
|---|---|---|---|
| `get_state` | none | `joints`, `joint_velocities`, `tcp` {`position`, `rotation_vector`}, `gripper` {`opening_mm`, `object_detected`}, `wrench` {`force`, `torque`}, `protective_stop`, `calls_used`, `calls_allowed` | none |
| `get_image` | `camera`: `wrist`, `cam_left` or `cam_right` | one 640 x 480 colour image | none |
| `move_pose` | `position` and `rotation_vector`, or `waypoints` (1 to 8 of them); `path` `linear` or `joint`; `speed` 0.05 to 1 | `joints`, `tcp`; `reason` when `unreachable` or `protective_stop`; `waypoints_completed` when waypoints were given | the motion |
| `move_joints` | `joints`, or `waypoints` (1 to 8 joint vectors); `speed` | as `move_pose` | the motion |
| `set_gripper` | `opening_mm` 0 to 85, `force_n` 20 to 235 | `opening_mm`, `object_detected` | up to 3 s |
| `reset_protective_stop` | none | `protective_stop` | 5 s |
| `wait` | `seconds` up to 60 | | the wait |
| `finish` | `message` | ends the job | none |

Statuses: `ok`; `invalid` (wrong arguments, nothing done, counted as an invalid call); `blocked` (the arm came to
rest short of the goal against something); `protective_stop`; `unreachable` with the reason `out of reach`,
`joint limit` or `singularity on the line`, nothing moved for that target; `image_limit`.

Several tool calls in one reply are carried out one after the other with no thinking time between them. Each
counts one against the call limit, `get_state` and `get_image` included, and so does an invalid one.

## What the controller does inside a move, and what it does not

Inverse kinematics and straight-line or joint-space interpolation happen in the robot controller, as on the real
arm: `move_pose` picks, of the analytic joint solutions for the pose, the one nearest to the present joint angles,
and takes the arm there with the TCP on a straight line (`linear`) or with all joints together (`joint`), on a
minimum-jerk profile within the arm's speed limits. There is no motion planner, no collision avoidance, and no grasp
or place routine. A list of waypoints is the same move repeated; it stops at the first target that is not reached
and counts as one call. The system text says the same in its paragraph "What a move does".

The arm compensates for the weight of what it holds, up to its rated payload (UR10e 12.5 kg, each UR5e of the
two-arm robot 5 kg). How: the controller takes the flange sensor's vertical force for a carried load once it has
stayed steady while the hand travelled 4 mm, and feeds the drives forward for as much of it as the sensor still
reads (`G1Env._compensate`); a force that changes as the hand moves, as from a thing the hand presses or pulls on,
is never taken for weight, so `blocked` and the protective stop come as without a load. `tests/test_payload.py`.

## What a tool result may contain

Nothing in a tool result comes from the simulator's knowledge of the things at the workplace, except rendered
images, the contact forces on the robot itself (the flange sensor's `wrench`, with noise; the protective stop above
150 N or when a joint is held 0.2 rad off its path) and the gripper's own stall (`object_detected`: the finger drive
came to rest more than 3 mm short of the commanded opening). No tool result and no line of the system text names an
object or gives a position of one. `tests/test_general.py` holds the checks.

## How the gripper knows its opening

As on the real 2F-85, from its motor and nothing else. `opening_mm` is the finger drive's position, given as the
opening that position has with the fingers parallel and nothing between them (the table `DRIVE_RAD` in `env.py`,
measured on the model). `object_detected` is true when the drive stalled on its way to a commanded opening, closing
or opening, and has stood more than 3 mm from it ever since. Once the drive has been at the commanded opening, nothing that pushes
or pulls a finger from outside counts as an object until the next `set_gripper`. Where the pads really are is not
measured.

- The pads stay parallel. Each finger is a parallelogram, as in the URDF that Menagerie's model was made from
  (ros-industrial/robotiq, `robotiq_arg2f_85`): the inner link turns with the drive and the fingertip turns back
  by as much. Menagerie's free joint in each finger, which let a few newtons along a finger fold the fingertip, is
  taken out (`_hand_spec` in `model.py`). Measured pad tilt against the hand: 0.00 degrees through the stroke with
  no load; 0.03, 0.05 and 0.07 degrees with the closed tips pressed on a surface with 50, 80 and 113 to 122 N
  (the arm's protective stop comes before 150 N, as the surface's friction adds to the load); 0.02 degrees with
  150 N along each finger on the hand alone.
- There is no encompassing grip: the real 2F-85's fingers can fold around a part that touches them below the pads.
  The model's cannot, whatever they touch.
- The reading is at most about 0.4 mm below the width of what is held, the more the harder the grip: 75.1, 74.9,
  74.8 and 74.7 mm at 20, 70, 150 and 235 N on the 75 mm billet (the pads really 75.1 to 74.8 mm apart); 19.9,
  19.9, 19.8 and 19.7 mm on the 19.9 mm door handle, and 19.6 to 19.9 mm with the handle 13 mm either way along
  the pads. The pads press with 2 to 3 N more than commanded (23, 73, 152 and 238 N on the billet).
- Outside force does not move the drive. When the drive has stopped getting nearer to the commanded opening, there
  or on something in its way, a constraint holds it where it stands (`_drive` in `env.py`), standing for the screw
  of the real drive. The maker writes that "the gripper is self-locking"
  (https://blog.robotiq.com/knowledge/order-preparation-application-with-robotiq-components). 150 N on a pad of a gripper at 40 mm, outward or inward, moves the drive by 0.0002 rad and that
  pad by 0.1 mm; the reading stays 40.0 with no object. The hold is off while the fingers move and for the first
  0.1 s of a stall: then only the motor's force holds the drive (what a larger force does in that time is not
  measured).
- The motor goes on pressing while the screw holds (an assumption about the real gripper). When what the drive
  stalled on is gone, so that the hold alone takes more than half of the motor's force, the hold lets go and the
  drive runs on to the commanded opening: a part pulled out of the grip is reported lost. The half is a choice,
  not a maker's figure. One effect: a pull on a lightly held part along the fingers lets the drive follow and the
  grip tighten (22 to 45 N a pad under a 60 N pull on a 20 N grip).
- The motor presses with the commanded force only when the commanded opening is far enough below the width of
  what is gripped: 2.4 mm at 235 N and in proportion below that (from the drive's gain; not measured). Nearer than
  that it presses with less.
- A held part still slips: the 1 kg billet held with 20 N stays under a 60 N pull along the fingers and is pulled
  out by 150 N; held with 235 N it stays under 150 and 300 N.
- A finger that closes on the top of something slides across it and the gripper closes: about 0 mm, no object.
- As nothing folds, pressing a held part or the fingertips hard on a surface now loads the arm: a held billet
  lowered 4 mm below its seat ends the move `blocked` at about 30 N and can be let go there; 20 mm below ends in
  a protective stop, under which `set_gripper` does nothing.
- A `set_gripper` cut short by a protective stop is given up: the commanded opening becomes the one the drive
  had reached, the fingers hold there, and the gripper reports no object.
- Until task version 2 of `shop` the opening was the distance between the pad centres.
- From the maker's instruction manual for the 2F-85 on UR arms (section 5.2,
  https://assets.robotiq.com/website-assets/support_documents/document/2F-85_2F-140_UR_PDF_20210623.pdf): grip
  force 20 to 235 N, position resolution 0.4 mm, smallest diameter for an encompassing grip 43 mm. The model takes
  the force range from there. It reports the opening to 0.1 mm, finer than the real resolution, and it cannot make
  an encompassing grip.
- Not modelled: the 2F-85's speed against force and the give of the real linkage. In the model the bar from the driver link to the fingertip has no joint of its own;
  its pin sits up to 0.6 mm off the fingertip's in the pictures.

## System text

`ternfield/general/text.py` builds it: the opening, the robot (kinematic table, limits, tool frame, gripper), what a
move does, the cameras with their calibration, safety, what is kept of the conversation, and the closing line.
Each stated fact is tested against the simulator: forward kinematics from the stated table against the simulated
TCP for 20 random joint vectors (within 1 mm), joint limits, camera poses and focal lengths.

## Images

Every image a reply's tool calls ask for is sent to the model after the tool results, up to 4 per reply; a further
`get_image` in the same reply returns `image_limit`. Trajectories and transcripts keep each image as its SHA-256,
not as a file.

## Clock, limits, records

The cell's clock runs while the model thinks (think-time scale 1) and nothing is rendered meanwhile. A job ends
at `finish`, at its call limit or at its time limit. Each episode's record has `sim_time`, `think_time_s` and
`robot_time_s` (the rest: motion, waits and the closing moment). The mode is recorded as `policy_type` (`code`,
`manual` or `full`; `program` for a program written beforehand, below) in the run's contract, in each episode and infra-error record and on each trajectory line; a
scripted run without `--mode` has no such key. `ternfield.summary` prints it in the column `mode` (`-` without
one), and `ternfield.replay` reads it from the contract, so a replay and its film work the same in all three.

## `run_code` (modes `code` and `full`)

The model writes Python when the job arrives, and the Python drives the same robot. Nothing is prepared for a job
here either.

| Tool | Arguments | Result fields (besides `status` and `time_s`) |
|---|---|---|
| `run_code` | `code` | `stdout` (last 4000 characters; `stdout_cut` when cut), `error` (last 1500 characters of the traceback), `robot_calls`, `compute_s`, `shown` (image name and caption), `not_shown`, the attached images |
| `finish` | as above | as above |

Statuses of `run_code`: `ok`, `error`, `timeout`. A protective stop is not one of them: the robot call returns it
to the code and the code goes on.

In the code there are `robot`, `show(image, caption="")` and `print`. `robot` has `get_state`, `get_image`,
`move_pose`, `move_joints`, `set_gripper`, `reset_protective_stop` and `wait`, with the arguments, results and
statuses of the tools of those names: each call is carried out by that tool's handler (`code.py`). `get_image`
returns a numpy uint8 array of shape (480, 640, 3) instead of a result, and raises when it has none to give. The
model sees an image only when the code passes it to `show`: up to 640 x 480, at most 4 per call.

One interpreter lives for the episode, so variables and functions stay between calls. After a `timeout`, or when
the interpreter dies, the next call starts a new one and the result says that the variables are lost.

**Clock and limits.** The clock runs during the robot's motions and the model's thinking as before, and for the
wall-clock time the code computes between its robot calls (times the think-time scale, like thinking). A call may
compute for 120 s, motion not counted. Each `run_code` call is one call of the task's budget; robot calls from
code are capped at 10 times that budget per episode and then return `budget_exhausted`. Once the time limit has
passed, robot calls return `time_limit` and do nothing, and the episode ends when the code returns. Success is
likewise judged when a `run_code` call returns, not in the middle of it.

**Record and replay.** A recorded `run_code` call holds its code, its result and, under `robot_log`, every robot
call with arguments and result, each with the `compute_s` before it, and a last entry with the computing after
the last call. A replay makes the robot calls and lets the recorded seconds pass; it starts no interpreter and
runs no Python. Because computing time is measured, two runs of the same code differ by milliseconds of cell
time; each replays exactly. Episode records add `run_code_calls`, `robot_calls` and `code_compute_time_s`, and
`robot_time_s` leaves the computing out as it leaves the thinking out.

**The sandbox** (`code_child.py`, `interpreter.py`).

- The code runs in a child process started as `python -I -S` with an empty environment and a temporary working
  directory. The child never imports ternfield or mujoco and is told neither task, seed nor scene. `robot` is an
  object without attributes whose methods write the call to a pipe and read the result; the parent checks every
  message as it checks a tool call.
- What closes the system is the kernel: after numpy and the listed modules are loaded, a seccomp filter leaves the
  child 27 system calls (read and write on the pipes it has, memory, time, random bytes, exit). Opening a file,
  a socket, starting or signalling a process and everything else fails with EPERM. The run stops with an error
  where the filter cannot be installed (not Linux on x86_64, or a kernel that refuses it); it never runs code
  without it.
- Limits: 1 GiB of address space, the computing time above, 1 MB of standard error.
- `import` is limited to math, json, itertools, functools, collections (and collections.abc), dataclasses, typing,
  random, statistics and numpy with numpy.linalg, numpy.random and numpy.fft; scipy and OpenCV are not in the
  project's environment and are not offered. The parts of numpy that numpy itself fetches on first use (numpy.ma,
  which percentile, median, quantile and unique load, and numpy.polynomial, strings, char, rec, exceptions and
  dtypes) are loaded before the system is closed; until 2026-12-15 they were not, and those calls raised
  ModuleNotFoundError. `open`, `eval`, `exec`, `compile`, `input`, `dir`, `vars`, `globals`
  and `locals` are removed. This layer gives plain error messages. It is not
  the boundary: Python code can get past it through the object model, and `tests/test_code.py` does so on purpose
  to show that the code then still finds no simulator object in the process and cannot open, list, fork, exec,
  signal or connect.

The scripted proof is `families/shop/code_reference.py`, for `shop_press_start` and `shop_open_door`.

## A program written beforehand (`--mode program`)

A fourth way to run a job, with no model there: one Python file that defines `run(robot, instruction)` runs alone.

    python -m ternfield.run --task lab_load_one --interface agent --controller program --mode program \
        --program-file final_program.py --slots 0-24 --out runs/lab-program

`--controller program` and `--mode program` go together on the tasks of this interface. `program` is not one of
the three modes of a model: it has no system text and is not in `modes.MODES`; `modes.RUN_NAMES` are the values
`policy_type` may have.

- **What runs.** The file is checked before anything starts (`general/program.py`: it parses, defines `run` with two
  parameters, imports only what the sandbox allows; anything else is left to the sandbox). For each job a fresh
  interpreter of the mode `code` executes the file and calls `run(robot, instruction)`: the same sandbox, the same
  `robot` with its six calls, `print`, and `show`. The whole run is **one recorded `run_code` call**, and the
  harness then calls `finish` with the program's report. So the record, the replay (which runs no Python) and the
  film are those of the mode `code`, unchanged.
- **Limits.** The job's time limit, on the cell's clock, which runs while the robot moves and while the program
  computes. Robot calls: 10 times the job's call budget, the cap the mode `code` has. Computing: 120 s **between
  two robot calls** (a model's `run_code` call has 120 s in all). When the time is up or the calls are used up the
  robot refuses the call (`time_limit`, `budget_exhausted`); the program then has 2 s to return and is stopped at
  its next robot call. This differs from the mode `code`, where refused code may go on to its 120 s.
- **How a run ends, and its record.** `run` returns: `program_error` is null and `program_report` holds the text it
  returned (first 2000 characters; anything but a string gives an empty report). An exception leaves it:
  `program_error` holds the traceback (last 20000 characters). It is stopped: `program_error` says why, and what it
  printed and showed is lost with its interpreter. In every case `finish` is called if the job has not ended by its
  time limit, the judge judges the station as it stands, and `failure_category` is the judge's. The episode also
  has `program_stdout` (last 20000 characters), and the counts of the mode `code` (`robot_calls`,
  `code_compute_time_s`). The images passed to `show` (the first 6) are in the trajectory as SHA-256. The contract
  has `policy_type` `program`, `program_file` and `program_sha256`.
- **Not `controllers/program.py`.** That controller is for tasks with tools of their own, which this release does
  not offer. The two share the flags `--controller program --program-file` and nothing else.

An example: `examples/program_general_lab_load_one.py`. Tests: `tests/test_program_general.py`.

### A model writes the program (`python -m ternfield.develop_general`)

    python -m ternfield.develop_general --task lab_load_one --model M --base-url https://host/v1 \
        --api-key-env TERNFIELD_API_KEY --max-cost-usd 20 --price-in 3 --price-out 15 --out runs/develop-general-M

One conversation in which a model writes the file, tries it, looks at what comes back and changes it; the file as
it stands at the end is `final_program.py` in `--out`, to be scored with the command above.

- **Layouts.** Practice layouts are the public split's slots 30 to 34 (`--first-practice-slot`,
  `--practice-layouts`); the model numbers them from 0. Programs are scored on slots 0 to 24, and a practice
  layout among those is refused unless `--allow-scoring-slots` is given.
- **Tools.** `write_program`, `edit_program` (one exact occurrence of `old`), `read_program`, `run_trial(layout)`,
  `submit`. A trial runs the file on one practice layout exactly as a scored run does and returns the judge's
  verdict and failure category and nothing else of the judge, the cell time and the robot calls with what is
  allowed, the protective stops (counted from the robot calls: a new one each time a call returns the status after
  a reset), the error that ended the program, the end of its output (6000 characters), its report, and pictures:
  the images the program passed to `show`, with their captions, then every fixed camera of the station at the end
  of the trial (two at the bench and the shop, three at the fryer). A file the static check refuses is not run and
  uses no trial.
- **What the model is told** (`develop_general_spec.py`). The system message: the contract of the program, the
  tools, the layouts, what a request carries, the budget. The opening message: the station text of the mode `code`
  for that job as it stands, without the paragraphs about a model's own tools, clock and conversation
  (`station_text`), then the program's clock and limits and the instruction of practice layout 0. Nothing about how
  to do the job.
- **What a request carries** (`develop_general_history.py`). The last 8 replies with their tool results in full and
  the pictures of the last 3 trials; older replies as one line per tool call.
- **Budgets.** `--max-replies` (60), `--max-trials` (20), and `--max-cost-usd` with `--price-in`, `--price-out`
  and optionally `--price-cached-in`, US dollars per million tokens. The cost of a reply is
  the one the API reports in `usage.cost`; where it reports none, it is counted from the reply's tokens at these
  prices (cached input tokens from `prompt_tokens_details.cached_tokens`). Once the cost has passed the limit the
  session ends and the tool calls of that reply are not carried out. The model's time is recorded per reply and
  charged to nothing.
- **Files in `--out`.** `develop.json` (contract, `status`: `submitted`, `reply_budget`, `cost_budget`,
  `infra_error` or, while it runs, `running`; counts; one entry per reply with tokens, cost and time; the trials),
  `transcript.jsonl` (every request as sent and its reply, images as `sha256:<digest>`), `images/<digest>.png`,
  `trials.jsonl` (each trial with the whole output and error, the judge's diagnosis, which the model does not get,
  and the picture digests), `programs/NNN.py`, `final_program.py`. A session is not resumed.

Tests, against the scripted chat server: `tests/test_develop_general.py`.

## Core and tools

`G1Env` (`env.py`) is the robot without any tool or chat code: `observation(cameras)` gives images, joints, tool
pose and gripper; `servo(position, rotation_vector, opening_mm)` is the streaming entry point, one control period
(0.02 s) towards an absolute tool pose; `plan_joints`, `plan_line`, `follow` and `set_gripper` are what the tools
call. `tools.py` is a thin layer of argument checks over it, so that another way to command the robot (a policy at
50 Hz, a code tool) can be put on the same core.

## The two-arm robot on a lift

A second robot on the same interface, for jobs that need two hands or a change of height; the first family on it
is `fridge` (`docs/families/fridge.md`). Two UR5e arms, `left` and `right`, each with a Robotiq 2F-85, stand on the
two ends of a beam 0.39 m either side of the middle; the beam is the carriage of a vertical lift column (0.7 m of
travel at up to 0.08 m/s, the range of the telescopic pillars sold for cobots), on a wheeled base that is parked
and does not drive. The robot frame has its origin on the floor midway between the arm bases, x forward, y to the
robot's left, z up; with the lift at 0 the arm bases are 0.34 m above the floor. Code: `dual_model.py` (the
model), `dual_env.py` (`DualEnv`: two arms, each a `G1Env`, and the lift, under one protective stop),
`dual_tools.py`, `dual_text.py`; tests in `tests/test_general_dual.py`. Nothing of the single-arm robot changes.

| Tool | What differs from the single-arm robot |
|---|---|
| `get_state` | `lift_m`, and under `left` and `right` each arm's `joints`, `joint_velocities`, `tcp`, `gripper`, `wrench` |
| `get_image` | cameras `wrist_left`, `wrist_right`, `head` (on the carriage, moves with the lift, looks forward and 20 degrees down) and the fixed cameras of the scene |
| `move_pose`, `move_joints`, `set_gripper` | `arm` (`left` or `right`) is required; the other arm and the lift hold where they are |
| `move_lift` | `height_m` 0 to 0.7, `speed`; the arms keep their joint angles; returns `lift_m` |
| `move_all` | `left`, `right` (six joint angles each), `lift_m`, `speed`; at least one; all start and arrive together |
| `reset_protective_stop`, `wait`, `finish`, `run_code` | as before |

In code, `robot.move_pose("left", ...)` and so on, with the arm first.

What the system text adds (`dual_text.py`; every figure in it is read from the model and checked in
`tests/test_general_dual.py`): both arm bases, the lift's travel and speed, the mast and the beam as sizes, each
camera's pose (the wrist and head cameras relative to what carries them), and three things about behaviour.

- An arm that is not commanded holds its joint angles under load, also while the other arm or the lift moves and
  while the model thinks. A plain position drive gives way by load over stiffness (4 mrad at a wrist that carries
  1 kg); a real arm's drives do not. While an arm's path stands still its target is therefore trimmed towards zero
  error, by at most 0.01 rad per joint (`TRIM_MAX` in `dual_env.py`), which is some 30 N at the hand, far below the
  force limit; the trim is dropped whenever a move ends `blocked` or a stop is reset.
- The protective stop also watches arm against arm and arm against the robot's own column, beam and base (150 N
  on a link or a hand, as against anything else), and the lift 20 mm off its path. A stop stops both arms and the
  lift; the arm that was pressed on is backed off as described below, an arm that stood still stays.
- There is no collision avoidance between the arms.

A limit a model meets on this robot: the arms are position controlled and the interface has no compliant mode.
A hand that grips a bar on a door and takes it around the hinge has to turn about the bar as it goes; the grip's
friction resists that, and the last waypoints of such a move can return `blocked` with the hand a few millimetres
or a few hundredths of a radian short. The fridge reference goes on from there (see `docs/families/fridge.md`,
"Reference").

## Realism notes

- The arm is driven by position drives with a feed-forward of the path's speed; its tip gives roughly 5 to 8 N per
  mm against a hard stop, so a push of a few millimetres past a contact is tens of newtons.
- The wrist joints carry 2 kg m2 of reflected rotor inertia in this model; without it a wrist drive at its torque
  limit chattered after a collision.
- After a protective stop for contact force the controller takes the arm back along the way it came, at the pace
  it came, until nothing presses on a link or on the hand with more than 150 N, and holds it there: at most the
  last 1 s of the path and no joint further than 0.2 rad from where it stopped (`_back_off` in `env.py`). This
  happens inside the call that was stopped and takes cell time; a stop raised while nobody commands the robot (the
  model thinking) is backed off at the next call. The stop stays until `reset_protective_stop`. Until this fix
  (shop up to task version 5, pick up to 4) the arm held where it had stopped, and a link that still read above the
  limit there stopped every later move in its first control period: wrist 2 driven into the floor at full speed
  rested with 872 N on it (`tests/test_contact_stop.py`). What follows the arm (a sprung or driven thing) can still
  press on it after the back-off; a stop for a joint held 0.2 rad off its path is not backed off.
