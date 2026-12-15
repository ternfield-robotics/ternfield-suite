# shop

Jobs in a machine shop, given in plain words to a robot that has only the general interface
(`docs/general-interface.md`). The setting is a CNC mill with a pneumatic vise: the door has no drive and is
slid by its handle, and the machine is worked by three buttons on a station on its front.

| Task | Instruction | Calls | Time |
|---|---|---|---|
| `shop_press_start` | The part is clamped and the door is shut. Start the cycle. | 60 | 900 s |
| `shop_open_door` | Open the machine door all the way. | 80 | 900 s |
| `shop_unload` | The cycle is finished, the door is open and the vise has let go of the part. Take the part out of the vise and put it in an empty pocket of the finished-parts tray, the one on the robot's right. The part must lie flat on the floor of the pocket, the same face down as in the vise. | 150 | 1800 s |
| `shop_change_part` | The cycle is finished, the door is shut and the finished part is still clamped in the vise. Unload the finished part into an empty pocket of the finished-parts tray on the robot's right, lying flat on the floor of the pocket with the same face down as in the vise. Load a raw billet from the tray on the left into the vise against the work stop, clamp it, shut the door and start the next cycle. | 400 | 5400 s |

| `shop_belt_10`, `shop_belt_20`, `shop_belt_40`, `shop_belt_80` | A sawn blank is coming along the outfeed belt on the robot's left, between the robot and the raw-parts tray. The belt runs at a steady speed and does not stop. Take the blank off the belt before it falls off the end of the belt into the bin, and put it in an empty pocket of the raw-parts tray. The blank must lie flat on the floor of the pocket, the same face down as on the belt. | 150 | 900 s |

All jobs are at task version 9 (`task_version` in a run's contract). Version 2: the gripper reports its opening
and a held object from its finger drive (`docs/general-interface.md`). Version 3: the tray pockets are nests with
room and a lead-in, a part counts only when it is seated on a pocket's floor, and a seed sets where the door's
handle is. Version 4: the instructions say that a part lies flat on the pocket floor with the same face down (the
judge asked for that before, the instruction did not say it, and one attempt that stood the part on its end inside
a pocket was set aside for that reason); the gripper reports an object when its drive stalls while opening as well
as while closing; a blank counts as lifted off the belt only with a pad of each finger on it. Version 5: a call the
robot rejects for its arguments says which argument is missing or unknown. Before, a `move_pose` without `path` got
back only the list of the arguments it takes. In the version 3 runs with the code policy that cost GPT-6.2 Sol its
first move in 8 of 23 attempts, and at a belt speed of 80 mm/s it was the only move command of two attempts. The
code policy's signature of `move_pose` now says that `path` must be given. Version 6: after a protective stop for
contact force the controller takes the arm back along the way it came until the contact reads under the limit, and
the system text says so (`docs/general-interface.md`). Up to version 5 the arm held where it had stopped, and a link
that still pressed on something above the limit there could not be moved again after the reset. Version 7: the
three modes of the general interface; the text and the tools every model gets changed. Version 8: payload
compensation in the general robot; jobs, scenes and scoring unchanged. Version 9: the code tool loads the parts of
numpy that numpy fetches on first use; before, `np.percentile` and others raised ModuleNotFoundError
(`docs/general-interface.md`). Runs of different versions are not
comparable. The belt jobs' first runs are version 1; they carry the common version from 4 on.

## The workplace

- Robot: UR10e with a Robotiq 2F-85 on a pedestal, base 0.8 m above the floor. Cameras `wrist`, `cam_left`,
  `cam_right` (on stands behind the robot at head height, to either side), 640 x 480.
- Door: 18 kg leaf on a slide with 20 N of friction, a vertical bar handle (20 mm square, 300 mm long, 50 mm off the
  leaf). A seed sets the handle's place on the leading stile: its middle 1.10 to 1.45 m above the floor and 50 to
  90 mm from the leaf's leading edge. Shut means within 10 mm of the closed end; open means 90 % of the travel.
- Button station: CYCLE START (green), E-STOP (red mushroom), VISE (black), in an order that changes with the seed,
  each with a legend plate above it. A button travels 5 mm and switches at 3 mm; it takes about 8 N.
  The station's place on the machine front changes with the seed.
- Machine logic: CYCLE START is ignored unless the door is shut and the emergency stop is out; VISE toggles the
  pneumatic vise when no cycle runs; E-STOP latches and stays in; opening the door ends a running cycle. A cycle
  lasts 120 s; the cut is not simulated. The stack light shows green while a cycle runs, red after an emergency
  stop, yellow otherwise.
- Trays with 2 x 2 pockets on the tables to either side, shifted by up to 30 mm and turned by up to 4 degrees per
  seed: raw billets (75 x 100 x 50 mm, 1 kg) on the robot's left, finished parts on its right with some pockets taken.
  A pocket is a part nest: at the floor 81 x 106 mm (3 mm of room on each side of a centred part), 4 mm of straight
  wall, and above it a lead-in 8 mm high at 30 degrees from the vertical, which widens the mouth to 90 x 115 mm. A
  part let go 2 mm above the floor up to 10 mm off to one side, or 6 mm off both ways and turned 3 degrees, slid
  down onto the floor in the simulator; one let go 20 mm off stayed up on a rib. A part in a pocket at the start lies
  up to 2.5 mm off the pocket's middle.

## The belt jobs

Only the scenes of the `shop_belt_*` jobs have the belt. It is the outfeed of a bandsaw that stands behind the robot
to its left: a flat belt 200 mm wide and 1.9 m long, its top 0.84 m above the floor (40 mm above the robot's base),
running toward the machine along a line 0.36 m to the left of the robot's base, between the pedestal and the
raw-parts table. It ends at a head roller 0.40 m in front of the base; under the roller stands a steel catch bin.
Side guides stand 12 mm above the belt. The belt never stops and nothing the robot can do stops it.

One sawn blank (the same billet, lying flat with its 100 mm along the belt) rides on it. It is carried by friction
alone (0.6) and can be pushed, turned or knocked off like any other part. When its middle passes the head
roller it tips over into the bin and the attempt ends there (`end_reason` `task_over`).

The four jobs differ only in the belt's nominal speed: 10, 20, 40 and 80 mm/s. Neither the instruction nor any tool
result says the speed; it can be had from two looks and the cell's clock. The clock, and with it the belt, runs
while the model thinks.

A seed sets: the speed within 10 % of the nominal one; where the blank is when the job is given (0.70 to 0.95 m
before the head roller, up to 30 mm either side of the belt's middle, turned by up to 15 degrees); the trays' places
as in the other jobs; which pockets of the raw tray are full (0 to 3) and of the finished tray (0 to 2); the button
station and the door handle. The machine stands shut with a part clamped. From the job's start to the drop the
blank therefore has:

| Task | Speed | Time on the belt |
|---|---|---|
| `shop_belt_10` | 9 to 11 mm/s | 64 to 106 s |
| `shop_belt_20` | 18 to 22 mm/s | 32 to 53 s |
| `shop_belt_40` | 36 to 44 mm/s | 16 to 26 s |
| `shop_belt_80` | 72 to 88 mm/s | 8 to 13 s |

Where the belt can be worked: the arm's inverse kinematics has a solution for a grip from above along the belt from
0.40 m in front of the base to 1.25 m behind it, which is all of the blank's way. Tried in the simulator is the
stretch the reference uses, grips between 0.20 and 0.86 m before the head roller. At the start the blank is in
`cam_right`'s picture; it comes into `cam_left`'s about 0.68 m before the head roller. The saw is in neither.

Human time (`human_time.py`): 1.8 s for each of the four, MTM-1 for a reach of 60 cm to the blank, a grasp, a move
of 60 cm, a loose position and a release (50.9 TMU). MTM-1 has no element for a part that moves slowly, and the
wait for the blank is not hand time, so the four speeds have the same entry.

Limits of the belt jobs, known:

- A real outfeed belt is usually faster (0.1 to 0.5 m/s) and has a stop or a gate at its end, or it is stopped by a
  light barrier while a robot picks. This one is slow and has neither, so that the time for the job is the thing
  that varies.
- The cameras are ideal: no motion blur, no delay, no noise, and an image takes no cell time.
- The belt's top is a rigid body that is held at the belt speed and put back every 20 ms; a part on it moves at the
  belt speed to within 0.3 % and does not creep sideways. The belt does not sag, track off or slip under load, and
  the robot pressing on it does not slow it.
- The gripper opens to 85 mm and the blank is 75 mm across: 5 mm of room per side. `set_gripper` begins only after
  the arm has stopped, so the fingers stand beside the moving blank for 0.3 to 0.4 s before they hold it. At
  80 mm/s a blank turned by 15 degrees drifts into a pad in that time; a reference that came straight down and then
  closed lost 5 of 16 blanks at that speed (wedged grips that slipped, or a pad set down on the blank); that was
  measured before the gripper's fingertips were made to stay parallel and has not been repeated since. The
  reference comes down while moving with the belt.
- At 80 mm/s the whole job has 8 to 13 s of cell time. The reference needs 6.7 s to the lift without any thinking
  time. A model that thinks for some seconds per call cannot do it call by call.
- An attempt in which the blank fell off before the model made any robot call is put in the failure category
  `finished_early` by the shared agent code, as any attempt without a robot action is.

## Judge

The verdict is taken a moment after the job ends. Codes, first that applies: `estop_pressed`, `part_not_in_tray`,
`part_not_seated`, `billet_not_seated` (a raw billet on the parallels with its end within 0.5 mm of the work stop),
`billet_not_clamped`, `door_not_open`, `door_not_shut`, `cycle_not_running`. Ending the job at once fails all four
static jobs.

A part is in a pocket only when it is seated: at rest, not touching the gripper, and no corner of its underside
further than 1.5 mm from the floor of one free pocket. `part_not_seated` is a part at rest with its middle within
62 mm of a free pocket's middle that is not down: on a rib, or leaning on a lead-in. `part_not_in_tray` is a part
anywhere else, or still in the gripper. The metrics say how the part lies: `pocket_offset_mm` (its middle from the
middle of the nearest free pocket), `underside_above_floor_mm` (the highest corner of its underside above that
floor) and `yaw_to_tray_deg`.

The diagnosis names the first check that failed. The metrics hold them all, for analysis and never shown to the
model: `checks` gives for every code of the job whether it failed, and for `shop_change_part` `loaded` says how the
raw billet nearest to the vise lies (`billet`, `from_vise_middle_mm`, `end_from_stop_mm`,
`underside_above_seat_mm`). In a belt job's `checks` only the code of the diagnosis is true.

The belt jobs succeed when the blank is seated in a free pocket of the raw tray, by the same test. Codes:
`blank_fell_off_end` (it went over the head roller without having been lifted), `blank_knocked_off` (it left the
belt over a side without having been lifted), `blank_on_belt` (the job ended with the blank never lifted and still
riding), `part_not_seated`, `part_not_in_tray` (lifted, and in the gripper or lying somewhere above the floor),
`blank_dropped` (lifted, and then in the bin, on the floor or back on the belt). Lifted means the blank's middle was
15 mm above where it rides with a pad of each finger on it. Metrics, for analysis and never shown to the model:
`belt_speed_mm_s`, `time_on_belt_s` (from the start to the drop if nobody touches it), `lifted`, `lifted_at_s`,
`taken_before_end_m` (how far before the head roller it was lifted), `left_belt` (`end` or `side`),
`left_belt_at_s`, `end_state` (`in_tray_pocket`, `on_tray_not_seated`, `in_gripper`, `in_bin`, `on_floor`,
`on_belt`, `elsewhere`), `closest_gripper_mm` (the least distance between the tool centre point and the blank's
middle), `protective_stop`, and the three of the placement.

## Replay film

`python -m ternfield.replay RUN_DIR --slots N --video out.mp4 --video-label "Claude Haiku 5.5"` films an episode.
The picture is a window of `cam_right`. Under it: the task, who drives (the label; without one the controller's
name, or "the model" for a chat model, never the run's model id), the cell time, the state or the verdict, and calls
and cell time against their limits. The column on the right shows the images the controller asked for last, as it
got them, and the sequence of its actions on the cell's clock: each tool call with the time it began, its arguments
and its status, the one in progress on cobalt. A think period is an action too: it counts up in the list and a
label over the still picture says that the robot waits. The closing frames keep the `finish` message, cut at 300
characters. Which waypoint a move is driving to is worked out from the arm's pose, since no tool result says it.

## Controllers

`reference` reads from the simulator where the handle, the buttons, the parts and the pockets are (a model is
given none of this) and acts through the G1 tools only. `idle` calls `finish` at once.

The reference does all four jobs with `move_pose`. Loading: the billet is brought down 3 mm short of the work stop and
moved 6 mm toward it before the fingers open, so the grip and the arm give way against the stop. It is brought down
3 mm clear of the fixed jaw's face too, not flush with it: the vise, closing, takes it to the jaw.

With `--mode code` the reference (`code_reference.py`) does `shop_press_start` and `shop_open_door` in two
`run_code` calls: one defines a move helper, takes an image and shows it; one does the job with the helper. The
place of the button or the handle is read from the simulator outside the code and written into it as numbers.
For `shop_unload` and `shop_change_part` it stops with an error.

The belt jobs: the reference opens the gripper, looks at the blank twice 0.5 s apart for its
velocity, goes over the belt to where the blank will be 5 s after the second look, waits 60 mm above the blank's
top until the blank is under it, comes down in 0.5 s going with the belt, and closes: from above, across the
blank's 75 mm, the fingers closing across the belt, the tool turned as the blank is. It lifts, reads from the
simulator how the blank sits between the fingers, and sets it down in the first free pocket of the raw tray. With
`--mode code` it does the same in three `run_code` calls: look, meet and lift, set down.
