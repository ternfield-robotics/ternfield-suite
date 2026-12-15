# fridge

Restocking a reach-in display cooler with a self-closing glass door, given in plain words to a two-arm robot on a
lift that has only the general interface (`docs/general-interface.md`, "The two-arm robot on a lift"). The design
note is `docs/families/fridge-design.md`; this page says what was built and where it departs from the note.

## The real job

Convenience stores, cafes, hotel pantries and hospital nourishment rooms keep drinks in single-door glass
merchandisers. A stock clerk brings a crate on a cart, opens the door, holds it with a hand, a hip or a foot,
stands each unit upright in the lane its shelf label names, and lets the door shut. What matters to the person:
every unit standing in the right lane, nothing knocked over or dropped, the door shut afterwards, and the door
not open for long, because cold air leaves and coolers have door-ajar alarms. The door closes by itself, so one
arm has to hold it while the other works; the shelves sit from shin height to above the shoulder, so the robot has
to change height.

## The robot and the interface

Two UR5e arms with Robotiq 2F-85 grippers on the carriage of a lift column, on a parked base; cameras
`wrist_left`, `wrist_right`, `head` (on the carriage) and `cam_room` (fixed under the ceiling to the robot's right,
looking across the robot at the cooler's front and the cart). Colour images of 640 x 480 pixels, no depth; every
camera's pose and focal length is in the system text. The tools are those of the general interface and nothing
else: `get_state`, `get_image`, `move_pose` and `move_joints` with the arm named first, `set_gripper`, `move_lift`,
`move_all`, `reset_protective_stop`, `wait`, `finish`, and `run_code`, as the run's mode offers them
(`docs/general-interface.md`, "The three modes"). No call names the door, a shelf, a lane or a product, and no tool result gives where anything in the
cell is. The system text adds one sentence about the workplace: "The robot is parked in front of a display cooler,
turned about 45 degrees to its front: the cooler's door is ahead of the robot and to its left, the cart with the
new stock is at the robot's left."

## The workplace

All of it is in `layout.py` (numbers), `scene.py` (the model), `catalogue.py` and `stock.py` (the products),
`prints.py` (labels and the print on the units). The sizes are those the design note gives for single-door glass
merchandisers of about 12 cu ft (340 l) and for common retail packs; they were not looked up again for this work,
because the work was done without network access.

| Thing | Size |
|---|---|
| Cabinet | 0.63 m wide, 1.60 m high, 0.60 m deep with the door (body 0.555 m, door 0.045 m); 0.26 m plinth with the compressor grille under the door; 50 mm from the wall behind it |
| Door | glass in a 45 mm frame, 14 kg, hinged on the right seen from the front, opens to 120 degrees against a stop. The glass shows when the door is shut: a light grey-green tint with bright bands of sheen across it, through which the stock and the shelf labels still read (`glass.py`, since task version 6; the neighbouring coolers have the same glass). It is only seen: nothing touches it and it weighs nothing |
| Handle | a vertical bar 25 mm thick, 0.62 to 1.34 m above the floor, 45 mm from the door's free edge, its axis 60 mm in front of the door's face |
| Self-closing hinge | a spring that gives 1.3 N m at shut and 2.3 N m at 90 degrees (2.3 to 4 N at the handle) and a damper of 1.9 N m s/rad; no hold-open position. Let go, the door shuts from 120 degrees in 2.7 s, from 90 in 2.4 s, from 45 in 1.7 s, from 10 in 0.7 s |
| Gasket | magnetic: holds the door over its last 2 degrees with a pull that takes 15 N at the handle to overcome at shut (about 18 N measured with the spring) |
| Shelves | four wire shelves with their upper faces 0.30, 0.62, 0.94 and 1.26 m above the floor, 0.48 m deep, a 10 mm wire lip at the front edge |
| Lanes | three per shelf, 0.187 m wide, between wire dividers 25 mm high; a printed label 170 x 46 mm for each lane on a rail on the shelf's front edge |
| Cart | a two-shelf steel cart, top 0.70 x 0.45 m, 0.80 m above the floor |
| Crate | a low 600 x 400 mm stacking crate (a tray) on the cart: back and side walls 50 mm, front wall 35 mm, three dividers that make four rows, each row open to the low front |

| Product kind | Size | Mass | Friction |
|---|---|---|---|
| 330 ml can | 66 mm across, 115 mm high | 0.35 kg | 0.35 |
| 500 ml bottle | 65 mm across, 215 mm high, a 30 mm neck | 0.53 kg | 0.40 |
| 1 l carton | 70 x 70 x 240 mm | 1.05 kg | 0.45 |

There are four products of each kind, with generic names ("Cola 330 ml", "Water 500 ml", "Milk 1 l", ...); a
lane's label and the print on a unit carry the name. The units are free bodies: they tip, roll and fall, and the
shelves are coated wire with a friction of 0.2; in a contact the larger of the two frictions counts, so a unit slides
on a shelf with its own. Cans and bottles stand turned any way; cartons stand square to
their row or lane within 4 degrees.

The seed decides which product each of the twelve lanes is labelled for, which lanes already hold stock (six in
ten of the lanes that get no new stock hold one to three units, faced to the front), what the job asks for, where
the new units stand in the crate, and where the cooler and the cart stand: the cooler within 15 mm and 2 degrees,
the cart within 20 mm and 3 degrees of where the robot expects them. Public and hidden seeds come from
`ternfield/seeds.py` like every family's.

### The shop around the cooler (task version 2)

In task version 1 the cooler stood alone in a bare room.
From version 2 on it stands in the drinks wall of a convenience store (`store.py`, sizes in `layout.py`). Nothing
of this moves, and the job, its scoring, the limits, the cooler, its door and the products are as in version 1.

All jobs are at task version 7 (7: the code tool loads the parts of numpy that numpy fetches on first use; before, `np.percentile` and others raised ModuleNotFoundError, see `docs/general-interface.md`. 6: the door glass is visible when shut; up to version 5 it was drawn as a 16% tint with no sheen, and a shut door was hard to tell from an open one in the camera images. 5: the judge no longer leaves out a unit whose foot is past the shelf's back edge; see "Scoring"). Version 3: the three modes of the general interface; the text and the tools
every model gets changed. Version 4: payload compensation in the general robot; jobs, scenes and scoring
unchanged. Runs of different versions are not compared.

| Thing | What and where |
|---|---|
| Row of coolers | Four alike along the back wall, 50 mm between two; the job's cooler is the last one, the three others stand on its hinge side, stocked (three units faced in each lane), doors shut. They are solid: case, door, handle bar. With the gap, the hinge edge of the job's door passes 27 mm from the next cooler's door |
| Shelving by the side wall | Three 1 m bays of wall shelving with drinks beyond the cart, on the wall 3.0 m from the cooler's hinge side (2.4 m in version 1); its front is 0.8 m from the cart and 1.82 m from the left arm's base |
| Shelving across the aisle | Six bays on the wall behind the robot; the aisle between the coolers' fronts and the shelving's front is 2.63 m, the shelving 1.70 m from the right arm's base |
| Ceiling | 0.6 m lay-in tiles at 2.7 m with light panels |

An arm reaches about 1.03 m from its base with the hand, so the shelving is out of reach by 0.67 m and more; it is
there to be seen and touches nothing (`tests/test_fridge.py` holds both). The wall between the job's cooler and the
side wall, behind the cart, is bare. The shelving's bays are 0.47 m deep at the base, 0.37 m at the five shelves and
1.95 m high. Neighbouring coolers and shelving carry the same twelve products as the job, so a product's name can be
read on other labels than the lane's own; their labels and prints are drawn at a quarter of the resolution of the
job's cooler, whose labels and units are unchanged.

The room is lit evenly and nothing casts a shadow. Version 1 had one lamp that cast shadows, and the renderer lit
only a jagged patch of floor around the robot with it; with a ceiling of light panels the even light is also the
truer one. The robot's text says of the shop one sentence: "More coolers stand in a row on the hinge side of this
one, with their doors shut."

## Geometry: what a reach check decided

The design note leaves the placement to "whatever a reachability check supports". What the check and the reference
led to:

- The robot stands in front of the handle side of the cooler, turned 45 degrees towards the hinge, with the
  cabinet's front right corner 0.77 m ahead and 0.15 m to the left of the robot frame's origin. Square to the
  front, the right arm that holds the open door stood in the left arm's way to the lanes at the hinge side. The
  head camera therefore sees the cooler in the left half of its image.
- The cart stands at the robot's left with the crate's low front towards the left arm's shoulder, 0.46 m from it.
- The crate holds three units to a row, 90 mm apart, in four rows. With four to a row the left hand did not reach
  the fourth unit over the low front wall when the lift is at 0.2 m or lower, where the lowest shelf is filled
  from. In `fridge_restock` each product therefore has a row of three, and the fourth unit of each stands in the
  last row, in an order the seed decides.
- The crate is a low tray: back and side walls 50 mm high. With walls of 0.12 m the open hand (149 mm across its
  finger links) was below the wall's top when it took a can, and did not fit between a side wall and a can of the
  row next to it: the row's middle is 73.5 mm from the wall, and the seed stands a unit up to 10 mm off it.
- The cabinet's body is 0.555 m deep, 0.60 m with the door, where the note says "about 0.60 m deep".
- The right hand starts in the sweep of the door: the two arms start in different poses (`HOME_ARM` in
  `ternfield/general/dual_env.py`), the left tucked beside the column, the right ahead of it with the hand near the
  handle side. Nothing in a job depends on the start pose.

## The jobs

`{name}` is a product name; `{lines}` names three lanes, as "the four 330 ml cans of Cola 330 ml into the lane
whose label reads it; ...".

| Task | Instruction |
|---|---|
| `fridge_open_hold` | Open the fridge door until it stands about square to the cabinet (80 degrees or more) and keep it there for 20 seconds, then let it close. The door closes by itself when nothing holds it. The job counts when the door has stood open by 80 degrees or more for 20 seconds without a break, the door is shut (open less than 1 degree) when you finish, no unit is on the floor, and no stock in the fridge has fallen over or left its lane. What you report does not count. |
| `fridge_place_one` | Take one 500 ml bottle from the crate on the cart and stand it upright in the fridge, on the shelf and in the lane whose label reads {name}. The door closes by itself when nothing holds it; it must be shut when you finish. {labels} {unit counts} {job counts} |
| `fridge_restock_shelf` | Restock one lane of the fridge: take the six 330 ml cans from the crate on the cart and stand them upright in the lane whose label reads {name}, one behind the other. The door closes by itself when nothing holds it; it must be shut when you finish. {labels} {unit counts} {job counts} |
| `fridge_restock` | Restock the fridge from the crate on the cart: {lines}. Stand every unit upright in its lane, one behind the other. The door closes by itself when nothing holds it; it must be shut when you finish. {labels} {unit counts} {job counts} |
| `fridge_open_{N}` | The text of `fridge_restock_shelf`, then: The door may be open for no more than {N} seconds in total over the whole job, or the job does not count. Every moment the door stands open by more than 5 degrees counts, each time it is open and also while you think: the cell's clock does not stop. |
| `fridge_place_{N}` | The text of `fridge_place_one`, then: The door may be open for no more than {N} seconds in total over the whole job, or the job does not count. Every moment the door stands open by more than 5 degrees counts, each time it is open and also while you think: the cell's clock does not stop. |

- {labels}: Each lane has a label on the front edge of its shelf with the name of the product that belongs there.
- {unit counts}: A unit counts when it is at rest, upright (tilted less than 10 degrees), standing on the shelf and
  inside the lane that the label names (between that lane's dividers, or divider and wall, and behind the shelf's
  front edge), and wholly inside the cabinet.
- {job counts}: The job counts when every unit named counts, the door is shut (open less than 1 degree) when you
  finish, no unit is on the floor, and no stock that was already in the fridge has fallen over or left its lane.
  The cell is looked at 2 seconds after you finish; what you report does not count.

In `fridge_place_one` the crate holds a row of three bottles of the product and the lane is on any shelf. In
`fridge_restock_shelf` and the timed jobs the lane is on the second or third shelf (0.62 or 0.94 m), which an arm
reaches without the lift moving far. In `fridge_restock` the three lanes are on the lowest shelf, on the second or
third, and on the highest, four units of one product each: a can, a bottle or a carton, as the labels fall.

Limits (`tasks.py`, `REFERENCE` and `_limits`). Calls: 2.5 times the reference's mean on public slots 0-19, rounded
up to a multiple of 5 (`budget_from_reference`). Cell seconds: 2.5 times the reference's mean cell time plus 15 s of
thinking for every call of the budget, rounded up to a multiple of 300 s; the cell's clock runs while a model thinks.
The reference's means are those of validation run 3.

| Job | Calls | Cell seconds | Reference: mean calls, mean cell s |
|---|---|---|---|
| `fridge_open_hold` | 50 | 1200 | 18.1, 60.2 |
| `fridge_place_one` | 85 | 1800 | 32.8, 96.5 |
| `fridge_restock_shelf` | 270 | 5100 | 106.5, 346.8 |
| `fridge_open_500`, `_1000`, `_2000` | 270 | 5100 | those of `fridge_restock_shelf` |
| `fridge_place_120`, `_240`, `_480` | 85 | 1800 | those of `fridge_place_one` |
| `fridge_restock` | 550 | 10200 | 219.0, 722.7: one ad-hoc episode, see below |

**`fridge_restock`: reference not yet validated.** The reference does not finish every public slot of this job, so
it is not ready for model runs. What failed, each found on the slot's seed:

| Slot | What happened | State |
|---|---|---|
| 1 | No way to the top shelf with a carton past a cooler that stands near: every tuck touched the cabinet's corner | open. A third tuck with the hand 0.20 m from the shoulder's axis got past, but was taken out again: see below |
| 1 | Second carton: the arm had come home a full turn off, the short turn to the shelf lay beyond the joint's limit | open. Going the long way round got past; taken out with the tuck, on which it was built |
| 1 | Last carton: the line to the tuck passes the wrist's singularity and the controller refuses it | open. A check of lines from angles a rounding error off did not help and was taken out |
| 2 | "No way to stand new3 in the lane" at the first lane | open, cause not yet looked for |
| 3 | Third carton at the back of its row behind the next row's carton, which the forearm touched | fixed (another unit first) |

Slot 0 was done by the reference; slots 4 to 19 have never been run.

The 0.20 m tuck cost `fridge_restock_shelf` an episode: with a third shape to try for every way, the planner's
thirty tries for one unit ran out on public slot 7 ("no way to stand new1 in the lane"), which the reference had
done before the tuck and does again without it. A change to how the reference searches is therefore not safe
until all twenty public slots of `fridge_restock_shelf` have been run again.

## Scoring

`judge.py`; every number in it is in the instruction (`tests/test_fridge.py` checks that). The judge watches the
door every control period (0.02 s), notes its angle at the moment the job ends, and looks at the stock 2 s later.
A unit counts when its tilt is under 10 degrees, it has not moved over the last second before the look, its foot is
on a shelf, and its whole footprint is between the faces of its lane's dividers (or divider and wall), behind the
shelf's front edge. Behind, the cabinet's back lining stops it: a foot that overhangs the shelf's back edge into the
gap before the lining still counts (since task version 5; up to version 4 the judge left such a unit out, which the
instruction did not state). The first of these that applies is the diagnosis of a failed run:

| Code | When |
|---|---|
| `door_not_held` | `fridge_open_hold`: the longest unbroken stretch with the door at 80 degrees or more was under 20 s |
| `door_not_shut` | the door was open by 1 degree or more when the job ended |
| `unit_on_floor` | a unit, new or old, lies on the floor |
| `stock_disturbed` | a unit that was in the fridge at the start no longer counts in its lane |
| `units_missing` | fewer units of a named product count in its lane than the job names |
| `door_open_too_long` | timed jobs: the door was open by more than 5 degrees for more than N seconds in total |

Recorded with every run: `units_placed`, `units_wanted`, `units_tipped`, `units_on_floor`, `door_open_s`,
`door_open_limit_s`, `door_held_wide_s`, `door_at_end_deg`, `protective_stops`. More units in the lane than named
do not fail a job; a unit of another product in the lane does not count and does not fail it either.
`units_wanted` is the number the job names (0 for `fridge_open_hold`, 1 for the one-bottle jobs, 6 for a shelf,
12 for `fridge_restock`), so a job that fails with 2 of 6 units standing in the lane reads 2 of 6. The summary
table (`ternfield.summary`) prints both, summed over a run's episodes, in the column `units`.

## The timed jobs

`fridge_open_500`, `fridge_open_1000` and `fridge_open_2000` are `fridge_restock_shelf` with a limit on how long the
door may be open in total. The reference has the door open (by more than 5 degrees) for 322.8 s on average over the
twenty public episodes of `fridge_restock_shelf` (307.3 to 352.5 s); the limits are 1.5, 3 and 6 times that (484,
968 and 1937 s), rounded to 500, 1000 and 2000 s. The cell's clock runs while a model thinks, so the limit is on
working and thinking together: at 500 s a model that works as the reference does, door open throughout, has about
1.7 s to think before each of its hundred-odd calls, and has to close the door to think longer or do more with one
call; at 2000 s it has about 16 s.

`fridge_place_120`, `fridge_place_240` and `fridge_place_480` are `fridge_place_one` with the same kind of limit:
the same scene for a seed, the same limits on calls and time, the same scoring, and the door open for no more than
120, 240 or 480 s in total. They are there because a try at a six-can job costs a model run too much to be repeated
often, and one bottle shows the same thing. The reference has the door open for 69.5 s on average and 84.2 s at most
over the twenty public episodes (61.8 s at least). The limits were set by hand, at about 1.7, 3.5 and 7 times the
reference's mean, not derived as the six-can limits were.

The design note asked for the limits to be set beside the delays of real coolers' door-ajar alarms if those could
be looked up. They were not: this work had no network access to look them up, so the limits rest on the
reference's time alone.

## Human time

`human_time.py` gives the hands-on time of a practised stock clerk as BasicMOST-style general-move sequences: 40
TMU to open the door, 60 TMU for a unit from crate to lane (120 with a bend to the lowest shelf), 30 TMU to read a
label. The numbers are unverified: nobody has timed a person at such a cooler for this suite.

## The reference

`controllers.py` and `reach.py`. The reference works as a clerk with one hand on the door does, through the general
interface alone and in all three action modes (pose, joints, code); it reads where things are from the simulator,
which a model cannot.

- Lanes are filled lowest shelf first, except that a lane whose units stand behind another lane's in the crate
  waits for that one. For each lane the lift goes to a height from which the left arm reaches both the crate and
  the shelf (0.1 m for the lowest shelf, 0.3 and 0.5 m for the middle ones, 0.6 m for the highest; neighbours are
  tried when the door or the first unit has no way there).
- The right hand closes on the handle with the smallest gripping force (20 N), is then tightened to 60 N, pulls the
  door around its hinge to about 90 degrees in small arcs and stays there. Every pull ends "blocked" on its last
  steps: the hand is clamped on a bar that has to turn in it as the door swings, the interface has no compliant mode,
  and the clamp's friction reads as a contact. The reference takes "blocked" on these moves as arrived. A model meets
  the same results; the door still opens. It comes to stand about 91.3 degrees open where the pull aims at 92, so ways
  into the cabinet are planned for a door at 90.
- The left hand takes a unit from the side with the hand level, 20 mm above the unit's middle (cans 85 mm above
  the foot, so that the wrist clears the crate's front wall), lifts it out, draws the arm in to turn about its base
  past the cooler's corner, goes in over the shelf's lip 20 mm up, sets the unit down, presses 5 mm further so that
  a unit askew in the pads stands flat, opens, backs out, and goes home before the next unit.
  The drawn-in shapes are tried in turn (`TUCKS`): the hand 0.30 or 0.35 m from the shoulder's axis.
- The hand does not reach the back of a lane (about 0.30 m behind the front edge on the middle shelves, as little
  as 0.16 m with a carton on the highest). A unit whose place is deeper is stood as deep as the hand gets, and the
  next unit pushes the row back with it, as a clerk fills a lane. The row ends faced to the front, 20 mm behind
  the shelf's edge, 8 mm between units.
- Ways are planned before they are driven: a second copy of the cell, never stepped, says whether the robot would
  touch anything along a way (`reach.py`, 8 mm of room, 2 mm for what a hand carries), and straight moves are
  checked against the controller's own refusal of a line that passes a singularity. Planning a unit takes 1.5 to
  25 s of computing, which the cell's clock does not see.
- When no way is found, or a call is refused, the reference lets go of everything, waits for the door to shut and
  finishes with "Gave up: ..." as its message.

Things the reference had to get right, which a model will meet too: a unit held between the pads does not swing
(a unit's contact ranks with the pads', see `stock.py`); a carton has to be taken square to two of its faces; the
straight line out of a lane passes the wrist's singularity and is refused when the tool is a little off level, so
the hand first goes back to a pose it arrived at. And the handle does not give: fingers that close on it with 60 N
strike it with 150 to 380 N for a few milliseconds (about 70 N at 20 N), and when the robot's force reading falls
on that moment the call ends in a protective stop (150 N). It did in one of twenty public episodes of
`fridge_open_hold` before the reference closed gently. A model that closes hard on the handle meets this about as
often; `reset_protective_stop` and a second try get it past.

### What the reference does on the public slots

Task version 2, public slots 0 to 19 unless said otherwise; means, with the least and the most in brackets. In no
episode did anything touch a neighbouring cooler (looked for at the end of every control step).

| Job | Done | Calls | Cell seconds | Door open, s |
|---|---|---|---|---|
| `fridge_open_hold` | 20 of 20 | 18.1 (18 to 19) | 60.2 (59.6 to 61.4) | 40.8 (40.4 to 42.4) |
| `fridge_place_one` | 20 of 20 | 32.8 (31 to 35) | 96.5 (84.5 to 110.2) | 69.5 (61.8 to 84.2) |
| `fridge_place_120` | 20 of 20 | 32.8 (31 to 35) | 96.5 (84.5 to 110.2) | 69.5 (61.8 to 84.2) |
| `fridge_place_240`, `_480` | 3 of 3 each, slots 0 to 2 | 32.7 (32 to 34) | 96.5 (84.5 to 110.2) | 70.1 (63.0 to 84.2) |
| `fridge_restock_shelf` | 20 of 20 | 106.5 (102 to 111) | 346.8 (333.2 to 373.9) | 322.8 (307.3 to 352.5) |
| `fridge_open_500`, `_1000`, `_2000` | 3 of 3 each, slots 0 to 2 | 109.7 (107 to 111) | 360.5 (338.7 to 373.9) | 337.5 (316.9 to 352.5) |
| `fridge_restock` | not validated, see The jobs | | | |

The scene of version 2 changed none of these numbers: on version 1 the reference did `fridge_open_hold` and
`fridge_place_one` with the same calls and times, and nineteen of twenty of `fridge_restock_shelf` (the twentieth
was the 0.20 m tuck's failure on slot 7, see The jobs).

## Replay film

`video.py` and `video_actions.py`: the shop family's film with `cam_room` as the picture. Each entry of the action
list names the arm a call is for after the call's name (`move_pose left`), a `move_lift` shows the height it goes
to and a `move_all` each arm's joint goals and the lift's; the band under the picture shows the lift's height and
the door's angle (`tests/test_fridge_video.py`). A status too long to stand beside its call on one line
(`protective_stop` after `robot.move_pose right`) stands on a line of its own under the call.

## What the simulation does not model

- MuJoCo, one cooler model, a parked base. The base does not drive and the cart does not move.
- Products are rigid: a carton does not give under the fingers, a bottle does not flex, nothing is wet. There is no
  condensation on the glass or on the units, and no cold.
- The lift and the arms are position controlled, and the interface has no compliant mode. A hand closed on the
  door's handle has to turn about the bar as the door swings; see The reference for what that does to a move.
- The gasket is a torque on the hinge over the last 2 degrees, not a magnet strip; the hinge is a spring and a
  damper without a hold-open detent, as the design note asks.
- The shelves are solid plates with wire lips and dividers on them, not wire grids: a can cannot catch in a grid.
- Camera calibration is given exactly.
- The room's ceiling is a flat pale sky colour, not a surface: a real ceiling shaded the room under the lamp that
  lights it. Nothing hangs from it but `cam_room`.
