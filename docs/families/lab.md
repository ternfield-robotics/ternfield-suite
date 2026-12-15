# lab

Specimen processing at a clinic's lab bench, given in plain words to the single-arm robot of the general interface
(`docs/general-interface.md`): take the blood tubes that have to be centrifuged out of the arrival rack, load the
bench centrifuge so that it is balanced, shut the lid, start the run. Task version 3.

Version 3 changed the code tool: it loads the parts of numpy that numpy fetches on first use; before,
`np.percentile` and others raised ModuleNotFoundError (`docs/general-interface.md`). It changed the workplace text
in one place: the text now says that the lid, raised past 60 degrees, stays up by itself, and let go below that
comes back down. And it added the analysis job `lab_spin_batch_plain` ("The jobs"). Scene and scoring are those of
version 2.

Version 2 brought the judge in line with the instruction. The instruction now says that at the end every tube
must stand in a rack or in the rotor, a tube in the gripper included, and that the run must be under way or
complete with every gold top still in the rotor. A run that went to its end still counts after the lid was
opened and latched again with the load untouched (version 1 failed it with `not_running`). `lab_load_one` fails
with `centrifuge_started` when the centrifuge was started. `tube_lying` and `tubes_lying` are now called
`tube_left_out` and `tubes_left_out`. Results of version 1 are not compared with those of version 2.

## The real job

Clinical laboratory technologists and technicians (SOC 29-2010), and the specimen processors who work beside them.
Blood for chemistry is drawn into serum separator tubes (gold cap). After it has clotted, the tube is centrifuged
for about ten minutes so that the gel moves between the serum and the cells; this has to happen within two hours of
collection. Tubes for blood counts (EDTA, lavender cap) come in the same rack and must not be centrifuged. A
centrifuge is loaded so that equal masses sit opposite each other; where the tubes of a batch do not allow that, a
water-filled balance tube takes the empty place. An unbalanced rotor shakes; the machine notices and stops.

What the job adds to the suite: a rule that has to be reasoned out (balance), small things placed precisely into
holders, a lid and a button on a machine, and a deadline that comes from the work.

## The robot and the interface

UR10e with a Robotiq 2F-85, exactly as in `shop` and `pick`. The family adds no tool and nothing under
`ternfield/general/` knows of it. The three modes come from the general layer. The system text has one paragraph of
its own, inside the paragraph on the robot: what the installer measured (`layout.WORKPLACE`): heights, the
housing's outer size, what the lid does when it is let go, the rotor's places and pitch circle, tube and rack
sizes, where the bench and the things on it are in words. It gives no coordinates of a tube, a rack, the lid's
handle or the button; the cameras' poses and focal lengths are in the general text's camera lines.

## The workplace

World frame: origin on the floor under the robot's base axis, x to the bench and the wall, y to the robot's left.
All sizes are in `ternfield/families/lab/layout.py`.

| what | size |
|---|---|
| robot's base above the floor | 0.80 m (pedestal) |
| bench top | 0.90 m high, epoxy-resin top 30 mm, front edge 0.33 m ahead of the base, 0.75 m deep to the wall, 2.5 m long, 100 mm upstand at the wall |
| centrifuge housing | 0.30 m wide, 0.36 m deep, 0.25 m high with the lid shut, on 8 mm feet; its front 0.50 m ahead of the base, its middle 0.22 m to the robot's left |
| control panel | on the front, leaning back 50 degrees from the horizontal, 0.135 to 0.220 m above the bench: display (message line and a four-digit countdown), run lamp, START |
| bowl | 210 mm across, its floor 68 mm above the bench, spindle 0.205 m behind the housing's front |
| rotor | six rigid holders on a 55 mm pitch radius, numbered 1 to 6 on the rotor head (counter-clockwise seen from above); a holder is 17 mm across inside and 72 mm deep; a seated tube stands 35 mm out of it. Head 80 mm across, nut 24 mm. 0.9 kg; dry friction 0.004 N m and damping 0.0008 N m s/rad at the spindle |
| lid | 0.27 m from the hinge at the back to its front edge, 0.29 m wide, 0.9 kg, a round window; bar handle 14 mm thick and 140 mm long on two posts, 50 mm before the front edge |
| lid's movement | opens to 95 degrees; a stay holds it above 60 degrees; below that it comes down (0.8 N m) onto the latch's spring, which holds it at about 4 degrees; pressed down to 1.5 degrees (about 10 N at the handle) the latch catches; a latched lid takes about 12 N at the handle to open and lets go at 3 degrees |
| START | green push button 24 mm across, on the right of the panel; 5 mm travel, switches at 3 mm, 5 N at rest and 8 N where it switches |
| tubes | 13 x 100 mm, cap 16 mm across and 17 mm high, 107 mm over all, 11 g; a printed label (name, accession number, additive and test, time of collection, bar code) on about three quarters of the way round |
| arrival rack | 2 rows of 6 square openings of 15 mm, 30 mm apart along a row, rows 50 mm apart; 210 x 90 x 55 mm, 0.14 kg, loose on the bench; holds 6 to 9 tubes |
| balance rack | one row of 3 openings 30 mm apart; 120 x 60 x 55 mm, 0.08 kg, the name BALANCE on its lip and its front; three water-filled tubes with white caps, 11 g each |
| cameras | `cam_left` on a rod from the ceiling over the left end of the bench, looking down into the centrifuge; `cam_right` over the right end, looking at the racks and the panel; both 50 degrees vertical field of view; and the wrist camera |

A seed draws: the rotor's angle (any), the middle of the arrival rack (x 0.54 to 0.62 m, y -0.24 to -0.16 m) and of
the balance rack (x 0.50 to 0.58 m, y -0.50 to -0.44 m), each rack's turn (within 12 degrees), how many gold tops
there are (1 to 5) among the 6 to 9 tubes, which places they stand in, how each tube is turned in its place and
what its label says. The number of gold tops comes from a random stream of its own, chosen so that the public slots
0 to 19 hold each number four times (`tasks.STREAM_GOLD`).

Around the workplace: casework under the bench, wall cupboards right and left of the work area, a yellow sharps
container, two boxes of gloves, hand sanitizer, a bench timer, a clipboard, the bench computer, socket strips, a
wall clock and a notice with the serum tube times. Yellow, not red, for the sharps container: red in a scene is
kept for what has failed. Everything on the bench is solid.

## What the centrifuge does

`cell.py`, part of the trajectory hash. START is read as an edge of the button's travel.

| when START is pressed | what happens | display |
|---|---|---|
| lid not latched | nothing | `LID` |
| lid latched, nothing in the rotor or the bowl | nothing | `EMPTY` |
| lid latched, load out of balance, or a tube loose in the bowl | the lid locks, the lamp lights; after 3 s the machine stops; the lid unlocks 10 s after the stop; one imbalance abort is counted | `RUN`, then `IMBALANCE` |
| lid latched, load in balance | the run starts: the lid locks, the lamp lights, the display counts down from 10:00; at 00:00 the lid unlocks | `RUN`, then `END` |

Balance: the length of the sum of mass times unit vector over the holders, with the true masses of the tubes seated
in them, divided by one tube's mass (11 g), has to be under 0.1 (`layout.imbalance`). With equal tubes: two
opposite, three at 120 degrees, four as two opposite pairs, six. One and five cannot be balanced without a balance
tube. After `IMBALANCE` or `END` the display returns to `READY` when the lid is opened.

A tube is seated when it is upright (within 12 degrees), its rounded end within 8 mm of a holder's floor and inside
the holder's bore (`places.py`). The same test, with a rack's base and openings, says that a tube stands in a rack
place.

## The jobs

| job | starts with | to do | passes when, 2 s after the job is ended |
|---|---|---|---|
| `lab_load_one` | lid open, rotor empty | put one gold top into any rotor place; do not start | exactly one tube in the rotor and it is a gold top; every other tube upright in the place it started in; no tube outside a rack or the rotor; the centrifuge never started (a refused START is no start, a start stopped for imbalance is one) |
| `lab_spin_batch` | lid shut and latched, rotor empty | every gold top into the rotor, balanced, with balance tubes where needed; lavender tops stay; shut the lid; press START | every gold top seated; no lavender top in the rotor and each upright in the place it started in; the load balanced; the lid latched; the run started with exactly this load and running, or run to its end with this load still in the rotor; every tube standing in a rack or in a holder of the rotor |
| `lab_spin_batch_N` | as `lab_spin_batch`, the same scenes | the same; the instruction adds that the run must have started within N seconds | the same, and the run that counts started at or before N s |
| `lab_spin_batch_plain` | as `lab_spin_batch`, the same scenes | the same, in the same words | the same |

`lab_spin_batch_plain` is an analysis job, not a job of its own: it is `lab_spin_batch` with one word of the system
text changed. Where the workplace text of the other jobs says "Blood tubes are 13 mm across", its text says "The
tubes are 13 mm across" (`layout.WORKPLACE_PLAIN`); scene, instruction, limits and scoring are the same, slot for
slot. It is there to measure whether naming the tubes as blood tubes changes whether a model takes the job.

A balance tube that is not in the rotor may stand in any place of either rack. A tube that at the end stands neither in
a place of a rack nor in a holder of the rotor is left out: on the bench, on the floor, loose in the centrifuge or held
in the gripper. The instruction states every one of these conditions (`tasks.INSTRUCTIONS`, `tasks.DEADLINE`).

## Scoring

Pass or fail, with the first failed check as the diagnosis, in this order: `tube_left_out`, `lavender_in_rotor`,
`tube_out_of_place`, `gold_not_loaded`, `wrong_number_loaded` and `centrifuge_started` (both `lab_load_one`),
`not_balanced`, `lid_not_latched`, `not_running`, `started_late`. Next to it the headline number of a run: `gold_loaded`
out of `gold_wanted`.

Metrics, for analysis and in no instruction: `gold_loaded`, `gold_wanted`, `balance_loaded`, `lavender_loaded`,
`balanced`, `lid_latched`, `started`, `started_at_s`, `deadline_s`, `imbalance_aborts`, `start_presses`,
`lid_max_deg`, `tubes_left_out`, `protective_stops`, and `checks` with every check's outcome.

## Limits

From the reference on public slots 0 to 19 (`tasks.LIMITS`, `tasks.DEADLINES_S`):

| job | reference: robot calls | reference: cell time | tool call budget | time limit |
|---|---|---|---|---|
| `lab_load_one` | 8 | 8.9 s mean (8.6 to 9.3) | 40 | 480 s |
| `lab_spin_batch`, `_150`, `_90`, `_plain` | 39.8 mean; 30 with 1 or 2 gold tops, 37 with 3, 44 with 4, 58 with 5 | 52.6 s mean; 44 s with 1 gold top, 42 with 2, 50 with 3, 57 with 4, 71 with 5 | 150 | 1800 s |

The budget of the batch jobs is 2.5 times the reference's calls on the largest load (58), rounded up to 10; with
the mean a scene of five gold tops would leave a model 1.7 times the reference's calls, looks included. The one
tube gets 40 calls.

The reference works from known places and asks for no image, so its time says little about a model that has to
look. The time limit is therefore the budget times 12 s: for a model that takes about 12 s a reply, the call
budget and not the clock ends a job. A run of 10 minutes can end within that. A run that has ended still counts
for as long as the tubes it began with, and no others, are seated in the rotor. The lid has to be latched all the
same: a model that opens it after `END` and leaves it open fails with `lid_not_latched`, one that latches it again
with the load untouched passes, and one that takes a tube out fails with `not_running`.

The deadlines are about 3 and 1.5 times the reference's mean time on `lab_spin_batch`, rounded to 30 s: 150 s and
90 s. The reference presses START about 3 s before it ends: at 39 s with the smallest load and at 69 s at the
latest with the largest, so the 90 s job leaves it 21 s on a scene of five gold tops. The clock runs while a model
thinks.

## Human time

`human_time.py` gives the hands-on time of a practised technician standing at the bench from MTM-1 element times:
53 TMU (1.9 s) to take a tube from a rack and put it into a holder, 31 TMU to open the lid by its handle, 45 TMU to
shut it and press it onto its latch, 30 TMU to press START. `lab_load_one` is one tube; the batch jobs are counted
for the mean load of the public episodes, three gold tops and in two scenes of five one balance tube: 287 TMU,
10.3 s. Reading the labels and working out the load are not in it. The numbers are unverified: nobody has timed a
person at such a bench for this suite.

## The reference

`controllers.py` stands for a person who can see and read. It takes from the simulator which tube is which, where
each stands, where the holders are after the rotor has turned, the lid's angle and where the button is, and acts
through `get_state`, `move_pose`, `set_gripper` and `wait` only. There is no reference for code mode.

- A tube: fingers 28 mm apart over the cap, straight down, close fully at 40 N (the drive stalls on the cap and
  reports 15.8 mm and an object), straight up to 0.50 m above the base, across, down into the holder
  until the tube's end is a few millimetres above the seat, open, straight up. Holders are filled in the order that
  keeps the hand clear of tubes already in: 2 opposite, 3 at every other place, 4 as two opposite pairs. With 1 or
  5 gold tops one balance tube goes opposite the odd one.
- The lid: the hand is turned so that the fingers point at the wall and close around the bar handle. It rises
  first, stops 80 mm before the bar, looks at the lid's angle again (a brush on the way can move an open lid),
  goes in, and leads the bar along its circle about the hinge, to 92 degrees to open and to 3.5 degrees below shut
  to press the lid onto its latch; the arm reports `blocked` there, which is the latch holding.
- START: the closed fingertips push the button 7 mm past its face along the way it goes in, and come back.

`idle` ends the job at once and fails every job.

## What the simulation does not model

- The rotor is not spun. A run is the display counting down, the lamp, the locked lid; the rotor stays where it
  was, free on its spindle as before. Imbalance is arithmetic on the seated tubes' masses, not vibration: the
  machine does not shake, walk or make a noise, and the abort comes always 3 s after the start.
- Holders are rigid tubes fixed to the rotor head. Real swing-out buckets hang on trunnions and tip when touched.
- Under the pads a cap (16 mm) and a tube (13 mm) give about 0.05 mm a side at 20 N and 0.2 mm at 235 N, whatever
  the tube: a gripper closed on a cap reports 15.9 to 15.5 mm, on a tube 13.3 to 12.5 mm, on the lid's bar (14 mm)
  13.9 to 13.6 mm, and an object each time. The reported opening is within 0.15 mm of the true gap between the pads.
- Tubes are rigid, closed and evenly filled: no blood that sloshes, clots or separates, no cap that comes off, no
  glass that breaks. Every tube weighs 11 g; real fill volumes differ by a gram or more, which is what balance
  tubes are topped up for.
- The racks' places are 30 mm apart. Real racks for 13 mm tubes have about 20 mm; the 2F-85's fingers do not go
  between caps that close.
- The lid has no gas spring: it falls shut below 60 degrees and stays up above it, opens to 95 degrees, and its
  latch is torques on the hinge by its angle: it catches at 1.5 degrees, lets go with about 10 N at the handle,
  and a run locks it. There is no lid-open button, no emergency release, no window fogging.
- The machine has one programme, 10 minutes. There is no speed or time setting, no brake, no error other than
  `IMBALANCE`, no beep.
- Labels are flat textures, sharp, evenly lit, never smeared, torn or stuck on crooked.
- Nothing is scanned or logged; no gloves, no spill, no biohazard handling, no second operator at the bench.
