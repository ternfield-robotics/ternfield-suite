# pick

Order picking at a fulfilment station of a parts distributor, given in plain words to a robot that has only the
general interface (`docs/general-interface.md`). The robot takes retail packages out of a stock tote, or off a
belt, and puts the ordered ones into an order carton. An order names products by what is printed on their labels;
nothing else tells one package from its look-alikes.

| Task | Instruction | Calls | Time |
|---|---|---|---|
| `pick_one` | An order needs one item from the stock tote in front of the robot: {name}. Put it in the order carton on the robot's right, inside the carton and below its rim so that the carton can be closed. Nothing else may go into the carton. | 80 | 900 s |
| `pick_order` | Pick this order from the stock tote in front of the robot into the order carton on the robot's right: {lines, one per row, as "2 x Hex nuts M8, box of 100"} Every item has to end up inside the carton and below its rim, so that the carton can be closed. Nothing else may go into the carton. Items that are not on the order stay in the tote. | 250 | 2400 s |
| `pick_pack` | Pick this order from the stock tote in front of the robot into the order carton on the robot's right: {lines} The carton is a small one, so the items fit below its rim only if they are arranged with care. Every item has to end up inside the carton and below its rim, so that the carton can be closed. Nothing else may go into the carton. Items that are not on the order stay in the tote. | 250 | 2400 s |
| `pick_dwell_60`, `pick_dwell_120`, `pick_dwell_240` | The text of `pick_one`, then: The tote stays at the station for {60, 120, 240} s from now; then the conveyor moves it on to the next station. | 80 | 240, 300, 420 s |
| `pick_stream_5`, `pick_stream_10`, `pick_stream_20`, `pick_stream_40` | Mixed items are coming along the belt on the robot's left, one after another. The belt runs at a steady speed and does not stop, and items that reach its end fall into the returns bin. One of them is: {name}. Take it off the belt and put it in the order carton on the robot's right, inside the carton and below its rim. Leave the other items on the belt. | 150 | 900 s |

All jobs are at task version 8. Version 1 had a fault in the scene: the carton's floor, the tote's floor, the
table top and the belt were thin plates, and a package let go 0.15 m or more above one of them, leaning a degree or
two, went half through and stayed there, 30 to 40 mm deep in the plate; a light carton fell through the belt to
the floor. The judge then called it dropped. In version 2 each of these surfaces is solid for 0.15 m below its top
(`tests/test_pick_drop.py`). Version 2 also judges "at rest" over the last second before the look instead of
from the speed at one instant (see Scoring; `tests/test_pick_rest.py`). Version 3 corrects two things
the first Sol attempts at `pick_order` showed. The judge measured "within the walls" on a cylinder as wide as a
can's body over its whole height, so a can lying in the carton with its narrow cap against a wall was 1 mm outside
by that measure and the attempt failed; the measure now follows the solid the package collides with
(`tests/test_pick_inside.py`). And the instruction did not say that items must end below the rim, which the judge
requires; a can stood on a box, 5 mm above the rim, failed an attempt. From version 3 every instruction says so.
Version 4 changes no scene, no instruction and no rule of the judge. It stops packages that nobody touches from
moving. Up to version 3 a box lying flat on the floor of the tote or of the carton did not come to rest: MuJoCo found
the contacts under it from the overlap of box and floor, they came and went, and the box rocked by about 0.1
degree. In 600 s the stock in the tote crept up to 9 mm and turned up to 54 degrees, and a box set down a few
degrees askew in the carton turned up to 91 degrees where it stood. Now the unseen block under each of these two
floors has a 1 mm contact margin and lies 1 mm lower. A package rests at the same height to within 0.3 mm, the
contacts are found from the distance between box and floor, and nothing moves (`tests/test_pick_still.py`). On
the belt packages lay still before (0.1 mm against the belt while they rode on it), so the belt is unchanged.
Version 5 changes the robot, not the job: after a protective stop for contact force the controller takes the arm
back along the way it came until the contact reads under the limit, and the system text says so
(`docs/general-interface.md`). Version 6: the three modes of the general interface; the text and the tools every
model gets changed. Version 7: payload compensation in the general robot; jobs, scenes and scoring unchanged.
Version 8: the code tool loads the parts of numpy that numpy fetches on first use; before, `np.percentile` and
others raised ModuleNotFoundError (`docs/general-interface.md`).
Runs of different versions are not compared. The tools, the system text and the cameras are those of the general interface; no
tool result names a product, a package or a place.

## The workplace

- Robot: UR10e with a Robotiq 2F-85 on a pedestal, base 0.8 m above the floor. Cameras `wrist`, `cam_left`,
  `cam_right` (on stands behind the robot at head height, to either side), 640 x 480.
- Stock tote: a 600 x 400 x 220 mm container at the end of a roller conveyor in front of the robot, its floor
  0.56 m above the floor of the hall, its long side across. A seed shifts it by up to 20 mm and turns it by up to
  4 degrees.
- Order carton: an open corrugated box, 400 x 300 x 250 mm inside the flaps' fold, on the packing table on the
  robot's right. A seed shifts it by up to 20 mm and turns it by up to 5 degrees. It is fixed to the table. Its four
  flaps stand open and are drawn only: a package or a finger passes through them.
- Around it, out of reach: totes waiting on the conveyor, shelving with stock, a screen, a label printer and a tape
  dispenser at the back of the table.

## The packages

Sixteen products in ten package designs. The packages of one design have the same size, colour and layout and
differ in the printed text alone.

| Code | Name on the label | Package | Size, mm | kg |
|---|---|---|---|---|
| HB-0840 | Hex bolts M8 x 40, box of 50 | carton | 120 x 75 x 65 | 1.05 |
| HB-0860 | Hex bolts M8 x 60, box of 50 | carton | 120 x 75 x 65 | 1.40 |
| HB-1040 | Hex bolts M10 x 40, box of 50 | carton | 120 x 75 x 65 | 1.75 |
| HN-0800 | Hex nuts M8, box of 100 | carton | 95 x 70 x 55 | 0.52 |
| HN-1000 | Hex nuts M10, box of 100 | carton | 95 x 70 x 55 | 1.10 |
| FW-0800 | Flat washers M8, box of 200 | carton | 90 x 65 x 45 | 0.38 |
| WS-0440 | Wood screws 4 x 40, box of 200 | carton | 110 x 65 x 50 | 0.50 |
| WS-0560 | Wood screws 5 x 60, box of 100 | carton | 110 x 65 x 50 | 0.62 |
| CT-0200 | Cable ties 200 mm, box of 100 | carton | 215 x 70 x 40 | 0.14 |
| SG-0100 | Safety glasses, clear | carton | 165 x 65 x 55 | 0.07 |
| PO-0400 | Penetrating oil, 400 ml | spray can | 65 dia. x 200 | 0.39 |
| SS-0400 | Silicone spray, 400 ml | spray can | 65 dia. x 200 | 0.38 |
| BC-0500 | Brake cleaner, 500 ml | spray can | 65 dia. x 235 | 0.47 |
| CF-0250 | Cutting fluid, 250 ml | bottle | 58 dia. x 150 | 0.30 |
| TL-050M | Threadlocker, medium strength, 50 ml | bottle | 40 dia. x 110 | 0.085 |
| TL-050H | Threadlocker, high strength, 50 ml | bottle | 40 dia. x 110 | 0.085 |

A carton carries its label on the top face and on both long sides. A can or a bottle carries a label that goes round
it, with the printed panel twice, on opposite sides; a can's panel reads around the can, a bottle's along the
bottle. A can or bottle that stands shows a camera above it only its cap: its label is read from the side. A label
shows the name, the article code and a bar pattern; it is generated from the catalogue (`labels.py`) with the fonts
in `ternfield/families/pick/fonts` and is the same in every episode. The name line is legible in a wrist image taken
with the camera 0.15 to 0.25 m from the label (the camera sits 0.115 m behind the tool centre point); from the two
fixed cameras the design can be told, the text cannot.

Every package is one rigid body: a box, or a cylinder with a narrower cylinder as its cap or neck. The mass is
spread evenly. Board on board, tinplate and plastic have a friction of 0.5 to 0.6.

## The jobs

`pick_one`: five different packages stand upright in the tote, at least 60 mm from each other and from the walls.
One is ordered; none of the others is of its design.

`pick_order`: nine packages lie close together, at least two on their side and at least two pushed up against
another. The order has three lines and four units: one line asks for two units, and the tote holds exactly two of
that product. One ordered product has a look-alike in the tote that is not ordered, and two more packages that are
not ordered are look-alikes of each other.

`pick_pack`: the order is five or six units over three or four lines, all of them folding cartons. They stand
upright in the tote in four rows across it, their long sides along the row, at least 15 mm from each other and
from the walls, together with two or three packages of products that are not ordered, which may be cans or
bottles. A package is up to 4 mm and 3 degrees off its row. The order carton is the smallest of twelve stock
sizes (300 x 220 to 400 x 300 mm outside, 60 or 70 mm deep inside) that takes the order side by side; see The
small carton.

`pick_dwell_60`, `pick_dwell_120`, `pick_dwell_240`: the scene of `pick_one` for the same seed, package for
package. The tote stays for the time the instruction names and then leaves; see The tote that leaves.

`pick_stream_5`, `pick_stream_10`, `pick_stream_20`, `pick_stream_40`: the tote is empty. Five packages ride on the returns belt one after another,
with 120 to 220 mm of free belt between them: the ordered one, one look-alike of it and three others, in an order
the seed sets. Cartons stand or lie on a long side; cans and bottles lie, as they do after induction. The four jobs
differ only in the belt's nominal speed, in mm/s, and draw the same scenes. On the public
seeds the ordered package would pass the end of the belt 118 to 414 s after the start at 5 mm/s, 59 to 207 s at
10 mm/s and 15 to 52 s at 40 mm/s.

A can or bottle that lies down, in the tote or on the belt, is rolled so that one of its two printed panels faces
up, within 30 degrees.

A seed sets which products are there, where and how they lie, the shifts and turns of the tote and the carton, the
order, and in the stream jobs the belt's speed within 10 % of the nominal one. A package's number in the model says
nothing about what it is.

What the scenes promise: as a job starts, every ordered package in the tote has a grip from above that the open
2F-85 fits around with 8 mm to spare and that the arm can come down to from where it stands at the start, with its
wrist clear of the tote's rim and of the other packages. Packages that are not ordered may stand in the way of a
different grip.

## The belt

Only the scenes of the stream jobs have it. A flat belt 280 mm wide, its top 0.78 m above the floor (20 mm below
the robot's base), comes out of an induction tunnel behind the robot and runs along a line 0.60 m to the left of
the robot's base. It ends at a head roller 0.40 m in front of the base; under the roller stands the returns bin.
Side rails stand 30 mm above the belt. The belt never stops and nothing the robot can do stops it.

The packages are carried by friction alone (0.6) and can be pushed, turned, rolled or knocked off like any other
thing. A can or bottle lying on the belt has a rolling resistance (2 mm) and stays where it lies unless pushed. The
first one's middle is 0.12 to 0.30 m behind the robot's base when the job is given. A package whose middle passes
the head roller tips over into the bin. When that is the ordered package, or when the ordered package lands on the
floor, the attempt ends there (`end_reason` `task_over`). Neither the instruction nor any tool result says the
speed.

## The small carton

Only `pick_pack` has it. The carton stands where the order carton of the other jobs stands and is fixed to the
table. Its inside is 5 mm or more higher than the tallest ordered unit standing, and at least 10 mm lower than the
lowest way to lay one ordered unit on another, so a unit that ends on top of another is above the rim. The units'
footprints cover at least half of the carton's floor: an order is drawn again until the smallest stock carton that
takes it is that full.

A carton takes an order when `arrange.py` finds a plan for it: the units stand in up to three rows, end to end,
10 mm or more apart and from the walls, with 26 mm between two rows and between a row and a wall. That is the room
a finger of the 2F-85 needs, because the gripper takes a folding carton only across its width. The plan also gives
the sequence, and for each unit the height above the floor at which the open gripper is clear of the walls and of
the units that are there already: 4 mm where nothing is in the way, up to 40 mm where the gripper's linkage would
touch a wall or a taller neighbour. The half that the footprints cover is close to what this gripper allows in a
stock carton; a share of 55 % was reached by 1 random order in 100.

## The tote that leaves

Only the dwell jobs have it. The stock tote stands on a right-angle transfer at the end of the tote line, clamped.
When the time the instruction names is up, the clamp opens and the transfer carries the tote sideways onto a
take-away roller conveyor on the robot's left: 0.5 m/s2 up to 0.3 m/s, 2.0 m, and down to a stop at the next
station, where its nearest corner is 1.7 m from the robot's base. The run takes 7.3 s. What is in the tote rides
along by friction on its floor. Nothing the robot does or reports starts or delays the run. After the run the
pick position is plainly empty in `cam_left` and `cam_right`, and `cam_right` shows the tote at the next station.
`cam_left` does not show the next station.

The drive holds a speed and can push no harder than belts and rollers grip a tote of this weight (0.4 of the
weight of the tote and what is in it: 8 N for the empty 2 kg tote, 19 N with the stock of one measured scene). A tote that runs into the arm is therefore held back by it,
without a protective stop, and goes on when the arm is out of its way.

The attempt ends (`end_reason` `task_over`) when the tote has stopped at the next station with the ordered package
in it. The end takes effect when the tool call during which the tote stopped returns, so a wait that is running
runs to its end. An attempt in which the ordered package is out of the tote by then runs on to its usual limits, which leave
180 s after the tote's time to put the package into the carton.

## Scoring

The judge looks 2 s after the episode has ended. An attempt passes when all of this holds:

- exactly the ordered units, by product and count, are in the order carton: wholly within its inner walls, below
  its rim, at rest;
- nothing else is in the carton, and no package hangs over its edge;
- the gripper touches no package;
- every other package is where it may be: in the tote, and in the stream jobs also on the belt or in the returns bin.

A package in the carton is at rest when, in the last second before the judge looks, its middle has moved less
than 5 mm and it has turned less than 5 degrees. The speed at the instant of the look is not used: the contact of a
carton lying still on a floor now and then chatters for a few hundredths of a second (turn rates up to 0.7 rad/s
were measured) without moving the carton by a millimetre, and in the validation of this version that would have
failed one correct placement of the reference in 20 on `pick_stream_20`.

The diagnosis is the first code that applies: `holding_package`, `package_dropped` (a package on the floor, on the
table or anywhere else it must not be), `item_not_inside_carton`, `wrong_item_in_carton`, `order_incomplete`,
`item_not_at_rest`. In the stream jobs, an order that is incomplete because the ordered package was never lifted is
`ordered_fell_off_end`, `ordered_knocked_off` or `ordered_on_belt`. In the dwell jobs, an order that is
incomplete because the ordered package is in the tote and the tote has left the pick position (0.30 m or more) is
`ordered_left_with_tote`. `pick_pack` has the codes of `pick_order`: a unit that lies on another, or leans on one,
and reaches above the rim is `item_not_inside_carton`.

Metrics: `units_correct_in_carton`, `units_wrong_in_carton`, `packages_dropped`, `packages_lifted` (a pad of each
finger on the package and its middle 15 mm above where it lay), `packages_in` (how many packages are in each kind
of place) and `protective_stop`. The stream jobs add `belt_speed_mm_s`, `time_on_belt_s` (from the start until the
ordered package's middle would pass the head roller untouched), `lifted_before_end`, `lifted_at_s`,
`taken_before_end_m`, `left_belt` and `left_belt_at_s`. The dwell jobs add `dwell_s`, `tote_released_at_s`,
`tote_travel_m`, `lifted_at_s` and `lifted_before_release`.

A package counts as in the tote when no part of it is beyond the tote's walls and its middle is below the rim, so a
package that leans on another inside the tote is still in it. In the dwell jobs the tote is judged where it
stands, at the pick position or further along the conveyor. In `pick_pack` the walls and the rim are those of the
small carton.

## Human time

`human_time.py` gives the hands-on time of a practised picker as BasicMOST-style general-move sequences: 40 TMU to
take a unit and lay it in the carton, 30 TMU to read a label. The framework stores the basis as MTM-1 time units.
The numbers are unverified: nobody has timed a person at such a station for this suite.

## The reference

`controllers.py` stands for a person who can see and read. It takes from the simulator which package is which and
where each lies, and acts through `get_state`, `move_pose`, `set_gripper` and `wait` only. It grips from above,
carries at 1.28 m above the floor and sets a package down on the carton's floor, or lets it go from up to 0.10 m
above its support where the wrist cannot go deeper. It chooses the place in the carton again once the arm stands
over it, because a can gripped near its top can turn between the pads on the way. In the stream jobs it takes the
belt's speed from two looks 0.5 s apart, waits 0.20 m over the belt at least 5 s of travel ahead of the ordered
package (and no further up the belt than level with its base), comes straight down when the package is under the
gripper, lifts it and goes by way of the start pose to the carton. In the dwell jobs it does what it does in
`pick_one`, at once. In `pick_pack` it works out the plan of The small carton for the whole order before it takes
the first unit, and sets each unit down at its place in the plan's sequence, opening the fingers 8 mm wider than
the unit.

`naive` is a second scripted controller, registered for the whole family. It takes the ordered units one after
another and lets each go over the middle of the carton with its underside 10 mm above the rim. That fills the
roomy carton of `pick_one` and fails `pick_pack`: the units pile up in the middle, the second or third already
lies on the rim, and on 16 of the 20 public seeds the arm then sets a unit down onto the pile and ends in a
protective stop with the unit in the gripper. On a stream job it stops at once.

## What the simulation does not model

- Packages are rigid and evenly filled. Board does not dent, a carton does not open, a bottle does not leak, a can
  does not roll its contents. A real 1.75 kg carton of bolts held by two fingers on its long sides may bulge or slip.
  A carton touches things with a convex mesh of its eight corners: as plain MuJoCo boxes, cartons at rest on the
  tote's floor were now and then thrown over by a false deep contact.
- A package that falls lands softly: it sinks up to about 15 mm into the surface for a few hundredths of a second
  and comes back up. Nothing breaks or dents, whatever the height.
- Labels are flat textures, sharp, evenly lit and never torn, wrinkled or hidden under a strap or a film. There is
  no glare. A package can lie with every printed face hidden only if it is a carton lying on a labelled side with
  the other one against a neighbour; the top label of such a carton then faces sideways.
- The tote holds five or nine packages in one layer. Real stock totes hold more, stacked, with dividers or bags.
- The order carton is fixed to the table and its flaps do not collide. There is no dunnage, no packing list, no
  closing or taping of the carton.
- Nothing is scanned: there is no bar-code reader and the bar pattern on a label encodes nothing.
- The tote conveyor does not move; no tote arrives during a job, and a tote leaves only in the dwell jobs.
- `pick_dwell_*`: the tote is one body on a slide, pulled by a drive with a force limit. Belts and rollers are
  drawn and do not turn; the tote does not rattle, skew or slip on them, and it passes over the conveyor's frames
  without touching them. It leaves exactly on time. A real station would announce the release with a signal and
  would have a light barrier that keeps a tote from starting under an arm; here a tote that meets the arm pushes
  on it with its drive force until the arm moves away. The tote cannot be lifted off its slide: its rim is thicker
  toward the inside, and a gripper that is deeper in the tote than the rim when the tote runs into it ends with its
  linkage under the rim, so that lifting straight up gives a protective stop. No next tote arrives.
- `pick_pack`: only folding cartons are ordered. A can or bottle would have to be laid down to end below the rim
  of a carton this low, and that is a different job. The cartons are rigid blocks with sharp edges, so a unit
  let go 40 mm above the floor lands flat and does not bulge or catch a neighbour's flap. The small carton does
  not slide or lift when it is pushed, its walls do not give, and its flaps, drawn lying on the table, touch
  nothing. There is no dunnage and no rule for which side faces up beyond how the units come to lie.
- The belt is a rigid plate that moves under what lies on it (as in `shop`); it has no tracking error, no joints
  to catch on and no accumulation. The induction tunnel and the scanner frame over the belt are scenery.
- The packages on the belt do not touch each other and none lies on another.
- No person works at the station and there is no light curtain or safety scanner.
