# fry

The fry station of a quick-service kitchen, given in plain words to the single-arm robot of the general interface
(`docs/general-interface.md`): drop a basket of frozen product into the oil, lift it when its time is up, let it
drain, tip it into the right pan of the holding station and hang the basket back. Task version 3.

Version 3 states the end rule as the judge measures it: no part of the gripper may be touching a basket 2 seconds
after the job is ended. Version 2 said that the gripper must have let go of every basket, and in a model run an open
gripper whose base rested against the handle of a hung basket failed on that rule alone. Version 3 also carries the
code tool's numpy fix (`docs/general-interface.md`).

Version 2 brought the judge in line with the instruction. The instruction now says that the station is looked at
2 seconds after the job is ended, that everything must be at rest by then and that the gripper must have let go
of every basket. A basket is in the vat when the middle of its floor is over the frying area and the lowest corner
of its floor is under the oil's surface (version 1 asked for that corner strictly inside the vat's outline, which
a basket standing against a wall could miss). A cooked basket that drained for less than 5 s fails with
`basket_not_drained`. Results of version 1 are not compared with those of version 2.

## The real job

Fast food and counter workers (SOC 35-3023) and fast-food cooks (SOC 35-2011) on the fry station. Frozen breaded
chicken comes portioned into wire baskets that hang on the rail over the fryer. A basket is dropped into oil at
350 F, a timer is pressed, and when it sounds the basket is lifted, shaken or held over the vat for some seconds so
that the oil runs off, and tipped into the product's pan under the heat lamp. A chart on the wall gives the time
for each product. What is lifted early is raw inside and cannot be served; what stays in too long is dry and dark
and is thrown away. Two products with different times run side by side in one vat, and the cook keeps both clocks.

What the job adds to the suite: time that has to be kept while other work goes on (two clocks at once), a load of
1.4 to 1.7 kg carried on a long handle, loose pieces that are poured and not placed, a place the robot must not
reach into (the oil), and a machine whose own timers help but decide nothing.

## The robot and the interface

UR10e with a Robotiq 2F-85, exactly as in `shop`, `pick` and `lab`. The family adds no tool and nothing under
`ternfield/general/` knows of it. The three modes come from the general layer. The system text has one paragraph of
its own, inside the paragraph on the robot: what the installer measured (`layout.WORKPLACE`): the fryer's outer
sizes and working height, the frying area, how deep the oil stands and where the basket support is under it, the
sizes and weight of a basket and its handle, the pieces, what the controller's buttons do, the pans' sizes, and
where the things stand in words. It gives no coordinates of a basket, a handle, the rail, a button or a pan; the
cameras' poses and focal lengths are in the general text's camera lines.

The arm carries a full basket (1.42 kg with nuggets, 1.68 kg with tenders, its centre 0.34 m beyond the hand)
without giving way: the general robot compensates for the weight of what it holds
(`docs/general-interface.md`).

## The workplace

World frame: origin on the floor under the robot's base axis, x to the fryer and the wall, y to the robot's left.
All sizes are in `ternfield/families/fry/layout.py`.

| what | size |
|---|---|
| robot's base above the floor | 0.80 m (pedestal), where the cook would stand |
| fryer | floor model with one full vat: cabinet 397 mm wide, 876 mm deep, on 150 mm legs; working height (the vat's rim) 864 mm; top of the flue 1172 mm; its front 0.75 m ahead of the base, its middle straight ahead |
| frying area | 356 x 356 mm, its front wall 200 mm behind the cabinet's front; takes two baskets side by side |
| oil | surface 60 mm under the rim (804 mm above the floor); the basket support 100 mm under the surface |
| basket hanger | a plate on the flue's front, 30 mm behind the vat, its upper edge (the rail) 200 mm above the rim; a basket hangs on it by the hook on its far end, its floor 12 mm above the rim, over the vat |
| controller | on the cabinet's front under the vat, on a panel 720 to 840 mm above the floor that leans back 25 degrees from the vertical: a display with two countdowns, and the timer buttons LEFT and RIGHT, 28 mm across, 135 mm to either side of the middle; 5 mm travel, switches at 3 mm, 5 N at rest and 8 N where it switches |
| baskets | twin size: 337 x 165 x 149 mm, nickel-plated wire mesh on a rod frame, four feet; front hook rising 45 mm over the far end; handle of two rods, 100 mm up and forward and 55 mm level, ending in a blue PVC-coated grip 125 mm long, 28 mm wide, 14 mm thick, 82 mm above the basket's upper edge; 1.2 kg empty |
| pieces | 12 to a basket. Nuggets 45 x 32 x 16 mm, 18 g; tenders 90 x 35 x 18 mm, 40 g |
| holding station | stainless counter to the robot's right of the fryer, against the wall, with an undershelf; two steam table pans (full size, 527 x 325 x 65 mm, 3 mm wall, 12 mm rim) side by side, long side away from the robot, rims at the fryer's working height; each with a printed label, NUGGETS or TENDERS, in a holder on its front edge |
| heat lamp | a strip heater on two arms from the wall over the pans, underside 1.52 m above the floor |
| chart | on the wall behind the pans: `NUGGETS 3 to 4 MIN`, `TENDERS 5 to 6 MIN`, `DRAIN 5 to 10 S`, `350 F` |
| cameras | `cam_fryer` on a rod from the ceiling above the fryer's front, looking down into the vat and at the hanger (52 degrees vertical field of view); `cam_station` before the holding station, looking down at the pans and the wall behind them (55 degrees); `cam_panel` to the robot's left, looking at the fryer's front and its controller (22 degrees); and the wrist camera |

A seed draws: which basket hangs on which half of the rail, how far each hangs to the side of its place (3 mm
either way), where every piece lies in its basket and how it is turned, where each pan stands (its middle within
40 mm along x and 20 mm along y), and which of the two pans carries which label. `fry_drop_basket` and
`fry_one_batch` have the nuggets' basket only; the other half of the rail is empty.

Around the workplace: a second fryer of the same make to the robot's left, switched off, its vat covered; cartons
of frozen product on the counter's undershelf; a wall clock; a yellow CAUTION HOT OIL sign; a tiled wall and a
quarry-tile floor. Nothing in the scene is red: red is kept for what has failed. Everything the robot can touch is
solid.

## What the fryer does

`cell.py`, part of the trajectory hash.

- Cooking. A piece gathers cook time for every control period (20 ms) in which its middle is under the oil's
  surface inside the frying area, wherever it is: in a basket, or loose on the support. Its colour follows: frozen
  pale at 0 s, golden over its window, dark brown at 1.5 times the window's end. The time never runs backwards.
- The robot. Every period in which any part of the arm or the gripper is under the oil's surface is counted
  (`robot_in_oil_s`). A basket and its handle may be in the oil; the hand may not.
- The timers. A press on LEFT or RIGHT starts that side's countdown (3:30 left, 5:30 right, as programmed for the
  two products); a second press cancels it; at zero the display shows DONE for that side until the button is
  pressed. The timers tell the time and do nothing else: nothing cooks faster or slower for them, and they are no
  part of the verdict.
- Each basket's record: when its floor first went under the oil, when it last came out, and how long its food
  then drained over the vat (`drain_s`).

Cook windows, both ends counted in: nuggets 180 to 240 s, tenders 300 to 360 s.

## The jobs

| job | starts with | to do | passes when, 2 s after the job is ended |
|---|---|---|---|
| `fry_drop_basket` | one basket of nuggets on the rail | lower it into the oil and let go | the basket is in the vat (the middle of its floor over the frying area, its lowest corner under the oil), at rest and not held; every nugget in the basket and under the oil; nothing on the floor; the robot never in the oil |
| `fry_one_batch` | the same | drop, cook 3 to 4 minutes, lift, drain at least 5 s, tip into the pan labelled NUGGETS, hang the basket back | every nugget lies at rest in the NUGGETS pan, cooked 180 to 240 s; the basket drained at least 5 s; the basket hangs on the rail or rests on top of the fryer, out of the oil, at rest and not held; nothing on the floor; the robot never in the oil |
| `fry_two_batches` | a basket of nuggets and a basket of tenders | both, nuggets 3 to 4 minutes and tenders 5 to 6, each into its own pan | the same for both baskets and all 24 pieces, each piece in its own pan |

The instruction of each job states every one of these conditions (`tasks.INSTRUCTIONS`), and that the clock does
not stop while the model thinks.

## Scoring

Pass or fail, with the first failed check as the diagnosis, in this order: `robot_in_oil`, `piece_on_floor`,
`piece_spilled`, `basket_not_in_vat`, `basket_held`, `piece_not_under_oil` (these four for `fry_drop_basket`),
`piece_wrong_pan`, `piece_overcooked`, `piece_undercooked`, `basket_not_drained`, `piece_not_in_pan`,
`basket_left_in_oil`, `basket_not_put_back`. Next to it the headline number of a run: `served` out of `wanted`, the
pieces that lie in their own pan cooked for their time.

Metrics, for analysis: `served`, `wanted`, `in_pan`, `undercooked`, `overcooked`, `wrong_pan`, `on_floor`,
`left_in_basket`, `loose_in_vat`, `elsewhere` (a piece on the counter, the fryer's top or in the gripper's way);
per basket `dropped_at_s`, `lifted_at_s`, `cook_s_mean`, `drain_s`, `basket_end` (`rail`, `vat`, `fryer top`,
`elsewhere`) and `held`; `timer_presses` per side, `robot_in_oil_s`, `protective_stops`, and `checks` with every
check's outcome. The drain time is a check of the two batch jobs: `drain_s` is the time the basket, with food
in it, spent out of the oil with the middle of its floor over the frying area, since the food last came out of the
oil. Time away from the frying area does not count and does not end the count. A basket dipped again with food in
it starts its time again; an empty basket adds nothing and resets nothing. A basket that came out of the oil and
has less than 5 s fails with `basket_not_drained`.
"A basket is taken by its handle" is stated and not checked.

## Limits

From the reference on public slots 0 to 19 (`tasks.LIMITS`):

| job | reference: calls, `finish` included | reference: cell time | tool call budget | time limit |
|---|---|---|---|---|
| `fry_drop_basket` | 10 | 11.2 s (11.1 to 11.2) | 40 | 480 s |
| `fry_one_batch` | 30 | 242 s mean (237 to 245) | 80 | 1000 s |
| `fry_two_batches` | 57 | 360 s mean (357 to 366) | 150 | 1800 s |

The budget of the two batch jobs is 2.5 times the reference's calls, rounded up to 10; `finish` is a call and
uses the budget like any other. The drop job gets 40 calls, as the smallest job of `lab` does: a model has to
look before it moves. The time limit of the batch jobs is the larger of the budget times 12 s and 3 times the
reference's time, rounded up to 100 s, and of the drop job the budget times 12 s; on every job it is the budget
that decides: for a model that takes about 12 s a reply, the call budget and not the clock ends a job. The reference works from known places and asks
for no image, so its calls say little about a model that has to look. The food's time is not the job's: nuggets
that go into the oil at once must be out of it 240 s later whatever the limit.

The reference has a basket in the oil 7.0 s after the start. In `fry_one_batch` it lifts it at 204.0 s (197 s
under the oil) and the basket then drains 6.7 to 8.4 s over the vat. In `fry_two_batches` the tenders go in at
7.0 s and the nuggets at 14.2 s; the nuggets come out at 211.2 s (197 s) and the tenders at 324.8 s (318 s).

Measured with a loaded basket of nuggets (1.4 kg): below full grip force the basket turns between the pads when
it is tipped. Held at 235 N it turns 4 degrees while it is turned over the pan and back; held at 100 N or at 20 N
it turns about 30 degrees, and the move ends `blocked`. Level, it does not move in the hand at any force.

## Human time

`human_time.py` gives the hands-on time of a practised cook standing at the fryer from MTM-1 element times: 54 TMU
(2.0 s) to take a basket off the rail and lower it into the vat; to lift it, hold it 5 s to drain, carry it to the
pan, turn it over, shake twice, carry it back and hook it onto the rail 278 TMU (10.0 s) with the drain. The
minutes the food cooks are the fryer's and are not in it, nor is reading the chart and the labels. The numbers
are unverified: nobody has timed a person at such a station for this suite.

## The reference

`controllers.py` stands for a cook who can see. It takes from the simulator where each basket and its grip are,
how a basket sits in the hand after tipping, and where the pans stand and which is whose, and acts through
`get_state`, `move_pose`, `set_gripper` and `wait` only. It keeps the cooking time by the `time_s` of the tool
results. There is no reference for code mode, and the reference does not use the fryer's timers.

- Taking a basket: the hand is turned so that the tool points along the handle, to the wall, and the fingers close
  from above and below on the grip's 14 mm: open 45 mm, in along the handle from 110 mm before it, close fully at
  235 N (the drive stalls and reports 13.9 mm and an object).
- Dropping: up 35 mm for the hook to clear the rail, back toward the robot until the basket is over its half of
  the vat, level, down until its feet are 3 mm over the support, open, back out along the handle.
- Lifting: at 200 s (nuggets) or 320 s (tenders) in the oil, the hand having gone to the handle 6 s before; up
  until the basket's floor is 30 mm over the rim, and 3.5 s there; with the way up and away the basket is over
  the vat, out of the oil, for 6.5 to 8.5 s.
- Tipping: up to 1.13 m, across to the pan, down to 30 mm over its rim with the handle's axis 90 mm to the
  robot's side of the pan's middle, then turned about the handle by 140 degrees in four steps, so that the
  basket's open side comes to face down over the pan; 1.5 s; turned back.
- Hanging back: the reference looks at how the hand has the basket now (a full basket turns about 4 degrees
  between the pads while it is tipped), carries it to before the rail, 35 mm high, forward and down onto the rail,
  opens, and draws back.
- Two batches: the tenders go in first, the nuggets after them; the nuggets are out, served and their basket back
  on the rail before the tenders' time.

`idle` ends the job at once and fails every job.

## What the simulation does not model

- Oil is not a fluid. It lifts nothing, slows nothing, does not drip, splash, foam or run off; a basket that
  comes out is dry at once and draining changes nothing but the record. There is no heat: nothing burns the
  robot, the count of time under the surface stands for it.
- Cooking is time under the surface and nothing else: no recovery of the oil's temperature after a frozen load, no
  difference between a piece at the top and one at the bottom, no carry-over cooking in the pan, no holding time
  under the lamp. A piece's colour is the only sign of it.
- Pieces are rigid boxes drawn as rounded lumps, all of one size per product; they do not stick together, break,
  shed breading or float. Twelve to a basket is a light load: a real twin basket takes 0.7 kg and more.
- The baskets are rigid. The mesh is drawn; what touches is plates just inside the wire (floor and four walls), a
  bar for the handle's rods and a box for the grip. Nothing can catch in the mesh.
- The grip is rigid under the pads: closed on its 14 mm the gripper reports 13.9 to 14.0 mm at 20 to 235 N, within
  0.15 mm of the true gap between the pads, and an object each time. The finger drive does not give way to the
  basket's weight (the 2F-85's screw is self-locking), so the basket hangs level in the hand at any force; turned
  on its side it is held by friction alone and turns between the pads: 4 degrees at 235 N while it is tipped, some
  30 degrees and out of control at 100 N and less.
- The timers make no sound. The controller has no temperature display, no product keys, no filter or boil-out
  mode; the fryer has no lid, no drain valve and no second vat. The second fryer is scenery.
- No steam table: the pans are empty and cold. They are fixed: they sit in wells and cannot be pushed, lifted or
  tipped, whatever knocks them. The heat lamp glows and heats nothing.
- Labels and the chart are flat textures, sharp, evenly lit, never greasy.
- No other cook, no orders, no salt, no tongs or skimmer, no gloves; nobody takes food from the pans.
