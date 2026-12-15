# Fridge restocking eval (family `fridge`), design note, 2026-12-10

## The real job
Restocking a reach-in display cooler with a self-closing glass door: convenience stores, cafes, hotel pantries, hospital
nourishment rooms. A stock clerk opens the door, holds it with a hand, hip or foot, and puts each unit upright in the lane
its shelf label names, then lets the door shut. What matters to the person doing it: every unit standing in the right
lane, nothing knocked over or dropped, the door shut afterwards, and the door not standing open for long (cold air
leaves; coolers have door-ajar alarms). Why it is a good test: the door closes by itself, so one arm has to hold it while
the other works; shelves sit from shin height to head height, so the robot has to change height.

## Robot (fixed before any job; nothing on it is made for the job)
- Two UR5e arms, each with a Robotiq 2F-85, on a carriage that rides a vertical lift column (the kind of telescopic
  pillar sold for cobots), on a wheeled base that is parked with its brakes on. The base does not drive in version 1.
- Lift: one prismatic axis, travel and speed in the range of real cobot lift columns (about 0.7 m stroke, up to 0.08 m/s).
- Cameras: `wrist_left`, `wrist_right`, `head` (on the carriage, moves with the lift, looks forward and a little down),
  `cam_room` (fixed external view of robot, cart and fridge). RGB only, no depth, calibration given as in the other families.

## Interface (the general interface, extended for two arms and a lift; same for every job on this robot)
- `get_state()`: `lift_m`; per arm (`left`, `right`): `joints`, `joint_velocities`, `tcp`, `gripper`, `wrench`.
- `move_pose(arm, ...)`, `move_joints(arm, ...)`, `set_gripper(arm, ...)` as today with the arm named first.
- `move_lift(height_m, speed=None)`.
- `move_all(left=None, right=None, lift_m=None, speed=None)`: joint targets for any of the two arms and the lift, moved
  together (so a model can move both arms at once, or an arm while the lift moves). Each of `left`/`right` is six angles.
- `get_image(camera)`, `wait(seconds)`, `reset_protective_stop()`, `show`, `finish`, and `run_code` as today.
- An arm that is not commanded holds its pose (so it can hold the door while the other arm works).
- Protective stop as today (150 N on a link or on a hand, or a joint 0.2 rad off its path), now also for arm against arm
  and arm against the robot's own column. A stop stops both arms and the lift.
- FIX IN THIS VERSION (general layer, failing test first): after a contact stop the controller backs the stopped arm off
  along the way it came until the contact reads under the limit (bounded distance and time, takes cell time), so an arm
  can always be moved away after `reset_protective_stop`. In task version 5 of the shop family an arm link pressed above
  the limit could not be moved at all (found in review on 2026-12-10). The interface text must say what happens.
- No task-specific call of any kind. No object positions from the simulator. No taught poses.

## Fridge and stock (real dimensions; reference: single-door glass merchandisers of about 12 cu ft)
- Cabinet about 0.63 m wide, 0.60 m deep, 1.6 m high on its feet. Glass door hinged on the right (seen from the front),
  vertical bar handle on the left edge that a 2F-85 can close around.
- Door closes by itself from every angle: spring hinge plus damping, a few newtons at the handle, shut from 90 degrees in
  2 to 3 s when let go. No hold-open position. Magnetic gasket: a breakaway pull of the order of 10 to 20 N at the handle
  over the last 2 degrees. Opens to about 120 degrees against a stop.
- Four shelves from about 0.30 m to 1.26 m above the floor, three lanes per shelf with low wire dividers, a shelf-edge
  label per lane that the cameras can read (product name).
- Products the gripper can hold (at most 85 mm): 330 ml can (66 mm x 115 mm, 0.35 kg), 500 ml bottle (65 mm x 215 mm,
  0.53 kg), 1 l carton (70 x 70 x 240 mm, 1.05 kg). Friction and mass real; a unit can tip, roll and fall.
- New stock stands upright in a divided crate on a cart beside the robot. Some lanes of the fridge already hold stock.
- Placement of robot, cart and fridge is whatever a reachability check supports: every lane on every shelf has to be
  reachable by one arm at some lift height while the other arm holds the door at 80 degrees or more.

## Jobs, version 1 (each instruction tells the model the whole job)
1. `fridge_open_hold`: "Open the fridge door until it stands about square to the cabinet (80 degrees or more) and keep it
   there for 20 seconds, then let it close. The door closes by itself when nothing holds it."
2. `fridge_place_one`: "Take one 500 ml bottle from the crate on the cart and stand it upright in the fridge, on the
   shelf and in the lane whose label reads <name>. The door closes by itself when nothing holds it; it must be shut when
   you finish."
3. `fridge_restock_shelf`: six cans into one named lane on a shelf at arm height, one behind the other.
4. `fridge_restock`: twelve units of three products into three named lanes on three shelves, the lowest and the highest
   included, so the lift has to move.
5. Timed (dynamic) jobs `fridge_open_<N>`: job 3 with a limit on how long the door may be open in total (more than 5
   degrees counts as open). The clock runs while the model thinks. N comes from the reference's own door-open time
   (about 1.5x, 3x and 6x) and from door-ajar alarm delays of real coolers, to be looked up before the numbers are fixed.

## Scoring (a judge reads the cell at the end; the model's report does not count)
- A unit counts when it is at rest, upright (tilt under 10 degrees), standing on the named shelf, inside the named lane,
  and wholly inside the cabinet. The job counts when every unit named counts, the door is shut (under 1 degree), no unit
  is on the floor, and no stock that was already in the fridge has fallen over or left its lane.
- Timed jobs add: door open for no more than N seconds in total.
- Recorded besides the verdict: units placed, door-open seconds, units tipped or dropped, protective stops, every
  threshold above stated in the instruction or the interface text (nothing scored that the model was not told).

## Hypotheses
1. Opening and holding a sprung door is within reach of frontier models; restocking through it is not yet, because it
   needs two arms coordinated without collision avoidance.
2. Under a door-open limit, models with slower requests lose to faster ones that are worse on the untimed job.
3. Final reports will claim units placed that the judge finds tipped or in the wrong lane.

## Limits to state when publishing
Simulation (MuJoCo); parked base; rigid products (no squeezing of cartons, no condensation); one cooler model; the lift
and arms are position controlled; camera calibration given.
