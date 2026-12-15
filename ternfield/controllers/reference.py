"""Scripted reference planner.

It sees only what the agent interface's state-mode `observe()` returns and emits
primitives that map 1:1 onto the `move_tcp` and `set_gripper` tools, so both
interfaces can execute the same plans. For the ladder tasks one plan handles one
cube: the first that is not yet where it belongs. In orders_N it reads the open
order from each observation, so it goes on to the next order by itself. The dynamic task has its own
controller in `reference_belt.py`.
"""

import math

import numpy as np

TRAVEL_Z = 0.10
MOVE_CHUNK = 0.18
GRASP_MARGIN = 0.025
MIN_GRASP_Z = 0.018
RELEASE_GAP = 0.004

# Ladder tasks: cubes go to the four quarters of a large tray and are released with the
# fingers opened only a little, so that neither a neighbour nor the rim is touched.
TRAY_SLOT_OFFSET = 0.032
NARROW_RELEASE_MARGIN = 0.012
PLACED_TOLERANCE = 0.006
STACKED_OFFSET = 0.012
TOWER_TRAVEL_Z = 0.13

PUSH_OPENING = 0.03
PUSH_Z = 0.02
PUSH_TRAVEL_Z = 0.08
PUSH_BACKOFF = 0.045
# Pad edges that meet the block, measured from the TCP along the gripper's forward axis.
PAD_FRONT = 0.014
PAD_BACK = -0.012
PAD_CENTRE = 0.008
PAD_THICKNESS = 0.005
WRIST_RANGE = 1.9


def move(x, y, z, yaw=None) -> dict:
    return {"tool": "move_tcp", "args": {"x": float(x), "y": float(y), "z": float(z), "yaw": yaw}}


def grip(opening) -> dict:
    return {"tool": "set_gripper", "args": {"opening_m": float(opening)}}


def _travel(start, goal, yaw) -> tuple[list[dict], np.ndarray]:
    """Straight move split into chunks below the per-call travel limit."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    n = max(1, math.ceil(np.linalg.norm(goal - start) / MOVE_CHUNK))
    return [move(*(start + (goal - start) * i / n), yaw) for i in range(1, n + 1)], goal


def _grasp_yaw(block: dict) -> float:
    """Face-aligned yaw closest to the direction from the arm base to the block."""
    radial = math.atan2(block["xyz"][1], block["xyz"][0])
    candidates = [block["yaw"] + k * math.pi / 2 for k in range(-2, 3)]
    usable = [c for c in candidates if abs(c) <= math.pi / 2]
    return min(usable, key=lambda c: abs(c - radial))


def carry_and_release(here, yaw: float, place_xyz, release_opening: float, travel_z: float = TRAVEL_Z) -> list[dict]:
    """Lift what is held straight up, carry it over `place_xyz`, lower it, let go and retreat upwards."""
    px, py, pz = place_xyz
    plan = []
    for goal in ([here[0], here[1], travel_z], [px, py, travel_z], [px, py, pz + RELEASE_GAP]):
        moves, here = _travel(here, goal, yaw)
        plan += moves
    plan.append(grip(release_opening))
    plan += _travel(here, [px, py, travel_z], yaw)[0]
    return plan


def _pick_and_place(
    view: dict, block: dict, place_xyz, release_margin: float = GRASP_MARGIN, travel_z: float = TRAVEL_Z
) -> list[dict]:
    x, y, z = block["xyz"]
    yaw = _grasp_yaw(block)
    opening = block["size"][0] + GRASP_MARGIN
    plan = [grip(opening)]
    here = np.array(view["tcp"]["xyz"])
    for goal in ([here[0], here[1], travel_z], [x, y, travel_z], [x, y, max(z, MIN_GRASP_Z)]):
        moves, here = _travel(here, goal, yaw)
        plan += moves
    plan.append(grip(0.0))
    return plan + carry_and_release(here, yaw, place_xyz, block["size"][0] + release_margin, travel_z)


def _wrist_can_turn(yaw: float, *points) -> bool:
    """The wrist turns about +-2.09 rad relative to the direction from the base to the TCP."""
    return all(abs(yaw - math.atan2(y, x)) <= WRIST_RANGE for x, y in points)


def _push(view: dict, block: dict, zone: dict) -> list[dict]:
    centre = np.array(block["xyz"][:2])
    goal = np.array(zone["centre_xy"])
    direction = (goal - centre) / np.linalg.norm(goal - centre)
    heading = math.atan2(direction[1], direction[0])
    local = np.array([math.cos(block["yaw"]), math.sin(block["yaw"])])
    side = np.array([-local[1], local[0]])
    half_extent = abs(direction @ local) * block["size"][0] / 2 + abs(direction @ side) * block["size"][1] / 2

    # Preferred: fingers side by side across the push direction, both pad edges on the block.
    forward = abs(heading) <= math.pi / 2
    yaw = heading if forward else heading - math.copysign(math.pi, heading)
    contact_offset = half_extent + (PAD_FRONT if forward else -PAD_BACK)
    lateral = np.zeros(2)
    if not _wrist_can_turn(yaw, centre, goal):
        # Otherwise turn a quarter and push with the flat outer face of one finger.
        yaw -= math.copysign(math.pi / 2, yaw)
        contact_offset = half_extent + PUSH_OPENING / 2 + PAD_THICKNESS
        lateral = -PAD_CENTRE * np.array([math.cos(yaw), math.sin(yaw)])
    start_xy = centre - direction * (contact_offset + PUSH_BACKOFF) + lateral
    end_xy = goal - direction * contact_offset + lateral

    plan = [grip(PUSH_OPENING)]
    here = np.array(view["tcp"]["xyz"])
    for target in (
        [here[0], here[1], PUSH_TRAVEL_Z],
        [*start_xy, PUSH_TRAVEL_Z],
        [*start_xy, PUSH_Z],
        [*end_xy, PUSH_Z],
        [*end_xy, PUSH_TRAVEL_Z],
    ):
        moves, here = _travel(here, target, yaw)
        plan += moves
    return plan


def roles(view: dict) -> list[str]:
    """Colours in the order the instruction mentions them: what to move, then where to."""
    words = view["instruction"].lower().replace(".", "").replace(",", "").replace(":", "").split()
    known = {thing["colour"] for thing in view["blocks"] + view.get("markers", [])}
    if "zone" in view:
        known.add(view["zone"]["colour"])
    return [w for w in words if w in known]


def block_of_colour(view: dict, colour: str) -> dict:
    return next(b for b in view["blocks"] if b["colour"] == colour)


def _over(block: dict, zone: dict) -> bool:
    return all(abs(block["xyz"][i] - zone["centre_xy"][i]) <= zone["half_width"] for i in (0, 1))


def _in_tray(block: dict, zone: dict) -> bool:
    return _over(block, zone) and abs(block["xyz"][2] - zone["surface_z"] - block["size"][2] / 2) <= PLACED_TOLERANCE


def _free_slot(view: dict, block: dict, zone: dict) -> list[float]:
    """The quarter of the tray that is furthest from every other cube, as a place position for `block`."""
    cx, cy = zone["centre_xy"]
    slots = [
        (cx + dx, cy + dy)
        for dx in (-TRAY_SLOT_OFFSET, TRAY_SLOT_OFFSET)
        for dy in (-TRAY_SLOT_OFFSET, TRAY_SLOT_OFFSET)
    ]
    others = [b["xyz"][:2] for b in view["blocks"] if b is not block]
    x, y = max(slots, key=lambda slot: min(math.dist(slot, other) for other in others))
    return [x, y, zone["surface_z"] + block["size"][2] / 2]


def _into_tray(view: dict, wanted: list[tuple[dict, dict]]) -> list[dict]:
    """Move the first block that is not yet in its tray; `wanted` pairs each block with its tray."""
    for block, zone in wanted:
        if not _in_tray(block, zone):
            return _pick_and_place(view, block, _free_slot(view, block, zone), NARROW_RELEASE_MARGIN)
    return []


def _stacked(upper: dict, lower: dict) -> bool:
    height = (upper["size"][2] + lower["size"][2]) / 2
    centred = math.dist(upper["xyz"][:2], lower["xyz"][:2]) <= STACKED_OFFSET
    return centred and abs(upper["xyz"][2] - lower["xyz"][2] - height) <= PLACED_TOLERANCE


def _tower(view: dict, order: list[dict]) -> list[dict]:
    """Put the first cube that is not yet on the one below it there."""
    for lower, upper in zip(order, order[1:]):
        if not _stacked(upper, lower):
            x, y, z = lower["xyz"]
            place = [x, y, z + (lower["size"][2] + upper["size"][2]) / 2]
            return _pick_and_place(view, upper, place, travel_z=TOWER_TRAVEL_Z)
    return []


def plan(view: dict, task: str) -> list[dict]:
    """Primitives for one attempt at the task from the observed state."""
    mentioned = roles(view)
    if task == "reach":
        marker = next(m for m in view["markers"] if m["colour"] == mentioned[0])
        return _travel(view["tcp"]["xyz"], marker["xyz"], None)[0]
    if task.startswith("sort"):
        zone_of = {zone["colour"]: zone for zone in view["zones"]}
        return _into_tray(view, [(block, zone_of[block["colour"]]) for block in view["blocks"]])
    if task.startswith(("kit", "orders")):
        return _into_tray(view, [(block_of_colour(view, colour), view["zone"]) for colour in mentioned])
    if task.startswith("tower"):
        return _tower(view, [block_of_colour(view, colour) for colour in mentioned])
    block = block_of_colour(view, mentioned[0])
    if task == "push":
        return _push(view, block, view["zone"])
    if task == "pick_place":
        zone = view["zone"]
        place = [*zone["centre_xy"], zone["surface_z"] + block["size"][2] / 2]
        return _pick_and_place(view, block, place)
    base = block_of_colour(view, mentioned[1])
    bx, by, bz = base["xyz"]
    return _pick_and_place(view, block, [bx, by, bz + (base["size"][2] + block["size"][2]) / 2])
