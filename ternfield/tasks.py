"""Task definitions and the seeded scene sampler.

All coordinates are in the table frame: origin on the table surface under the
arm base, +x away from the base, +y to the arm's left, +z up, metres.
"""

import math
from dataclasses import dataclass

import numpy as np

COLOURS = {
    "red": (0.85, 0.12, 0.10),
    "green": (0.15, 0.65, 0.20),
    "blue": (0.12, 0.30, 0.85),
    "yellow": (0.95, 0.80, 0.10),
    "orange": (0.95, 0.45, 0.05),
    "purple": (0.55, 0.20, 0.70),
}

# Region in which block and zone centres are sampled at spawn_scale 1.
REGION_X = (0.19, 0.35)
REGION_Y = (-0.17, 0.17)
HOME_TCP = (0.25, 0.0, 0.10)

ZONE_HALF = 0.04
PLATFORM_HEIGHT = 0.02
TRAY_FLOOR = 0.008
TRAY_RIM_HEIGHT = 0.012
TRAY_RIM_THICKNESS = 0.006
TARGET_RADIUS = 0.015

MIN_BLOCK_SEPARATION = 0.09
MIN_ZONE_CLEARANCE = 0.11
MIN_PUSH_DISTANCE = 0.10
MIN_REACH_DISTANCE = 0.08
MIN_MARKER_SEPARATION = 0.06
MARKER_LOW = (0.17, -0.20, 0.05)
MARKER_HIGH = (0.33, 0.20, 0.11)
PUSH_STANDOFF = 0.08
PUSH_CORRIDOR = 0.075
# A scaled placement region must stay inside the x and y range the move_tcp tool accepts.
SPAWN_LIMIT_X = (0.10, 0.40)
SPAWN_LIMIT_Y = (-0.26, 0.26)
MAX_SAMPLING_TRIES = 10_000


# Colours for things an instruction never names by colour (the kit tray, the carrier).
NEUTRAL_COLOURS = {"grey": (0.55, 0.57, 0.60), "black": (0.13, 0.14, 0.16)}

# Tool budgets of the tasks added in tt1-0.3 follow one rule: BUDGET_FACTOR times the
# reference controller's mean number of calls on public slots 0-19, rounded up to a
# multiple of BUDGET_STEP.
BUDGET_FACTOR = 2.5
BUDGET_STEP = 5
# Policy horizons of those tasks use the same factor on the reference's mean simulated time.
HORIZON_STEP_S = 5.0

# belt_pick: the named cube starts at one edge of the move_tcp y range and the window to
# take it ends BELT_EXIT_MARGIN before the other edge, where a grasp is still possible.
BELT_TRAVEL_Y = 0.26
BELT_EXIT_MARGIN = 0.04
# Simulated time allowed after the window has closed, to carry a cube taken late to the tray.
BELT_PLACE_ALLOWANCE_S = 60.0

# belt_stream_N: one cube per carrier, a carrier every STREAM_SPACING_S, half as many unwanted cubes as wanted ones.
STREAM_SPEED_MM_S = 20
STREAM_SPACING_S = 15.0
# Simulated time allowed after the last carrier's slot, for the last cube to pass or be put in the tray.
STREAM_END_ALLOWANCE_S = 30.0


# belt_stream_N: the reference's mean calls on belt_stream_8, public slots 0-19, per wanted cube. A variant's
# budget is its number of wanted cubes times this, put through the rule, not a measurement of its own.
STREAM_REFERENCE_CALLS_PER_WANTED = 146.65 / 8


def budget_from_reference(mean_calls: float) -> int:
    return math.ceil(BUDGET_FACTOR * mean_calls / BUDGET_STEP) * BUDGET_STEP


def _horizon_from_reference(mean_sim_s: float) -> float:
    return math.ceil(BUDGET_FACTOR * mean_sim_s / HORIZON_STEP_S) * HORIZON_STEP_S


def belt_window_s(speed: float) -> float:
    """Seconds until the named cube passes exit_y on an undisturbed carrier."""
    return (2 * BELT_TRAVEL_Y - BELT_EXIT_MARGIN) / speed


@dataclass(frozen=True)
class TaskSpec:
    horizon_s: float
    tool_budget: int
    hold_s: float
    family: str  # which sampler, judge and reference plan the task uses
    count: int = 1  # cubes to sort, tower height, cubes to put in the kit, orders to fill, wanted cubes of a stream
    belt_speed: float | None = None  # belt_pick and belt_stream: carrier speed in m/s
    time_limit_s: float | None = None  # dynamic tasks: simulated seconds until the episode is cut off
    world_moves: bool = False  # registered families: the task is dynamic although it has no carrier
    version: int = 1  # raised when the task's scene or what its robot senses changes after results exist

    @property
    def dynamic(self) -> bool:
        """The world moves on its own, so thinking and waiting cost something."""
        return self.belt_speed is not None or self.world_moves


def _belt_task(speed_mm_s: int, reference_calls: float) -> TaskSpec:
    limit = belt_window_s(speed_mm_s / 1000) + BELT_PLACE_ALLOWANCE_S
    return TaskSpec(
        horizon_s=limit,
        tool_budget=budget_from_reference(reference_calls),
        hold_s=0.5,
        family="belt_pick",
        belt_speed=speed_mm_s / 1000,
        time_limit_s=limit,
    )


def _ladder_task(family: str, count: int, reference_calls: float, reference_sim_s: float, hold_s: float) -> TaskSpec:
    return TaskSpec(
        horizon_s=_horizon_from_reference(reference_sim_s),
        tool_budget=budget_from_reference(reference_calls),
        hold_s=hold_s,
        family=family,
        count=count,
    )


def stream_cubes(wanted: int) -> int:
    """Cubes, and so carriers, of a stream with `wanted` wanted cubes."""
    return wanted + wanted // 2


def stream_length_s(wanted: int) -> float:
    """Line time of a stream: one spacing per carrier."""
    return stream_cubes(wanted) * STREAM_SPACING_S


def _stream_task(wanted: int) -> TaskSpec:
    limit = stream_length_s(wanted) + STREAM_END_ALLOWANCE_S
    return TaskSpec(
        horizon_s=limit,
        tool_budget=budget_from_reference(wanted * STREAM_REFERENCE_CALLS_PER_WANTED),
        hold_s=0.5,
        family="belt_stream",
        count=wanted,
        belt_speed=STREAM_SPEED_MM_S / 1000,
        time_limit_s=limit,
    )


CLASSIC_TASKS = ("reach", "push", "pick_place", "stack")

# `reference_calls` and `reference_sim_s` are the reference controller's means on public slots 0-19.
TASKS = {
    "reach": TaskSpec(horizon_s=6.0, tool_budget=8, hold_s=0.5, family="reach"),
    "push": TaskSpec(horizon_s=12.0, tool_budget=20, hold_s=0.5, family="push"),
    "pick_place": TaskSpec(horizon_s=15.0, tool_budget=25, hold_s=0.5, family="pick_place"),
    "stack": TaskSpec(horizon_s=20.0, tool_budget=35, hold_s=1.0, family="stack"),
    "belt_pick_10": _belt_task(10, reference_calls=12.8),
    "belt_pick_20": _belt_task(20, reference_calls=12.0),
    "belt_pick_50": _belt_task(50, reference_calls=11.3),
    "belt_pick_100": _belt_task(100, reference_calls=10.6),
    "sort_2": _ladder_task("sort", 2, reference_calls=23.35, reference_sim_s=21.93, hold_s=0.5),
    "sort_4": _ladder_task("sort", 4, reference_calls=48.25, reference_sim_s=44.74, hold_s=0.5),
    "sort_6": _ladder_task("sort", 6, reference_calls=72.65, reference_sim_s=68.08, hold_s=0.5),
    "tower_3": _ladder_task("tower", 3, reference_calls=21.2, reference_sim_s=18.58, hold_s=1.0),
    "tower_4": _ladder_task("tower", 4, reference_calls=32.6, reference_sim_s=27.58, hold_s=1.0),
    "kit_2": _ladder_task("kit", 2, reference_calls=23.15, reference_sim_s=21.36, hold_s=0.5),
    "kit_3": _ladder_task("kit", 3, reference_calls=35.45, reference_sim_s=32.93, hold_s=0.5),
    "kit_4": _ladder_task("kit", 4, reference_calls=47.75, reference_sim_s=44.29, hold_s=0.5),
    # orders_N is N times kit_3 by construction, so its budget and horizon are N times kit_3's reference
    # figures put through the same rule, not measurements of its own.
    **{f"orders_{n}": _ladder_task("orders", n, n * 35.45, n * 32.93, hold_s=0.5) for n in (2, 4, 8, 16)},
    **{f"belt_stream_{n}": _stream_task(n) for n in (4, 8, 16, 32)},
}


@dataclass(frozen=True)
class Block:
    name: str
    colour: str
    size: tuple[float, float, float]  # full edge lengths x, y, z
    xy: tuple[float, float]
    yaw: float
    base_z: float = 0.0  # height of the surface the block starts on


@dataclass(frozen=True)
class Zone:
    kind: str  # "square" (flat marking), "platform" or "tray"
    colour: str
    xy: tuple[float, float]
    half: float
    surface_z: float  # height of the surface a block rests on inside the zone


@dataclass(frozen=True)
class Marker:
    colour: str
    xyz: tuple[float, float, float]


@dataclass(frozen=True)
class Belt:
    """A plate that carries blocks along y at constant speed: centre y = start_y + direction * speed * t."""

    direction: int  # +1 or -1 along y
    speed: float  # m/s
    x: float
    start_y: float
    half: tuple[float, float]  # half extent in x and y
    top_z: float
    exit_y: float  # the window to take the named cube ends when its centre passes this y


@dataclass(frozen=True)
class Order:
    """One kit of an orders_N task, by block name."""

    items: tuple[str, ...]  # the cubes that have to be in the tray
    restock: tuple[str, ...]  # the cubes that appear when it ships; none after the last order


@dataclass(frozen=True)
class Stream:
    """belt_stream_N: the scene's blocks are the cubes in the order they arrive, one every `spacing_s`."""

    wanted: tuple[str, ...]  # the colours that belong in the tray
    spacing_s: float


@dataclass(frozen=True)
class Scene:
    task: str
    seed: int
    instruction: str
    blocks: tuple[Block, ...]
    target_block: str | None = None
    base_block: str | None = None
    zones: tuple[Zone, ...] = ()
    markers: tuple[Marker, ...] = ()  # reach only: the target and its distractors, in no particular order
    target_marker: str | None = None  # colour of the marker the instruction names
    belt: Belt | None = None
    # Ladder tasks: tower cubes from the bottom up; the cubes to put in the kit tray; every cube for sort.
    targets: tuple[str, ...] = ()
    # orders_N: the orders in sequence, and the grid slot centres new cubes can appear at.
    orders: tuple[Order, ...] = ()
    grid: tuple[tuple[float, float], ...] = ()
    stream: Stream | None = None
    extra: object | None = None  # registered families (ternfield/families): whatever else the family's scene holds

    @property
    def family(self) -> str:
        return TASKS[self.task].family

    @property
    def zone(self) -> Zone | None:
        """The goal zone of a task that has exactly one."""
        return self.zones[0] if len(self.zones) == 1 else None

    def block(self, name: str) -> Block:
        return next(b for b in self.blocks if b.name == name)

    def marker(self, colour: str) -> Marker:
        return next(m for m in self.markers if m.colour == colour)


def _distance(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _apart(a, b) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


def _scaled(interval: tuple[float, float], scale: float, limit: tuple[float, float]) -> tuple[float, float]:
    """`interval` stretched about its centre, which must leave it inside `limit`."""
    if scale == 1.0:
        return interval  # the validated bounds exactly, without a floating-point round trip
    centre = (interval[0] + interval[1]) / 2
    half = (interval[1] - interval[0]) / 2 * scale
    if centre - half < limit[0] - 1e-9 or centre + half > limit[1] + 1e-9:
        raise ValueError(f"spawn_scale {scale:g} puts objects outside the workspace; use a smaller value")
    return (centre - half, centre + half)


@dataclass(frozen=True)
class Region:
    """Where block and zone centres (x, y) and reach markers (low, high corners) are sampled."""

    x: tuple[float, float]
    y: tuple[float, float]
    marker_low: tuple[float, float, float]
    marker_high: tuple[float, float, float]
    scale: float


def spawn_region(scale: float) -> Region:
    marker_x = _scaled((MARKER_LOW[0], MARKER_HIGH[0]), scale, SPAWN_LIMIT_X)
    marker_y = _scaled((MARKER_LOW[1], MARKER_HIGH[1]), scale, SPAWN_LIMIT_Y)
    return Region(
        x=_scaled(REGION_X, scale, SPAWN_LIMIT_X),
        y=_scaled(REGION_Y, scale, SPAWN_LIMIT_Y),
        marker_low=(marker_x[0], marker_y[0], MARKER_LOW[2]),
        marker_high=(marker_x[1], marker_y[1], MARKER_HIGH[2]),
        scale=scale,
    )


def _infeasible(region: Region) -> RuntimeError:
    return RuntimeError(f"scene sampler could not place an object with spawn_scale {region.scale:g}")


def _sample_xy(rng, region: Region, taken: list[tuple[tuple[float, float], float]]) -> tuple[float, float]:
    """Rejection-sample a point at least `clearance` away from each taken point."""
    for _ in range(MAX_SAMPLING_TRIES):
        xy = (float(rng.uniform(*region.x)), float(rng.uniform(*region.y)))
        if all(_distance(xy, other) >= clearance for other, clearance in taken):
            return xy
    raise _infeasible(region)


def _behind(block_xy, zone_xy, distance: float) -> np.ndarray:
    """Point `distance` behind the block on the line from the zone through the block."""
    direction = np.subtract(block_xy, zone_xy)
    return np.asarray(block_xy) + direction / np.linalg.norm(direction) * distance


def _approachable(block_xy, zone_xy) -> bool:
    """The spot behind the block, where a pusher has to stand, is within the arm's reach."""
    x, y = _behind(block_xy, zone_xy, PUSH_STANDOFF)
    return x >= 0.13 and abs(y) <= 0.24 and np.hypot(x, y) <= 0.42


def _push_corridor(block_xy, zone_xy) -> list[tuple[tuple[float, float], float]]:
    """Keep-out points that leave the straight push path free of distractors."""
    start = _behind(block_xy, zone_xy, PUSH_STANDOFF)
    n = int(np.ceil(_distance(start, zone_xy) / 0.02)) + 1
    return [(tuple(p), PUSH_CORRIDOR) for p in np.linspace(start, zone_xy, n)]


def _cube(rng, colour: str, xy, edge_range=(0.028, 0.034)) -> Block:
    edge = float(rng.uniform(*edge_range))
    yaw = float(rng.uniform(-np.pi / 4, np.pi / 4))
    return Block(f"{colour}_cube", colour, (edge, edge, edge), xy, yaw)


def _distractors(rng, region: Region, colours: list[str], taken) -> list[Block]:
    """One or two extra cubes, so the instruction is always needed to pick the right object."""
    blocks = []
    for colour in colours[: int(rng.integers(1, 3))]:
        xy = _sample_xy(rng, region, taken)
        taken.append((xy, MIN_BLOCK_SEPARATION))
        blocks.append(_cube(rng, colour, xy))
    return blocks


def _sample_marker(rng, region: Region, markers: list[Marker]) -> tuple[float, float, float]:
    for _ in range(MAX_SAMPLING_TRIES):
        xyz = tuple(float(v) for v in rng.uniform(region.marker_low, region.marker_high))
        # The first marker is the target; it must not be reached already at the home pose.
        far_from_home = markers or np.linalg.norm(np.subtract(xyz, HOME_TCP)) >= MIN_REACH_DISTANCE
        if far_from_home and all(_apart(xyz, m.xyz) >= MIN_MARKER_SEPARATION for m in markers):
            return xyz
    raise _infeasible(region)


def _sample_pushed_xy(rng, region: Region, zone: Zone, taken) -> tuple[float, float]:
    for _ in range(MAX_SAMPLING_TRIES):
        xy = _sample_xy(rng, region, taken)
        if _distance(xy, zone.xy) >= MIN_PUSH_DISTANCE and _approachable(xy, zone.xy):
            return xy
    raise _infeasible(region)


def sample_scene(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    """The scene for a seed. `spawn_scale` widens (or narrows) the placement region in x and y."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    from ternfield import families  # here, because the family packages build on this module

    family = TASKS[task].family
    registered = families.get(family)
    if registered is not None:
        return registered.sample(task, seed, spawn_scale)
    if family not in CLASSIC_TASKS:
        # Imported here because those modules build on the dataclasses above.
        from ternfield import tasks_belt, tasks_ladder, tasks_orders, tasks_stream

        samplers = {"belt_pick": tasks_belt.sample, "orders": tasks_orders.sample, "belt_stream": tasks_stream.sample}
        return samplers.get(family, tasks_ladder.sample)(task, seed, spawn_scale)
    region = spawn_region(spawn_scale)
    rng = np.random.default_rng(seed)
    colours = [str(c) for c in rng.permutation(sorted(COLOURS))]
    taken: list[tuple[tuple[float, float], float]] = []

    if task == "reach":
        markers: list[Marker] = []
        for colour in colours[: int(rng.integers(2, 4))]:
            markers.append(Marker(colour, _sample_marker(rng, region, markers)))
        return Scene(
            task,
            seed,
            instruction=f"Move the gripper to the {colours[0]} marker.",
            blocks=(),
            markers=tuple(markers[i] for i in rng.permutation(len(markers))),
            target_marker=colours[0],
        )

    if task == "push":
        zone = Zone("square", colours[1], _sample_xy(rng, region, taken), ZONE_HALF, 0.0)
        taken.append((zone.xy, MIN_ZONE_CLEARANCE))
        xy = _sample_pushed_xy(rng, region, zone, taken)
        taken.append((xy, MIN_BLOCK_SEPARATION))
        taken.extend(_push_corridor(xy, zone.xy))
        size = (float(rng.uniform(0.035, 0.045)), float(rng.uniform(0.035, 0.045)), float(rng.uniform(0.03, 0.04)))
        block = Block(f"{colours[0]}_block", colours[0], size, xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))
        return Scene(
            task,
            seed,
            instruction=f"Push the {block.colour} block into the {zone.colour} square.",
            blocks=(block, *_distractors(rng, region, colours[2:], taken)),
            target_block=block.name,
            zones=(zone,),
        )

    if task == "pick_place":
        kind = str(rng.choice(["platform", "tray"]))
        surface_z = PLATFORM_HEIGHT if kind == "platform" else TRAY_FLOOR
        zone = Zone(kind, colours[1], _sample_xy(rng, region, taken), ZONE_HALF, surface_z)
        taken.append((zone.xy, MIN_ZONE_CLEARANCE))
        cube = _cube(rng, colours[0], _sample_xy(rng, region, taken))
        taken.append((cube.xy, MIN_BLOCK_SEPARATION))
        preposition = "on" if kind == "platform" else "in"
        return Scene(
            task,
            seed,
            instruction=f"Put the {cube.colour} cube {preposition} the {zone.colour} {kind}.",
            blocks=(cube, *_distractors(rng, region, colours[2:], taken)),
            target_block=cube.name,
            zones=(zone,),
        )

    top = _cube(rng, colours[0], _sample_xy(rng, region, taken))
    taken.append((top.xy, MIN_BLOCK_SEPARATION))
    base = _cube(rng, colours[1], _sample_xy(rng, region, taken), edge_range=(0.034, 0.040))
    taken.append((base.xy, MIN_BLOCK_SEPARATION))
    return Scene(
        task,
        seed,
        instruction=f"Stack the {top.colour} cube on top of the {base.colour} cube.",
        blocks=(top, base, *_distractors(rng, region, colours[2:], taken)),
        target_block=top.name,
        base_block=base.name,
    )
