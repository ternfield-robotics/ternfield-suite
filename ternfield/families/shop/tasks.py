"""shop: the jobs, and what a seed decides about the workplace: where the button station is and in which order its
buttons are, how the trays lie, which pockets are filled, how far the door stands open, where the part lies in the
vise; in the belt jobs also how fast the outfeed belt runs and where the blank lies on it."""

import math
from dataclasses import dataclass

import numpy as np

from ternfield.cells import mill_layout as C
from ternfield.tasks import Scene, TaskSpec

from . import belt as B
from . import layout as L

FAMILY = "shop"
INSTRUCTIONS = {
    "shop_press_start": "The part is clamped and the door is shut. Start the cycle. The cycle may only run on a clamped part.",
    "shop_open_door": "Open the machine door all the way.",
    "shop_unload": (
        "The cycle is finished, the door is open and the vise has let go of the part. Take the part out of the vise "
        "and put it in an empty pocket of the finished-parts tray, the one on the robot's right. The part must lie "
        "flat on the floor of the pocket, the same face down as in the vise. A part is never pulled out of a closed "
        "vise, and every other part and billet stays where it lies."
    ),
    "shop_change_part": (
        "The cycle is finished, the door is shut and the finished part is still clamped in the vise. Unload the "
        "finished part into an empty pocket of the finished-parts tray on the robot's right, lying flat on the floor "
        "of the pocket with the same face down as in the vise. Load a raw billet from the tray on the left into the "
        "vise against the work stop, clamp it, shut the door and start the next cycle. A part is never pulled out of a "
        "closed vise, the cycle may only run on a clamped part, and every other part and billet stays where it lies."
    ),
}
BELT_INSTRUCTION = (
    "A sawn blank is coming along the outfeed belt on the robot's left, between the robot and the raw-parts tray. "
    "The belt runs at a steady speed and does not stop. Take the blank off the belt before it falls off the end of "
    "the belt into the bin, and put it in an empty pocket of the raw-parts tray. The blank must lie flat on the floor "
    "of the pocket, the same face down as on the belt."
)
BELT_TASKS = {f"shop_belt_{speed}": speed for speed in B.SPEEDS_MM_S}  # task -> nominal belt speed, mm/s
# The clock runs while the model thinks, so the time limits leave room for slow replies.
LIMITS = {"shop_press_start": (60, 900.0), "shop_open_door": (80, 900.0), "shop_unload": (150, 1800.0), "shop_change_part": (400, 5400.0)}  # fmt: skip
VERSION = 10  # 2: the gripper reports its opening and a held object from its finger drive, not from where the pads
# are; the unload and change-part instructions say how the vise and the door stand at the start. 3: the tray pockets
# are nests with room and a lead-in, and a part counts only when it is seated on a pocket's floor; a seed sets where
# the door's handle is. 4: the instructions say that a part lies flat on the pocket floor, the same face down; the
# gripper reports an object when its drive stalls while opening too; the belt jobs carry the version from here on
# (their first runs are version 1) and count a blank as lifted only when both pads hold it. 5: a call the robot
# rejects for its arguments says which argument is missing or unknown (a move_pose without `path` used to get only the
# list of arguments back), and the code policy's signature says that `path` must be given. 6: after a protective stop
# for contact force the arm backs off along the way it came (before, a link that still pressed above the limit where
# it stopped could not be moved again). 7: the three modes of the general interface, which has no note any more: the
# text and the tools every model gets changed. 8: payload compensation in the general robot; jobs, scenes and
# scoring unchanged. 9: the code tool loads the parts of numpy that numpy fetches on first use (np.percentile and others
# raised ModuleNotFoundError before). 10: the scorer audit of 12-25. The judge watches while the job is done: a part
# pulled out of the closed vise and a cycle that runs with the vise open fail (both passed), and so does any other
# part or billet that no longer lies where it lay; the three instructions say so. A billet counts as loaded within
# 0.5 mm of the parallels (was 3 mm), and a part in its pocket that an open finger still touches counts as lying there
TASKS = {
    task: TaskSpec(horizon_s=limit, time_limit_s=limit, tool_budget=calls, hold_s=0.0, family=FAMILY, world_moves=True, version=VERSION)  # fmt: skip
    for task, (calls, limit) in LIMITS.items()
}
# The belt jobs differ in the belt's speed alone. An untouched blank is in the bin after 6 to 106 s and the attempt
# ends there; the limits are for an attempt that has taken the blank off or keeps it on the belt.
BELT_LIMIT = (150, 900.0)
TASKS.update(
    {
        task: TaskSpec(horizon_s=BELT_LIMIT[1], time_limit_s=BELT_LIMIT[1], tool_budget=BELT_LIMIT[0], hold_s=0.0, family=FAMILY, world_moves=True, version=VERSION)
        for task in BELT_TASKS
    }
)  # fmt: skip
VISE_PART = "part"  # the billet that starts in the vise
SEAT_SHIFT = 0.008  # m along the jaws: where a part lies on the open vise's seat
SEAT_YAW = math.radians(2.0)
POCKET_SHIFT = 0.0025  # m: a part lies anywhere in the room its nest leaves it


@dataclass(frozen=True)
class Tray:
    x: float
    y: float
    yaw: float

    def pockets(self) -> list[tuple[float, float]]:
        """The middles of the pockets in the world."""
        nx, ny = C.ROWS[L.POCKETS]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        local = [((i - nx / 2 + 0.5) * C.PITCH[0], (j - ny / 2 + 0.5) * C.PITCH[1]) for i in range(nx) for j in range(ny)]
        return [(self.x + c * u - s * v, self.y + s * u + c * v) for u, v in local]


@dataclass(frozen=True)
class Billet:
    name: str
    finished: bool
    x: float
    y: float
    z: float  # of its underside
    yaw: float


@dataclass(frozen=True)
class Workplace:
    station_y: float
    station_z: float
    buttons: tuple[str, ...]  # left to right as the robot sees them
    raw_tray: Tray
    finished_tray: Tray
    billets: tuple[Billet, ...]
    taken: tuple[int, ...]  # pockets of the finished tray that are full at the start
    door: float  # m of travel at the start
    vise_closed: bool
    handle_from_edge: float  # the door handle: m from the leaf's leading edge
    handle_z: float  # and the height of its middle above the floor
    belt: B.Belt | None = None  # the belt jobs: the outfeed belt and its blank
    raw_taken: tuple[int, ...] = ()  # the belt jobs: pockets of the raw tray that are full at the start


def _tray(rng, centre) -> Tray:
    dx, dy = rng.uniform(-L.TRAY_SHIFT, L.TRAY_SHIFT, 2)
    return Tray(float(centre[0] + dx), float(centre[1] + dy), float(rng.uniform(-L.TRAY_YAW, L.TRAY_YAW)))


def _in_tray(rng, tray: Tray, pocket: int, name: str, finished: bool) -> Billet:
    x, y = tray.pockets()[pocket]
    dx, dy = rng.uniform(-POCKET_SHIFT, POCKET_SHIFT, 2)
    return Billet(name, finished, float(x + dx), float(y + dy), C.POCKET_Z, tray.yaw)


def _sample_belt(task: str, seed: int) -> Scene:
    """A belt job: the machine stands shut with a part clamped, and a blank rides on the belt."""
    rng = np.random.default_rng(seed)
    raw_tray, finished_tray = _tray(rng, C.RAW_TRAY), _tray(rng, C.FINISHED_TRAY)
    raw = sorted(int(k) for k in rng.choice(L.POCKETS, size=int(rng.integers(0, L.POCKETS)), replace=False))
    taken = sorted(int(k) for k in rng.choice(L.POCKETS, size=int(rng.integers(0, 3)), replace=False))
    belt, (x, y, yaw) = B.sample(rng, BELT_TASKS[task])
    billets = (
        Billet(VISE_PART, False, C.VISE_X, C.VISE_Y, C.SEAT_Z, 0.0),
        Billet(B.BLANK, False, x, y, B.TOP, yaw),
        *(_in_tray(rng, raw_tray, k, f"raw{n + 1}", False) for n, k in enumerate(raw)),
        *(_in_tray(rng, finished_tray, k, f"done{n + 1}", True) for n, k in enumerate(taken)),
    )
    place = Workplace(
        station_y=float(rng.uniform(*L.STATION_Y)),
        station_z=float(rng.uniform(*L.STATION_Z)),
        buttons=tuple(str(b) for b in rng.permutation(L.BUTTONS)),
        raw_tray=raw_tray,
        finished_tray=finished_tray,
        billets=billets,
        taken=tuple(taken),
        door=0.0,
        vise_closed=True,
        handle_from_edge=float(rng.uniform(*L.HANDLE_FROM_EDGE)),
        handle_z=float(rng.uniform(*L.HANDLE_Z)),
        belt=belt,
        raw_taken=tuple(raw),
    )
    return Scene(task=task, seed=seed, instruction=BELT_INSTRUCTION, blocks=(), extra=place)


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    if task in BELT_TASKS:
        return _sample_belt(task, seed)
    rng = np.random.default_rng(seed)
    raw_tray, finished_tray = _tray(rng, C.RAW_TRAY), _tray(rng, C.FINISHED_TRAY)
    raw = sorted(int(k) for k in rng.choice(L.POCKETS, size=int(rng.integers(1, 4)), replace=False))
    taken = sorted(int(k) for k in rng.choice(L.POCKETS, size=int(rng.integers(0, 3)), replace=False))
    clamped = task != "shop_unload"
    shift, yaw = (0.0, 0.0) if clamped else (float(rng.uniform(0.002, SEAT_SHIFT)), float(rng.uniform(-SEAT_YAW, SEAT_YAW)))
    part = Billet(VISE_PART, task in ("shop_unload", "shop_change_part"), C.VISE_X, C.VISE_Y + shift, C.SEAT_Z, yaw)
    billets = (
        part,
        *(_in_tray(rng, raw_tray, k, f"raw{n + 1}", False) for n, k in enumerate(raw)),
        *(_in_tray(rng, finished_tray, k, f"done{n + 1}", True) for n, k in enumerate(taken)),
    )
    place = Workplace(
        station_y=float(rng.uniform(*L.STATION_Y)),
        station_z=float(rng.uniform(*L.STATION_Z)),
        buttons=tuple(str(b) for b in rng.permutation(L.BUTTONS)),
        raw_tray=raw_tray,
        finished_tray=finished_tray,
        billets=billets,
        taken=tuple(taken),
        door=float(rng.uniform(0.8, 1.0)) * C.DOOR_TRAVEL if task == "shop_unload" else 0.0,
        vise_closed=clamped,
        handle_from_edge=float(rng.uniform(*L.HANDLE_FROM_EDGE)),
        handle_z=float(rng.uniform(*L.HANDLE_Z)),
    )
    return Scene(task=task, seed=seed, instruction=INSTRUCTIONS[task], blocks=(), extra=place)
