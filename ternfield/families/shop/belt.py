"""shop: the bandsaw's outfeed belt, which only the `shop_belt_*` jobs have. A flat belt conveyor runs from the saw,
behind the robot to its left, past the robot between its pedestal and the raw-parts table, and ends at a head
roller over a steel catch bin in front of the machine. It never stops. One sawn blank rides on it.

The belt carries by friction and nothing else: its top is a body on a slide joint that is kept at the belt speed
and put back where it was after every control period, so what lies on it sees a surface that moves under it for
ever; the head roller turns at the same surface speed. The seam and the scuffs are drawn where a point of the
belt would be at the cell's time."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ternfield.sim import Sim

BLANK = "blank"  # the billet on the belt
SPEEDS_MM_S = (10, 20, 40, 80)
SPEED_SPREAD = 0.10  # a seed sets the speed within this share of the nominal one

# Where it stands (world frame). The belt runs in +x along y = Y.
Y = 0.36
WIDTH = 0.20
TOP = 0.84  # the carrying surface
TAIL_X = -1.50  # the tail roller, at the saw
HEAD_X = 0.40  # the axis of the head roller: a blank whose middle passes it tips over into the bin
ROLLER_RADIUS = 0.03
LENGTH = HEAD_X - TAIL_X
LOOP = 2 * LENGTH + 2 * math.pi * ROLLER_RADIUS
RAIL = 0.018  # width of a side rail of the frame
GUIDE_HEIGHT = 0.012  # the side guides stand this far above the belt: under a gripper's fingers at half the blank's height
FRICTION = (0.6, 0.005, 0.0001)  # PVC belt cover on sawn aluminium
BIN = ((0.515, Y), (0.20, 0.23), 0.60)  # centre, size, height: under the head roller, against the machine's front

# What a seed decides.
START_X = (-0.55, -0.30)  # the blank's middle when the job is given: in cam_right's picture, not yet in cam_left's
ACROSS = 0.03  # m either side of the belt's middle
YAW = math.radians(15.0)  # the blank's turn from lying lengthwise

SCUFFS = 26
STREAM_SCUFFS = 9026  # the wear pattern is the belt's own: the same in every episode


@dataclass(frozen=True)
class Belt:
    speed: float  # m/s
    phase: float  # m: where along the loop the seam is at time 0


@dataclass
class Drive:
    """Kept in the shop's state."""

    slide_q: int
    slide_v: int
    roller_v: int
    marks: list  # (geom id, m along the loop from the seam)


def sample(rng, nominal_mm_s: int) -> tuple[Belt, tuple[float, float, float]]:
    """The belt of an episode and the blank's place on it: x, y, and its turn about the vertical. The blank's
    100 mm lie along the belt, as it left the saw, give or take the yaw."""
    speed = nominal_mm_s / 1000.0 * float(rng.uniform(1.0 - SPEED_SPREAD, 1.0 + SPEED_SPREAD))
    belt = Belt(speed=speed, phase=float(rng.uniform(0.0, LOOP)))
    x, across, yaw = rng.uniform(*START_X), rng.uniform(-ACROSS, ACROSS), rng.uniform(-YAW, YAW)
    return belt, (float(x), float(Y + across), float(math.pi / 2 + yaw))


def scuffs() -> list[tuple[float, float, float, float, float]]:
    """The wear marks: m along the loop, m across, half length, half width, shade."""
    rng = np.random.default_rng(STREAM_SCUFFS)
    return [
        (
            float(rng.uniform(0.0, LOOP)), float(rng.uniform(-0.07, 0.07)), float(rng.uniform(0.012, 0.045)),
            float(rng.uniform(0.003, 0.012)), float(rng.uniform(-0.05, 0.09)),
        )
        for _ in range(SCUFFS)
    ]  # fmt: skip


def time_on_belt(belt: Belt, start_x: float) -> float:
    """Seconds from the start until an untouched blank's middle is over the head roller's axis."""
    return (HEAD_X - start_x) / belt.speed


def start(sim: Sim, belt: Belt) -> Drive:
    """Set the belt and the blank that has settled on it moving, at time 0."""
    m, data = sim.model, sim.data
    drive = Drive(
        slide_q=int(m.joint("belt_slide").qposadr[0]),
        slide_v=int(m.joint("belt_slide").dofadr[0]),
        roller_v=int(m.joint("belt_head").dofadr[0]),
        marks=[(m.geom(f"belt_mark{k}").id, along) for k, along in enumerate([0.0] + [s[0] for s in scuffs()])],
    )
    data.qvel[int(m.joint(f"{BLANK}_joint").dofadr[0])] = belt.speed
    run(sim, belt, drive)
    mujoco.mj_forward(m, data)  # the marks are drawn where `run` put them
    return drive


def run(sim: Sim, belt: Belt, drive: Drive) -> None:
    """After every control period: hold the belt's speed whatever lies or drags on it, take its top back to where
    it was, and move the marks on."""
    data = sim.data
    data.qpos[drive.slide_q] = 0.0
    data.qvel[drive.slide_v] = belt.speed
    data.qvel[drive.roller_v] = belt.speed / ROLLER_RADIUS
    for geom, along in drive.marks:
        sim.model.geom_pos[geom, [0, 2]] = _on_loop((along + belt.phase + belt.speed * sim.time) % LOOP)


def _on_loop(s: float) -> tuple[float, float]:
    """x and z of a point of the belt `s` m along the loop from the tail roller's top: on the carrying run, or on
    the return run under the frame."""
    if s <= LENGTH:
        return TAIL_X + s, TOP + 0.0004
    back = min(max(s - LENGTH - math.pi * ROLLER_RADIUS, 0.0), LENGTH)
    return HEAD_X - back, TOP - 2 * ROLLER_RADIUS - 0.0004

