"""pick: the returns belt, which only the `pick_stream_*` jobs have. A flat belt conveyor comes out of the
induction tunnel behind the robot on its left, runs past the robot and ends at a head roller over the returns
bin beside the tote stand. It never stops.

The mechanism is that of the shop family's outfeed belt, written out again here: the belt carries by friction and
nothing else. Its top is a body on a slide joint that is kept at the belt speed and put back where it was after
every control period, so what lies on it sees a surface that moves under it for ever; the head roller turns at the
same surface speed. The seam and the scuffs are drawn where a point of the belt would be at the cell's time."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ternfield.sim import Sim

SPEEDS_MM_S = (5, 10, 20, 40)
SPEED_SPREAD = 0.10  # a seed sets the speed within this share of the nominal one

# Where it stands (world frame). The belt runs in +x along y = Y.
Y = 0.60
WIDTH = 0.28
TOP = 0.78  # the carrying surface
TAIL_X = -3.20  # the tail roller, inside the induction tunnel
HEAD_X = 0.40  # the axis of the head roller: a package whose middle passes it tips over into the bin
ROLLER_RADIUS = 0.03
LENGTH = HEAD_X - TAIL_X
LOOP = 2 * LENGTH + 2 * math.pi * ROLLER_RADIUS
RAIL = 0.018  # width of a side rail of the frame
GUIDE_HEIGHT = 0.030  # the side rails stand this far above the belt
FRICTION = (0.6, 0.005, 0.002)  # PVC belt cover on board, tinplate and plastic; the last keeps a lying can from wandering
BIN = ((0.69, Y), (0.60, 0.42), 0.52)  # centre, size, height: the returns bin under the head roller

# What a seed decides about the packages on it.
PACKAGES = 5
FIRST_X = (-0.30, -0.12)  # the first package's middle when the job is given
SPACE = (0.12, 0.22)  # m of free belt between one package and the next
ACROSS = 0.04  # m either side of the belt's middle
YAW = math.radians(20.0)  # a package's turn from lying lengthwise

SCUFFS = 40
STREAM_SCUFFS = 9027  # the wear pattern is the belt's own: the same in every episode


@dataclass(frozen=True)
class Belt:
    speed: float  # m/s
    phase: float  # m: where along the loop the seam is at time 0


@dataclass
class Drive:
    """Kept in the station's state."""

    slide_q: int
    slide_v: int
    roller_v: int
    marks: list  # (geom id, m along the loop from the seam)


def sample(rng, nominal_mm_s: int) -> Belt:
    speed = nominal_mm_s / 1000.0 * float(rng.uniform(1.0 - SPEED_SPREAD, 1.0 + SPEED_SPREAD))
    return Belt(speed=speed, phase=float(rng.uniform(0.0, LOOP)))


def scuffs() -> list[tuple[float, float, float, float, float]]:
    """The wear marks: m along the loop, m across, half length, half width, shade."""
    rng = np.random.default_rng(STREAM_SCUFFS)
    return [
        (
            float(rng.uniform(0.0, LOOP)), float(rng.uniform(-0.11, 0.11)), float(rng.uniform(0.012, 0.045)),
            float(rng.uniform(0.003, 0.012)), float(rng.uniform(-0.03, 0.06)),
        )
        for _ in range(SCUFFS)
    ]  # fmt: skip


def time_on_belt(belt: Belt, start_x: float) -> float:
    """Seconds from the start until an untouched package's middle is over the head roller's axis."""
    return (HEAD_X - start_x) / belt.speed


def start(sim: Sim, belt: Belt, riders: list[str]) -> Drive:
    """Set the belt and the packages that have settled on it moving, at time 0."""
    m, data = sim.model, sim.data
    drive = Drive(
        slide_q=int(m.joint("belt_slide").qposadr[0]),
        slide_v=int(m.joint("belt_slide").dofadr[0]),
        roller_v=int(m.joint("belt_head").dofadr[0]),
        marks=[(m.geom(f"belt_mark{k}").id, along) for k, along in enumerate([0.0] + [s[0] for s in scuffs()])],
    )
    for name in riders:
        data.qvel[int(m.joint(f"{name}_joint").dofadr[0])] = belt.speed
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
