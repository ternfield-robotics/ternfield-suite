"""pick: a side-by-side arrangement of an order's units on the floor of a small carton, for `pick_pack`. The
sampler asks here whether a carton takes an order at all; the reference packs by the same plan. A plan gives each
unit a place on the carton's floor, standing as it stands in the tote, and the sequence in which the units go in.
The units stand in rows, end to end, `GAP` or more apart; between two rows and between a row and a wall there is
room for a finger, because the gripper holds a carton across its width. When a unit's turn comes the open gripper
is clear of the walls and of the units already there, and the arm can stand there. Where a wall or a taller
neighbour is in the way of the fingers' linkage, the unit is let go a little above the floor.

Only geometry: the open gripper as `grasp.gripper_points`, the arm as `arm.reaches`. No simulation."""

from dataclasses import dataclass

import numpy as np

from . import arm, grasp
from .catalogue import PRODUCTS
from .shapes import half_sizes, turn_z

GAP = 0.010  # m between two units and between a unit and a wall, at least
FINGER_GAP = 0.026  # m a finger needs beside a unit: 16 mm of fingertip, the opening at release and grasp.ROOM
RELEASE_BEYOND = 0.008  # m the fingers are opened wider than the unit to let it go
LIFTS = (0.004, 0.015, 0.030, 0.040)  # m above the floor a unit is let go: the lowest at which the gripper is clear
MAX_ROWS = 3


@dataclass(frozen=True)
class Slot:
    code: str
    u: float  # the unit's middle on the carton's floor, in the carton's frame
    v: float
    quarter: int  # 0: its length lies along the carton's length; 1: across
    lift: float  # m above the floor it is let go

    @property
    def half(self) -> tuple[float, float]:
        """Half of what it covers along the carton's length and width."""
        long, wide, _ = half_sizes(PRODUCTS[self.code])
        return (float(wide), float(long)) if self.quarter else (float(long), float(wide))


def footprint(code: str) -> float:
    """m2 of floor a unit covers as it stands."""
    long, wide, _ = PRODUCTS[code].design.size
    return long * wide


def solid(carton, floor_z: float, slot: Slot, lift: float = 0.0, turned_about: bool = False) -> tuple:
    """A unit at its slot as product, position and rotation in the world, `lift` above the floor. `turned_about`
    gives it the other way round, which covers the same floor."""
    product = PRODUCTS[slot.code]
    x, y = carton.to_world(slot.u, slot.v)
    yaw = carton.yaw + slot.quarter * np.pi / 2 + (np.pi if turned_about else 0.0)
    return product, np.array([x, y, floor_z + lift + half_sizes(product)[2]]), turn_z(yaw)


def release(carton, walls: grasp.Walls, floor_z: float, slot: Slot, placed: list[Slot]):
    """The tool poses, one for each way round, from which the unit can be let go into its slot with the units
    of `placed` in the carton: [(position, rotation)]; empty when the gripper or the arm would touch something."""
    others = [solid(carton, floor_z, other) for other in placed]
    product, position, rotation = solid(carton, floor_z, slot, slot.lift)
    grip = grasp.grips(product, position, rotation)[0]  # across the width, the only way the gripper takes a carton
    found = []
    for way in (1.0, -1.0):
        tool = grasp.tool_rotation((way * grip.closing[0], way * grip.closing[1]))
        if grasp.fits(grip.position, tool, grip.width + RELEASE_BEYOND, others, (walls,)) and arm.reaches(grip.position, tool, others, (walls,)):
            found.append((np.array(grip.position), tool))
    return found


def _into_rows(codes: list[str]):
    """Every way to split the units into up to MAX_ROWS rows, each once whatever the rows are called."""
    def extend(rows: list[list[str]], left: list[str]):
        if not left:
            yield rows
            return
        for k in range(min(len(rows) + 1, MAX_ROWS)):
            grown = [[*row, left[0]] if j == k else row for j, row in enumerate([*rows, []][: max(len(rows), k + 1)])]
            yield from extend(grown, left[1:])

    yield from extend([], codes)


def _spread(sizes: list[float], inner: float, room: float) -> list[float] | None:
    """Middles of things of these sizes laid one after another across 2 x `inner`, the free room shared out
    evenly between them and to the walls; None when that leaves less than `room` each."""
    gap = (2 * inner - sum(sizes)) / (len(sizes) + 1)
    if gap < room:
        return None
    middles, at = [], -inner
    for size in sizes:
        middles.append(at + gap + size / 2)
        at += gap + size
    return middles


def _laid(rows: list[list[str]], quarter: int, inner: tuple[float, float]) -> list[Slot] | None:
    """The rows as slots, running along the carton's length (`quarter` 0) or across it; None when they do not fit."""
    along, across = (inner[1], inner[0]) if quarter else inner
    size = {code: PRODUCTS[code].design.size for row in rows for code in row}
    row_middles = _spread([max(size[code][1] for code in row) for row in rows], across, FINGER_GAP)
    if row_middles is None:
        return None
    slots = []
    for row, across_at in zip(rows, row_middles):
        middles = _spread([size[code][0] for code in row], along, GAP)
        if middles is None:
            return None
        slots += [Slot(code, *((across_at, at) if quarter else (at, across_at)), quarter, 0.0) for code, at in zip(row, middles)]
    return slots


def _let_go(carton, walls: grasp.Walls, floor_z: float, slots: list[Slot]) -> tuple[Slot, ...] | None:
    """The slots in their sequence, each with the lowest lift at which its unit can be let go; None if one cannot."""
    placed: list[Slot] = []
    for slot in slots:
        lifted = (Slot(slot.code, slot.u, slot.v, slot.quarter, lift) for lift in LIFTS)
        found = next((candidate for candidate in lifted if release(carton, walls, floor_z, candidate, placed)), None)
        if found is None:
            return None
        placed.append(found)
    return tuple(placed)


def plan(codes: list[str], carton, walls: grasp.Walls, floor_z: float) -> tuple[Slot, ...] | None:
    """Slots for all the units in the sequence they are to be put in, or None when the carton does not take them
    in rows. The same input gives the same plan."""
    ordered = sorted(codes, key=lambda code: (-footprint(code), code))
    for rows in _into_rows(ordered):
        for quarter in (0, 1):
            slots = _laid(rows, quarter, walls.inner)
            found = None if slots is None else _let_go(carton, walls, floor_z, slots)
            if found is not None:
                return found
    return None
