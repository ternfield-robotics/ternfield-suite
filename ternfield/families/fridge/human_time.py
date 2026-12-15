"""fridge: estimates of the hands-on time a practised stock clerk needs for each job, built as BasicMOST
general-move sequences (index sum times 10 TMU, 1 TMU = 0.036 s). They are unverified: nobody has timed a person
at such a cooler for this suite, and the choice of indices is ours.

Opening the door: A1 B0 G1 (reach the handle, grasp) A1 B0 P1 A0 (pull it open) = 40 TMU; the clerk then holds it
with a hip or the other hand at no further count, and the door shuts by itself. One unit, crate to lane: A1 B0 G1
A1 B0 P3 A0 (set upright in a lane, behind the last one) = 60 TMU; with a bend to the lowest shelf B6 = 120 TMU.
Reading a shelf label to find a lane: T3 = 30 TMU, once per lane. The 20 s the door is held in `fridge_open_hold`
are process time and counted in full."""

from ternfield.families import HumanTime

from .tasks import HOLD_S, REPEATED, RESTOCK_UNITS, SHELF_UNITS

TMU_S = 0.036
OPEN, UNIT, BEND, READ = 40.0, 60.0, 60.0, 30.0
TMU = {
    "fridge_open_hold": OPEN + HOLD_S / TMU_S,
    "fridge_place_one": OPEN + READ + UNIT,
    "fridge_restock_shelf": OPEN + READ + SHELF_UNITS * UNIT,
    "fridge_restock": OPEN + 3 * READ + 3 * RESTOCK_UNITS * UNIT + RESTOCK_UNITS * BEND,
}
TMU |= {task: TMU[repeated] for task, repeated in REPEATED.items()}
UNIT_ELEMENTS = {"reaches": 1, "grasps": 1, "moves_approximate": 1, "releases": 1}


def _elements(units: int, lanes: int) -> dict:
    return {**{element: (units + 1) * count for element, count in UNIT_ELEMENTS.items()}, "identifications": lanes}


ELEMENTS = {
    "fridge_open_hold": _elements(0, 0),
    "fridge_place_one": _elements(1, 1),
    "fridge_restock_shelf": _elements(SHELF_UNITS, 1),
    "fridge_restock": _elements(3 * RESTOCK_UNITS, 3),
}
ELEMENTS |= {task: ELEMENTS[repeated] for task, repeated in REPEATED.items()}
HUMAN_TIME = {
    task: HumanTime(
        elements=ELEMENTS[task], seconds=round(tmu * TMU_S, 1),
        low=round(0.7 * tmu * TMU_S, 1), high=round(1.6 * tmu * TMU_S, 1),
        basis="MTM-1 time units (TMU) summed over BasicMOST-style general-move sequences, unverified; "
        "bringing the cart and taking the empty crate away are not in it",
    )
    for task, tmu in TMU.items()
}  # fmt: skip
