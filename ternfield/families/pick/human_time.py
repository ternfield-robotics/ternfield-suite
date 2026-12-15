"""pick: estimates of the hands-on time a practised order picker standing at the station needs for each job,
built as BasicMOST general-move sequences (A B G A B P A, index sum times 10 TMU, 1 TMU = 0.036 s). They are
unverified: nobody has timed a person at such a station for this suite, and the choice of indices is ours.

One unit, tote to carton: A1 B0 G1 (reach into the tote, take a light package) A1 B0 P1 A0 (move to the carton,
lay it in) = 40 TMU. Reading a label to tell a package from others counts as T3 (30 TMU), once per package looked
at: one in `pick_one` (the ordered product has no look-alike in the tote), two per order line in `pick_order`
(the line's product and, for half the lines, a look-alike or a package lying label down). A package off the belt
is counted like a package that lies still, with one more label read for its look-alike; BasicMOST has no index for
a target that moves at 5 to 40 mm/s, and the wait for the package to come within reach is not hands-on time.
The dwell jobs are `pick_one` with a deadline, which a person meets many times over: the same count. In
`pick_pack` every unit is set down in a place chosen for it beside the others, counted as a placement with
adjustment (P3 instead of P1, 20 TMU more); its order is counted at its largest, six units over four lines."""

from ternfield.families import HumanTime

from .tasks import DWELL_TASKS, ORDER_LINES, ORDER_UNITS, PACK_LINES, PACK_UNITS, STREAM_TASKS

TMU_S = 0.036
UNIT = 40.0  # TMU to take one package and lay it in the carton
READ = 30.0  # TMU to read one label
ADJUST = 20.0  # TMU more to set a package down in a close place
TMU = {
    "pick_one": UNIT + READ,
    **{task: UNIT + READ for task in DWELL_TASKS},
    "pick_order": ORDER_UNITS * UNIT + 2 * ORDER_LINES * READ,
    "pick_pack": PACK_UNITS[1] * (UNIT + ADJUST) + PACK_LINES[1] * READ,
    **{task: UNIT + 2 * READ for task in STREAM_TASKS},
}
UNIT_ELEMENTS = {"reaches": 1, "grasps": 1, "moves_approximate": 1, "releases": 1}
ELEMENTS = {
    "pick_one": {**UNIT_ELEMENTS, "identifications": 1},
    **{task: {**UNIT_ELEMENTS, "identifications": 1} for task in DWELL_TASKS},
    "pick_order": {**{element: ORDER_UNITS * count for element, count in UNIT_ELEMENTS.items()}, "identifications": 2 * ORDER_LINES},
    "pick_pack": {**{element: PACK_UNITS[1] * count for element, count in UNIT_ELEMENTS.items()}, "identifications": PACK_LINES[1]},
    **{task: {**UNIT_ELEMENTS, "identifications": 2, "timed_interceptions": 1} for task in STREAM_TASKS},
}
HUMAN_TIME = {
    task: HumanTime(
        elements=ELEMENTS[task], seconds=round(tmu * TMU_S, 1), low=round(0.7 * tmu * TMU_S, 1), high=round(1.6 * tmu * TMU_S, 1),
        basis="MTM-1 time units (TMU) summed over BasicMOST-style general-move sequences, unverified; walking, fetching the tote and closing the carton are not in it",
    )
    for task, tmu in TMU.items()
}  # fmt: skip
