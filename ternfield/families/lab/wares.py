"""lab: the tubes and the racks in the MuJoCo model. A tube is one rigid body on a free joint, its frame at the tip
of its rounded end with z along the tube: a capsule of clear plastic, the cap, what is in it, and the label as a
thin textured skin that touches nothing. A rack is one rigid body on a free joint: plates with square openings
over a base plate between two end walls, every bar of it a box."""

import mujoco
import numpy as np

from ternfield.cells.stacking_scene import _box
from ternfield.families.pick.packages import _material, _plate, _skin

from . import layout as L
from . import prints, shapes

CAPSULE, CYLINDER = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER
TUBE_BIT = 4  # collision bit of the tubes: the lid meets them (and the robot) and nothing else
OVER_PADS = 2  # contact priority above the gripper's pads (1): what the pads close on sets the contact's rules
# A cap and a tube do not give under a gripper. MuJoCo's contact is a spring whose stiffness goes with the mass it
# holds up, and a tube weighs 11 g: with the default the pads sank into a cap by 1 to 7 mm a side, depending on the
# force, and at 235 N the gripper reported an empty hand. The shortest time constant the 2 ms step allows and an
# impedance near 1 leave about 0.2 mm a side at the gripper's full force, for a tube of any mass.
RIGID = {"solref": [0.004, 1.0], "solimp": [0.995, 0.9995, 0.0005, 0.5, 2.0]}
TUBE_FRICTION = (0.6, 0.005, 0.002)
GLASS = (0.86, 0.90, 0.92, 0.32)
BLOOD, GEL, WATER = (0.33, 0.03, 0.05, 1.0), (0.88, 0.84, 0.66, 1.0), (0.72, 0.84, 0.92, 0.55)
FILL = {L.GOLD: 0.074, L.LAVENDER: 0.068, L.BALANCE: 0.072}  # how high a tube is filled, from its tip
GEL_TOP = 0.021
INSIDE = 0.0056  # radius of what is in a tube
LABEL = (0.250, 0.050, 0.050)  # share of the way round, height, and the height of its middle above the tip
RACK_BLUE, RACK_GREY = (0.20, 0.46, 0.74), (0.78, 0.80, 0.80)
NAME_PLATE = (0.100, 0.022)


def _label_arc() -> float:
    return 2 * np.pi * (1.0 - LABEL[0])


def add_tube(spec, world, tube, position) -> None:
    """One tube standing with the tip of its rounded end at `position`."""
    r, length = L.TUBE_RADIUS, L.TUBE_LENGTH
    body = world.add_body(name=tube.name, pos=list(position), quat=[np.cos(tube.yaw / 2), 0, 0, np.sin(tube.yaw / 2)])
    body.add_freejoint(name=f"{tube.name}_joint")
    more = {
        "friction": TUBE_FRICTION,
        "condim": 6,
        "priority": OVER_PADS,
        **RIGID,
        "conaffinity": 1 | TUBE_BIT,
    }
    body.add_geom(
        name=tube.name,
        type=CAPSULE,
        pos=[0, 0, length / 2],
        size=[r, length / 2 - r, 0],
        rgba=GLASS,
        mass=0.008,
        **more,
    )
    cap_low = length - L.CAP_OVER
    body.add_geom(
        name=f"{tube.name}_cap", type=CYLINDER, pos=[0, 0, cap_low + L.CAP_HEIGHT / 2], size=[L.CAP_RADIUS, L.CAP_HEIGHT / 2, 0],
        rgba=[*L.CAP_COLOUR[tube.kind], 1.0], mass=0.003, **more,
    )  # fmt: skip
    seen = {"contype": 0, "conaffinity": 0, "mass": 0}
    stopper = [0.75 * c for c in L.CAP_COLOUR[tube.kind]]
    body.add_geom(
        name=f"{tube.name}_stopper",
        type=CYLINDER,
        pos=[0, 0, L.TUBE_TOP],
        size=[0.0045, 0.0003, 0],
        rgba=[*stopper, 1.0],
        **seen,
    )
    low, fill = 0.006, FILL[tube.kind]
    if tube.kind == L.GOLD:
        body.add_geom(
            name=f"{tube.name}_gel",
            type=CYLINDER,
            pos=[0, 0, (low + GEL_TOP) / 2],
            size=[INSIDE, (GEL_TOP - low) / 2, 0],
            rgba=GEL,
            **seen,
        )
        low = GEL_TOP
    content = WATER if tube.kind == L.BALANCE else BLOOD
    body.add_geom(
        name=f"{tube.name}_content",
        type=CYLINDER,
        pos=[0, 0, (low + fill) / 2],
        size=[INSIDE, (fill - low) / 2, 0],
        rgba=content,
        **seen,
    )
    name = f"label_{tube.name}"
    width = _label_arc() * (r + 0.0003) * 1000.0
    _material(spec, name, prints.tube_label(tube.lines, width, LABEL[1] * 1000.0))
    shapes.sleeve_arc(spec, name, r + 0.0003, LABEL[1], _label_arc())
    _skin(body, name, name, [0, 0, LABEL[2]])


def _bars(half, rows, columns) -> list[tuple[float, float, float, float]]:
    """The bars of a plate with a square opening at every (column, row): x0, x1, y0, y1 of each."""
    hx, hy, o = half[0] - L.RACK_END, half[1], L.OPENING / 2
    bars, y = [], -hy
    for row in sorted(rows):
        bars.append((-hx, hx, y, row - o))  # the bar before this row of openings, full length
        x = -hx
        for column in sorted(columns):
            bars.append((x, column - o, row - o, row + o))
            x = column + o
        bars.append((x, hx, row - o, row + o))
        y = row + o
    bars.append((-hx, hx, y, hy))
    return bars


def add_rack(spec, world, name: str, rack, half, places, colour, kg: float, title: str | None = None) -> None:
    """A rack standing on the bench. `places` are the middles of its openings in its own frame."""
    hx, hy = half
    top = L.RACK_PLATES[1]
    body = world.add_body(name=name, pos=[rack.x, rack.y, L.BENCH_TOP + 0.0005], euler=[0, 0, rack.turn])
    body.add_freejoint(name=f"{name}_joint")
    rows, columns = {y for _, y in places}, {x for x, _ in places}
    boxes = [([0, 0, L.RACK_BASE / 2], [hx, hy, L.RACK_BASE / 2])]
    boxes += [([side * (hx - L.RACK_END / 2), 0, top / 2], [L.RACK_END / 2, hy, top / 2]) for side in (-1, 1)]
    for height in L.RACK_PLATES:
        for x0, x1, y0, y1 in _bars(half, rows, columns):
            boxes.append(
                (
                    [(x0 + x1) / 2, (y0 + y1) / 2, height - L.RACK_PLATE / 2],
                    [(x1 - x0) / 2, (y1 - y0) / 2, L.RACK_PLATE / 2],
                )
            )
    volume = sum(8 * h[0] * h[1] * h[2] for _, h in boxes)
    for k, (pos, size) in enumerate(boxes):
        _box(
            body, f"{name}_{k}", pos, size, None, collide=True, rgba=[*colour, 1.0], friction=L.RACK_FRICTION,
            mass=kg * 8 * size[0] * size[1] * size[2] / volume,
        )  # fmt: skip
    if title is None:
        return
    _material(spec, f"{name}_title", prints.plate(title, NAME_PLATE[0] * 1000, NAME_PLATE[1] * 1000))
    _plate(spec, f"{name}_title", NAME_PLATE[0] / 2, NAME_PLATE[1] / 2)
    lip = (-hy + min(rows) - L.OPENING / 2) / 2  # the middle of the plate's lip before the openings
    _skin(body, f"{name}_title_top", f"{name}_title", [0, lip, top])
    _box(
        body,
        f"{name}_front",
        [0, -hy + 0.001, top / 2],
        [hx - L.RACK_END, 0.001, top / 2],
        None,
        rgba=[*colour, 1.0],
        mass=0,
    )
    _skin(body, f"{name}_title_front", f"{name}_title", [0, -hy, top / 2 + 0.004], [0.70710678, 0.70710678, 0.0, 0.0])
