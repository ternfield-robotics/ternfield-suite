"""lab: the centrifuge in the MuJoCo model, in its own frame (layout.py): the housing with the bowl, the rotor on
its spindle with six rigid tube holders, the lid on its hinge with the bar handle, and the control panel with the
START button, the display and the run lamp. What the display shows is switched by cell.py."""

import math

import mujoco
import numpy as np

from ternfield.cells.mill_scene import _cyl
from ternfield.cells.stacking_scene import _box
from ternfield.families.pick.packages import _material, _plate, _skin
from ternfield.general import model

from . import layout as L
from . import prints, shapes
from .wares import TUBE_BIT

BOX, CYLINDER, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH
INSET = 0.0008  # a face that would lie in the plane of another of a different colour is drawn this far inside it
TILT = math.radians(90.0 - L.PANEL_DEG)  # a frame turned by this about y has its x along the way a button goes in
PRESS = (math.cos(TILT), 0.0, -math.sin(TILT))  # into the panel
UP_SLOPE = (math.sin(TILT), 0.0, math.cos(TILT))
PANEL_MID = (L.PANEL_RUN / 2, 0.0, (L.PANEL_LOW + L.DECK) / 2)
WALL = 0.010
RING = 16  # boxes the bowl's wall is made of
BOWL_WALL = 0.040
HOLDER_SIDES = 8
ROTOR, LID, BUTTON = "rotor", "lid", "button_start"
DIGITS = 4
# The seven segments of a digit: middle (u, v) and whether it lies across, in shares of the digit's width and height.
SEGMENTS = ((0.5, 1.0, True), (1.0, 0.75, False), (1.0, 0.25, False), (0.5, 0.0, True), (0.0, 0.25, False), (0.0, 0.75, False), (0.5, 0.5, True))  # fmt: skip
DIGIT = (0.0075, 0.0130, 0.0016)  # width, height, stroke
DIGIT_PITCH = 0.0120
TIME_V = -0.009  # the row of digits, up the slope from the display's middle
MESSAGE_V = 0.011
MESSAGE_HALF = (0.044, 0.008)
LCD_OFF, LCD_ON = (0.56, 0.65, 0.52, 1.0), (0.08, 0.11, 0.09, 1.0)
LAMP_OFF, LAMP_ON = (0.16, 0.24, 0.17, 1.0), (0.20, 0.95, 0.35, 1.0)


def on_panel(u: float, v: float, out: float = 0.0) -> list[float]:
    """A point of the panel in the machine frame: `u` to the right as the operator reads it, `v` up the slope from
    the panel's middle, `out` off its face."""
    return [PANEL_MID[i] + v * UP_SLOPE[i] - out * PRESS[i] + (-u if i == 1 else 0.0) for i in range(3)]


def _panel_quat() -> list[float]:
    """Of a plate lying on the panel: its x to the operator's right, its y up the slope, its z out of the face."""
    columns = np.column_stack([(0.0, -1.0, 0.0), UP_SLOPE, [-c for c in PRESS]])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, columns.flatten())
    return quat.tolist()


def _housing(spec, body) -> None:
    depth, width, _ = L.HOUSING
    hy, foot, run = width / 2, L.FOOT, L.PANEL_RUN
    shell = {"collide": True}
    _box(
        body,
        "housing_front",
        [WALL / 2, 0, (foot + L.PANEL_LOW) / 2],
        [WALL / 2, hy, (L.PANEL_LOW - foot) / 2],
        "lab_housing",
        **shell,
    )
    _box(
        body,
        "housing_back",
        [depth - WALL / 2, 0, (foot + L.DECK) / 2],
        [WALL / 2, hy, (L.DECK - foot) / 2],
        "lab_housing",
        **shell,
    )
    _box(body, "housing_floor", [depth / 2, 0, foot + 0.004], [depth / 2 - INSET, hy - INSET, 0.004], "lab_housing_dark", **shell)  # fmt: skip
    spec.add_mesh(name="housing_cheek", uservert=np.ravel([(x, y, z) for y in (-WALL / 2, WALL / 2) for x, z in ((0, L.PANEL_LOW), (run, L.PANEL_LOW), (run, L.DECK))]))  # fmt: skip
    for k, side in enumerate((-1, 1)):
        y = side * (hy - WALL / 2)
        _box(
            body,
            f"housing_side{k}",
            [depth / 2, y, (foot + L.PANEL_LOW) / 2],
            [depth / 2, WALL / 2, (L.PANEL_LOW - foot) / 2],
            "lab_housing",
            **shell,
        )
        _box(
            body,
            f"housing_side{k}_high",
            [(run + depth) / 2, y, (L.PANEL_LOW + L.DECK) / 2],
            [(depth - run) / 2, WALL / 2, (L.DECK - L.PANEL_LOW) / 2],
            "lab_housing",
            **shell,
        )
        body.add_geom(
            name=f"housing_cheek{k}", type=MESH, meshname="housing_cheek", pos=[0, y, 0], material="lab_housing"
        )
        for j, x in enumerate((0.04, depth - 0.04)):
            _cyl(body, f"housing_foot{k}{j}", [x, side * (hy - 0.04), foot / 2], 0.014, foot / 2, "foam")
    slab = 0.006
    _box(
        body,
        "panel",
        [PANEL_MID[i] + slab * PRESS[i] for i in range(3)],
        [slab, hy - INSET, L.PANEL_LENGTH / 2],
        "lab_panel",
        euler=[0, TILT, 0],
        **shell,
    )
    # The top face with the bowl's round opening, and the bowl: drawn as lofted meshes, touched as boxes.
    centre, radius = L.BOWL, L.BOWL_RADIUS
    outline = lambda z: shapes.rectangle(run, depth, -hy, hy, z, centre)  # noqa: E731
    shapes.loft(
        spec,
        "deck",
        [
            outline(L.DECK),
            shapes.circle(radius, L.DECK, centre),
            shapes.circle(radius, L.DECK - 0.004, centre),
            outline(L.DECK - 0.004),
        ],
    )
    body.add_geom(name="deck", type=MESH, meshname="deck", material="lab_housing", contype=0, conaffinity=0)
    low = L.BOWL_FLOOR
    cup = [
        shapes.circle(radius + 0.002, L.DECK - 0.002, centre),
        shapes.circle(radius, L.DECK - 0.002, centre),
        shapes.circle(radius, low, centre),
    ]
    cup += [
        shapes.circle(1e-4, low, centre),
        shapes.circle(1e-4, low - 0.002, centre),
        shapes.circle(radius + 0.002, low - 0.002, centre),
    ]
    shapes.loft(spec, "bowl", cup)
    body.add_geom(name="bowl", type=MESH, meshname="bowl", material="lab_bowl", contype=0, conaffinity=0)
    hidden = {"collide": True, "group": 3}
    _box(
        body,
        "bowl_floor",
        [centre[0], centre[1], low - 0.01],
        [radius + BOWL_WALL, radius + BOWL_WALL, 0.01],
        None,
        **hidden,
    )
    for k in range(RING):
        angle = 2 * math.pi * (k + 0.5) / RING
        r = radius + BOWL_WALL / 2
        half = [BOWL_WALL / 2, (radius + BOWL_WALL) * math.tan(math.pi / RING), (L.DECK - low) / 2]
        _box(
            body,
            f"bowl_wall{k}",
            [centre[0] + r * math.cos(angle), centre[1] + r * math.sin(angle), (L.DECK + low) / 2],
            half,
            None,
            euler=[0, 0, angle],
            **hidden,
        )
    x0, x1 = centre[0] - radius, centre[0] + radius
    for name, (a, b, c, d) in (
        ("front", (run, x0, -hy, hy)),
        ("back", (x1, depth, -hy, hy)),
        ("right", (x0, x1, -hy, -radius)),
        ("left", (x0, x1, radius, hy)),
    ):
        _box(
            body,
            f"deck_{name}",
            [(a + b) / 2, (c + d) / 2, L.DECK - 0.01],
            [(b - a) / 2, (d - c) / 2, 0.01],
            None,
            **hidden,
        )
    shapes.sticker(
        spec,
        body,
        "maker_plate",
        prints.plate("SPINLINE 6\n3400 RPM  6 x 10 ML", 90, 26, (228, 230, 232), border=False),
        (0.045, 0.013),
        [-0.0002, 0.075, 0.075],
        [0.5, 0.5, -0.5, -0.5],
    )


def _rotor(spec, body, angle: float) -> None:
    rotor = body.add_body(name=ROTOR, pos=[L.BOWL[0], L.BOWL[1], 0.0], euler=[0, 0, angle])
    rotor.add_joint(
        name=ROTOR,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, 1],
        frictionloss=L.ROTOR_DRAG[0],
        damping=L.ROTOR_DRAG[1],
    )
    solid = {"contype": 1, "conaffinity": 1}
    head = _cyl(
        rotor,
        "rotor_head",
        [0, 0, sum(L.HEAD_Z) / 2],
        L.HEAD_RADIUS,
        (L.HEAD_Z[1] - L.HEAD_Z[0]) / 2,
        "lab_rotor",
        mass=L.ROTOR_KG,
    )
    head.contype, head.conaffinity = 1, 1
    _cyl(
        rotor,
        "rotor_spindle",
        [0, 0, (L.BOWL_FLOOR + L.HEAD_Z[0]) / 2],
        0.011,
        (L.HEAD_Z[0] - L.BOWL_FLOOR) / 2,
        "steel",
        mass=0,
    )
    knob = _cyl(
        rotor,
        "rotor_knob",
        [0, 0, (L.HEAD_Z[1] + L.KNOB[1]) / 2],
        L.KNOB[0],
        (L.KNOB[1] - L.HEAD_Z[1]) / 2,
        "lab_knob",
        mass=0,
    )
    knob.contype, knob.conaffinity = 1, 1
    _material(spec, "rotor_numbers", prints.head_numbers(L.PLACES, L.HEAD_RADIUS * 1000))
    shapes.disc(spec, "rotor_numbers", L.HEAD_RADIUS)
    _skin(rotor, "rotor_numbers", "rotor_numbers", [0, 0, L.HEAD_Z[1]])
    outer = L.HOLDER_BORE + L.HOLDER_WALL
    foot = 0.004
    shapes.shell(spec, "holder", L.HOLDER_BORE, outer, L.HOLDER_DEPTH + foot)
    for place in range(L.PLACES):
        at = place * 2 * math.pi / L.PLACES
        c, s = math.cos(at), math.sin(at)
        x, y = L.PITCH_RADIUS * c, L.PITCH_RADIUS * s
        name = f"holder{place + 1}"
        rotor.add_geom(
            name=name,
            type=MESH,
            meshname="holder",
            pos=[x, y, L.HOLDER_FLOOR - foot],
            material="lab_holder",
            contype=0,
            conaffinity=0,
            mass=0,
        )
        rotor.add_geom(
            name=f"{name}_floor",
            type=CYLINDER,
            pos=[x, y, L.HOLDER_FLOOR - foot / 2],
            size=[outer, foot / 2, 0],
            material="foam",
            mass=0,
            **solid,
        )
        for k in range(HOLDER_SIDES):
            turn = 2 * math.pi * k / HOLDER_SIDES
            r = L.HOLDER_BORE + L.HOLDER_WALL / 2
            half = [L.HOLDER_WALL / 2, outer * math.tan(math.pi / HOLDER_SIDES), L.HOLDER_DEPTH / 2]
            pos = [x + r * math.cos(turn), y + r * math.sin(turn), L.HOLDER_FLOOR + L.HOLDER_DEPTH / 2]
            _box(rotor, f"{name}_wall{k}", pos, half, None, collide=True, euler=[0, 0, turn], group=3, mass=0)
        reach = (L.HEAD_RADIUS - 0.006, L.PITCH_RADIUS - outer + 0.001)
        mid = sum(reach) / 2
        _box(
            rotor,
            f"{name}_arm",
            [mid * c, mid * s, sum(L.HEAD_Z) / 2],
            [(reach[1] - reach[0]) / 2, 0.006, (L.HEAD_Z[1] - L.HEAD_Z[0]) / 2],
            "lab_rotor",
            collide=True,
            euler=[0, 0, at],
            mass=0,
        )


def _lid(spec, body) -> None:
    """Shut in the model; cell.start opens it where a job starts with it open. The lid's frame is on the hinge axis; shut, the lid reaches from there toward the machine's front."""
    lid = body.add_body(name=LID, pos=[L.HINGE[0], 0.0, L.HINGE[1]], gravcomp=1.0)
    lid.add_joint(
        name=LID, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[0, math.radians(L.LID_MAX_DEG)], limited=True,
        damping=L.LID_DAMPING, frictionloss=L.LID_FRICTION, ref=0.0,
    )  # fmt: skip
    length = L.LID_X[1] - L.LID_X[0]
    low, high = L.DECK - L.HINGE[1], L.HOUSING[2] - L.HINGE[1]
    more = {"contype": model.ROBOT_BIT | TUBE_BIT, "conaffinity": 0}
    lid.add_geom(
        name="lid",
        type=BOX,
        pos=[-length / 2, 0, (low + high) / 2],
        size=[length / 2, L.LID_HALF_Y, (high - low) / 2],
        material="lab_lid",
        mass=L.LID_KG,
        **more,
    )
    seen = {"contype": 0, "conaffinity": 0, "mass": 0}
    port = [L.BOWL[0] - L.HINGE[0], 0, high]
    lid.add_geom(name="lid_port", type=CYLINDER, pos=port, size=[0.045, 0.0006, 0], material="lab_port", **seen)
    lid.add_geom(
        name="lid_port_rim",
        type=CYLINDER,
        pos=[port[0], 0, high - 0.0002],
        size=[0.050, 0.0006, 0],
        material="lab_panel",
        **seen,
    )
    bar = [-length - L.HANDLE_BEFORE, 0, L.HANDLE_Z - L.HINGE[1]]
    lid.add_geom(
        name="lid_handle",
        type=CYLINDER,
        pos=bar,
        euler=[math.pi / 2, 0, 0],
        size=[L.HANDLE_RADIUS, L.HANDLE_HALF, 0],
        material="steel",
        mass=0,
        friction=[0.6, 0.005, 0.0001],
        **more,
    )
    for k, side in enumerate((-1, 1)):
        lid.add_geom(
            name=f"lid_handle_post{k}",
            type=BOX,
            pos=[-length - L.HANDLE_BEFORE / 2, side * L.HANDLE_POSTS, bar[2]],
            size=[L.HANDLE_BEFORE / 2, 0.006, 0.005],
            material="steel",
            mass=0,
            **more,
        )
    shapes.sticker(
        spec,
        lid,
        "lid_caution",
        prints.plate("CAUTION\nBALANCE THE LOAD\nDO NOT OPEN WHILE RUNNING", 80, 30, (244, 208, 40)),
        (0.040, 0.015),
        [-length + 0.050, 0.085, high],
        [0.70710678, 0, 0, -0.70710678],
    )


def _panel(spec, body) -> None:
    quat = _panel_quat()
    seen = {"contype": 0, "conaffinity": 0}
    hu, hv = L.DISPLAY_HALF
    u0 = -L.DISPLAY_Y  # the operator's right is the machine's -y
    body.add_geom(
        name="display_bezel",
        type=BOX,
        pos=on_panel(u0, 0, 0.0005),
        quat=quat,
        size=[hu + 0.004, hv + 0.004, 0.0005],
        material="lab_bezel",
        **seen,
    )
    body.add_geom(
        name="display", type=BOX, pos=on_panel(u0, 0, 0.0012), quat=quat, size=[hu, hv, 0.0003], rgba=LCD_OFF, **seen
    )
    for text in prints.MESSAGES:
        name = f"message_{text.lower()}"
        _material(spec, name, prints.message(text, MESSAGE_HALF[0] * 2000, MESSAGE_HALF[1] * 2000))
    _plate(spec, "message", *MESSAGE_HALF)
    body.add_geom(
        name="display_message",
        type=MESH,
        meshname="message",
        material="message_ready",
        pos=on_panel(u0, MESSAGE_V, 0.0015),
        quat=quat,
        **seen,
    )
    w, h, stroke = DIGIT
    for digit in range(DIGITS):
        left = u0 + (digit - DIGITS / 2) * DIGIT_PITCH + (DIGIT_PITCH - w) / 2 + (0.003 if digit >= 2 else -0.003)
        for k, (su, sv, across) in enumerate(SEGMENTS):
            size = [w / 2 - stroke / 2, stroke / 2, 0.0002] if across else [stroke / 2, h / 4 - stroke / 2, 0.0002]
            body.add_geom(
                name=f"digit{digit}_{k}",
                type=BOX,
                pos=on_panel(left + su * w, TIME_V - h / 2 + sv * h, 0.0017),
                quat=quat,
                size=size,
                rgba=LCD_OFF,
                **seen,
            )
    for k, v in enumerate((-0.003, 0.003)):
        body.add_geom(
            name=f"colon{k}",
            type=BOX,
            pos=on_panel(u0, TIME_V + v, 0.0017),
            quat=quat,
            size=[stroke / 2, stroke / 2, 0.0002],
            rgba=LCD_OFF,
            **seen,
        )
    lamp_u = -L.LAMP_Y
    body.add_geom(
        name="run_lamp",
        type=CYLINDER,
        pos=on_panel(lamp_u, 0.004, 0.002),
        quat=quat,
        size=[0.005, 0.002, 0],
        rgba=LAMP_OFF,
        **seen,
    )
    shapes.sticker(
        spec,
        body,
        "legend_run",
        prints.plate("RUN", 16, 7, (40, 42, 46), (236, 236, 230), border=False),
        (0.008, 0.0035),
        on_panel(lamp_u, -0.012, 0.0004),
        quat,
    )
    button_u = -L.BUTTON_Y
    shapes.sticker(
        spec,
        body,
        "legend_start",
        prints.plate("START", 26, 9, (236, 236, 230)),
        (0.013, 0.0045),
        on_panel(button_u, -0.026, 0.0004),
        quat,
    )
    button = body.add_body(name=BUTTON, pos=on_panel(button_u, 0.0, L.BUTTON_PROUD), euler=[0, TILT, 0])
    button.add_joint(
        name=BUTTON, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, L.BUTTON_TRAVEL], limited=True,
        stiffness=L.BUTTON_SPRING, springref=-L.BUTTON_PRELOAD, damping=8.0, armature=0.02,
    )  # fmt: skip
    button.add_geom(
        name=BUTTON, type=CYLINDER, pos=[L.BUTTON_PROUD / 2, 0, 0], euler=[0, math.pi / 2, 0], size=[L.BUTTON_RADIUS, L.BUTTON_PROUD / 2, 0],
        rgba=[0.10, 0.62, 0.22, 1.0], mass=0.05, contype=model.ROBOT_BIT, conaffinity=0,
    )  # fmt: skip
    body.add_geom(
        name="button_collar",
        type=CYLINDER,
        pos=on_panel(button_u, 0.0, 0.001),
        quat=quat,
        size=[L.BUTTON_RADIUS + 0.004, 0.001, 0],
        rgba=[0.75, 0.76, 0.77, 1],
        **seen,
    )


def build(spec, world, bench) -> None:
    body = world.add_body(name="centrifuge", pos=[L.MACHINE[0], L.MACHINE[1], L.BENCH_TOP])
    _housing(spec, body)
    _rotor(spec, body, bench.rotor_angle)
    _lid(spec, body)
    _panel(spec, body)
