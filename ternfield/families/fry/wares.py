"""fry: the baskets, the pieces of product and the pans in the MuJoCo model. A basket is one rigid body on a free
joint. It is drawn as wire mesh on a frame of rod; what it touches with is plates (floor, four walls) just inside
the wires, so that no piece falls through or sticks in a mesh, four feet under the floor, the hook, the handle's
rods as one bar and the grip. A piece is one rigid body on a free joint: a box that is drawn as a rounded lump
whose colour cell.py sets from its seconds under the oil. A pan stands where the seed put it and does not move."""

import math

import mujoco
import numpy as np

from ternfield.families.lab import prints, shapes
from ternfield.cells.stacking_scene import _box

from . import fryer
from . import layout as L

BOX, SPHERE, ELLIPSOID, CAPSULE = (
    mujoco.mjtGeom.mjGEOM_BOX,
    mujoco.mjtGeom.mjGEOM_SPHERE,
    mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    mujoco.mjtGeom.mjGEOM_CAPSULE,
)
HIDDEN = 3  # geom group of what is touched and not drawn
OVER_PADS = 2  # contact priority above the gripper's pads (1): what the pads close on sets the contact's rules
# The grip does not give under the gripper (as lab's tubes: the shortest time constant the 2 ms step allows and an
# impedance near 1), so the gripper's reading is the grip's thickness at any force.
RIGID = {"solref": [0.004, 1.0], "solimp": [0.995, 0.9995, 0.0005, 0.5, 2.0]}
WIRE = 0.0016  # thickness of a mesh wire as drawn
WIRE_PITCH = 0.0125
ROD = 0.005  # the frame's and the handle's rod
HANDLE_HALF_Y = 0.016  # the handle's two rods are this far either side of the middle
# Shares of a basket's mass.
SHARE = {"floor": 0.26, "side": 0.17, "end": 0.08, "hook": 0.03, "riser": 0.07, "level": 0.04, "grip": 0.10}
assert abs(SHARE["floor"] + 2 * SHARE["side"] + 2 * SHARE["end"] + sum(SHARE[k] for k in ("hook", "riser", "level", "grip")) - 1) < 1e-9  # fmt: skip
BREADING = "fry_breading"
LABEL = (0.150, 0.050)  # a pan's label
LABEL_LEAN = math.radians(35.0)  # the label's holder leans back from the vertical by this much


def materials(spec) -> None:
    spec.add_material(name="fry_nickel", rgba=[0.80, 0.80, 0.76, 1.0], specular=0.9, shininess=0.8)
    spec.add_material(name="fry_grip", rgba=[0.10, 0.30, 0.62, 1.0], specular=0.3, shininess=0.4)
    # A pan's rim is bright; inside it is drawn darker, as a deep pan looks from above, so that two pans side by
    # side are seen as two.
    fryer.finished(spec, "fry_pan", (0.92, 0.93, 0.94), 1.0, fryer.BRUSHED, 4.0, 0.8)
    fryer.finished(spec, "fry_pan_inside", (0.58, 0.59, 0.61), 0.6, fryer.BRUSHED, 4.0)
    fryer.grain(spec, "fry_crumb", 64, _crumbed)
    fryer.finished(spec, BREADING, L.FROZEN, 0.1, "fry_crumb", 28.0, 0.2)


def _crumbed(rng, px: int) -> np.ndarray:
    """Breading: crumbs lighter and darker than the piece's colour, some of them two pixels across."""
    fine = rng.normal(0, 0.10, (px, px))
    coarse = rng.normal(0, 0.10, (px // 2, px // 2)).repeat(2, axis=0).repeat(2, axis=1)
    return 0.86 + fine + coarse


def lumps(piece: str) -> tuple[str, ...]:
    """The geoms a piece is drawn with; cell.py colours them."""
    return (piece, f"{piece}_lump0", f"{piece}_lump1")


def _wires(body, name: str, origin, u, v, size_u: float, size_v: float) -> None:
    """A rectangle of mesh: wires along `u` and along `v` (unit vectors along axes of the basket), `origin` its
    middle."""
    origin, u, v = np.asarray(origin, float), np.asarray(u, float), np.asarray(v, float)
    seen = {"contype": 0, "conaffinity": 0, "mass": 0, "material": "fry_nickel"}
    for along, across, length, width, tag in ((u, v, size_u, size_v, "u"), (v, u, size_v, size_u, "v")):
        count = max(2, round(width / WIRE_PITCH))
        for k in range(1, count):
            at = origin + across * (k / count - 0.5) * width
            half = np.abs(along) * (length / 2) + (1 - np.abs(along)) * (WIRE / 2)
            body.add_geom(name=f"{name}_{tag}{k}", type=BOX, pos=at.tolist(), size=half.tolist(), **seen)


def add_basket(spec, world, basket, position, kg: float = L.BASKET_KG) -> None:
    """One basket with the middle of its floor's underside at `position` (world), level, its handle toward -x."""
    length, width, height = L.BASKET
    a, b, t = length / 2, width / 2, L.BASKET_PLATE
    name = basket.name
    body = world.add_body(name=name, pos=list(position))
    body.add_freejoint(name=f"{name}_joint")
    solid = {"group": HIDDEN, "friction": L.STEEL_FRICTION}
    plates = (
        ("floor", [0, 0, t / 2], [a, b, t / 2], SHARE["floor"]),
        ("side0", [0, b - t / 2, height / 2], [a, t / 2, height / 2], SHARE["side"]),
        ("side1", [0, -b + t / 2, height / 2], [a, t / 2, height / 2], SHARE["side"]),
        ("end_front", [-a + t / 2, 0, height / 2], [t / 2, b, height / 2], SHARE["end"]),
        ("end_far", [a - t / 2, 0, height / 2], [t / 2, b, height / 2], SHARE["end"]),
    )
    for part, pos, half, share in plates:
        _box(body, f"{name}_{part}", pos, half, None, collide=True, mass=share * kg, **solid)
    for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        body.add_geom(
            name=f"{name}_foot{k}", type=SPHERE, size=[L.FOOT, 0, 0], mass=0, material="fry_nickel",
            pos=[sx * (a - 0.02), sy * (b - 0.02), L.FOOT - L.FOOT_PROUD], friction=L.STEEL_FRICTION,
        )  # fmt: skip
    # The mesh and the frame, as drawn.
    _wires(body, f"{name}_mesh_floor", [0, 0, WIRE / 2], [1, 0, 0], [0, 1, 0], length, width)
    for k, side in enumerate((1, -1)):
        _wires(
            body, f"{name}_mesh_side{k}", [0, side * (b - WIRE / 2), height / 2], [1, 0, 0], [0, 0, 1], length, height
        )
        _wires(body, f"{name}_mesh_end{k}", [side * (a - WIRE / 2), 0, height / 2], [0, 1, 0], [0, 0, 1], width, height)
    seen = {"contype": 0, "conaffinity": 0, "mass": 0}
    r = ROD / 2
    for z, tag in ((height - r, "top"), (r, "low")):
        for k, side in enumerate((1, -1)):
            _box(body, f"{name}_frame_{tag}_side{k}", [0, side * (b - r), z], [a, r, r], "fry_nickel", **seen)
            _box(body, f"{name}_frame_{tag}_end{k}", [side * (a - r), 0, z], [r, b, r], "fry_nickel", **seen)
    for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _box(body, f"{name}_frame_post{k}", [sx * (a - r), sy * (b - r), height / 2], [r, r, height / 2], "fry_nickel", **seen)  # fmt: skip
    _hook(body, name, kg)
    _handle(body, name, kg)


def _hook(body, name: str, kg: float) -> None:
    a, height, t = L.BASKET[0] / 2, L.BASKET[2], L.HOOK_THICK
    top = height + L.HOOK_RISE
    over = L.HOOK_SLOT + t  # the strip reaches this far beyond the basket's end
    solid = {"collide": True, "friction": L.STEEL_FRICTION}
    _box(body, f"{name}_hook_riser", [a - t / 2, 0, height + L.HOOK_RISE / 2], [t / 2, L.HOOK_HALF_Y, L.HOOK_RISE / 2], "fry_nickel", mass=SHARE["hook"] * kg / 3, **solid)  # fmt: skip
    _box(body, f"{name}_hook_top", [a + over / 2 - t / 2, 0, top - t / 2], [over / 2 + t / 2, L.HOOK_HALF_Y, t / 2], "fry_nickel", mass=SHARE["hook"] * kg / 3, **solid)  # fmt: skip
    # The lip: from the strip's outer end down, leaning outward.
    lean = L.HOOK_FLARE
    mid = [a + L.HOOK_SLOT + t / 2 + math.sin(lean) * L.HOOK_LIP / 2, 0, top - t - math.cos(lean) * L.HOOK_LIP / 2]
    _box(body, f"{name}_hook_lip", mid, [t / 2, L.HOOK_HALF_Y, L.HOOK_LIP / 2], "fry_nickel", euler=[0, -lean, 0], mass=SHARE["hook"] * kg / 3, **solid)  # fmt: skip


def _handle(body, name: str, kg: float) -> None:
    a, height = L.BASKET[0] / 2, L.BASKET[2]
    run, rise = L.HANDLE_RISER
    length = math.hypot(run, rise)
    pitch = math.atan2(rise, run)
    seen = {"contype": 0, "conaffinity": 0, "mass": 0}
    r = ROD / 2
    # Two rods side by side, drawn; touched as one bar between them.
    for k, side in enumerate((1, -1)):
        y = side * HANDLE_HALF_Y
        body.add_geom(
            name=f"{name}_riser_rod{k}", type=CAPSULE, material="fry_nickel", size=[r, 0, 0],
            fromto=[-a, y, height - r, -a - run, y, height + rise], **seen,
        )  # fmt: skip
        body.add_geom(
            name=f"{name}_level_rod{k}", type=CAPSULE, material="fry_nickel", size=[r, 0, 0],
            fromto=[-a - run, y, height + rise, -a - run - L.HANDLE_LEVEL - 0.01, y, height + rise], **seen,
        )  # fmt: skip
    _box(
        body, f"{name}_riser", [-a - run / 2, 0, height + rise / 2 - r / 2], [length / 2, HANDLE_HALF_Y + r, r], None,
        collide=True, euler=[0, pitch, 0], group=HIDDEN, mass=SHARE["riser"] * kg, friction=L.STEEL_FRICTION,
    )  # fmt: skip
    _box(
        body, f"{name}_level", [-a - run - L.HANDLE_LEVEL / 2, 0, height + rise], [L.HANDLE_LEVEL / 2, HANDLE_HALF_Y + r, r],
        None, collide=True, group=HIDDEN, mass=SHARE["level"] * kg, friction=L.STEEL_FRICTION,
    )  # fmt: skip
    body.add_geom(
        name=f"{name}_grip", type=BOX, pos=[L.GRIP_X, 0, L.GRIP_Z], size=[v / 2 for v in L.GRIP], material="fry_grip",
        mass=SHARE["grip"] * kg, friction=L.GRIP_FRICTION, priority=OVER_PADS, **RIGID,
    )  # fmt: skip


def add_piece(spec, world, piece, product: str, position, yaw_world: float, turn: int = 1) -> None:
    half = [v / 2 for v in L.PIECE[product]]
    body = world.add_body(name=piece.name, pos=list(position), euler=[0, 0, yaw_world])
    body.add_freejoint(name=f"{piece.name}_joint")
    body.add_geom(
        name=f"{piece.name}_solid", type=BOX, size=half, mass=L.PIECE_KG[product], friction=L.PIECE_FRICTION,
        group=HIDDEN,
    )  # fmt: skip
    # Drawn as three breaded lumps grown together, which fill the box's faces' middles and a little more; `turn`
    # (1 or -1) mirrors them, so that not every piece is the same.
    a, b, c = half
    seen = {"type": ELLIPSOID, "material": BREADING, "rgba": [*L.FROZEN, 1.0], "contype": 0, "conaffinity": 0, "mass": 0}  # fmt: skip
    first, second, third = lumps(piece.name)
    body.add_geom(name=first, size=[1.0 * a, 1.08 * b, 1.0 * c], **seen)
    body.add_geom(name=second, pos=[0.50 * a, turn * 0.18 * b, 0.12 * c], size=[0.66 * a, 1.0 * b, 0.95 * c], **seen)
    body.add_geom(name=third, pos=[-0.52 * a, -turn * 0.20 * b, -0.05 * c], size=[0.62 * a, 0.92 * b, 1.0 * c], **seen)


def add_pan(spec, world, pan) -> None:
    """A steam table pan standing on the counter, its long side along x, with its label on a holder at the front."""
    length, width, depth = L.PAN
    a, b, t = length / 2, width / 2, L.PAN_WALL
    body = world.add_body(name=pan.name, pos=[pan.x, pan.y, L.COUNTER_TOP])
    solid = {"collide": True, "friction": L.STEEL_FRICTION}
    _box(body, f"{pan.name}_floor", [0, 0, t / 2], [a, b, t / 2], "fry_pan_inside", **solid)
    for k, side in enumerate((1, -1)):
        _box(
            body,
            f"{pan.name}_side{k}",
            [0, side * (b - t / 2), depth / 2],
            [a, t / 2, depth / 2],
            "fry_pan_inside",
            **solid,
        )
        _box(
            body,
            f"{pan.name}_end{k}",
            [side * (a - t / 2), 0, depth / 2],
            [t / 2, b, depth / 2],
            "fry_pan_inside",
            **solid,
        )
        _box(body, f"{pan.name}_rim_side{k}", [0, side * (b + L.PAN_RIM / 2), depth - 0.001], [a + L.PAN_RIM, L.PAN_RIM / 2, 0.001], "fry_pan", **solid)  # fmt: skip
        _box(body, f"{pan.name}_rim_end{k}", [side * (a + L.PAN_RIM / 2), 0, depth - 0.001], [L.PAN_RIM / 2, b, 0.001], "fry_pan", **solid)  # fmt: skip
    # The label: a card in a holder clipped onto the front rim, leaning back so that it is read from above and
    # from the front.
    hw, hh = LABEL[0] / 2, LABEL[1] / 2
    c, s = math.cos(LABEL_LEAN), math.sin(LABEL_LEAN)
    x = -a - L.PAN_RIM - 0.004
    mid = [x + s * hh, 0, depth + c * hh]
    columns = np.column_stack([(0.0, -1.0, 0.0), (s, 0.0, c), (-c, 0.0, s)])  # the card's right, its top, its face
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, columns.flatten())
    back = [mid[0] + 0.002 * c, 0, mid[2] - 0.002 * s]
    body.add_geom(name=f"{pan.name}_label_holder", type=BOX, pos=back, quat=quat.tolist(), size=[hw + 0.004, hh + 0.004, 0.0015], material="fry_pan", contype=0, conaffinity=0)  # fmt: skip
    _box(body, f"{pan.name}_label_clip", [x + 0.004, 0, depth - 0.008], [0.006, hw * 0.6, 0.010], "fry_pan")
    shapes.sticker(spec, body, f"{pan.name}_label", prints.plate(pan.product.upper(), LABEL[0] * 1000, LABEL[1] * 1000), (hw, hh), mid, quat.tolist())  # fmt: skip
