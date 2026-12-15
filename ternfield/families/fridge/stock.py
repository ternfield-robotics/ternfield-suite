"""fridge: the units in the MuJoCo model. A unit is one rigid body on a free joint: a can or a bottle is a cylinder
(a bottle with a narrower neck and cap on top), a carton touches things with a convex mesh of its corners. The
print is a thin textured skin that touches nothing."""

import mujoco
import numpy as np

from ternfield.families.pick.packages import HIDDEN, SKIN, _material, _plate, _skin, _sleeve

from . import prints
from .catalogue import BOTTLE, CARTON, KINDS, NECK, PRODUCTS

CYLINDER, MESH, BOX = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX
TORSION, ROLLING = 0.005, 0.002  # a unit on its side rolls, and stops
# The gripper's pads are set to win over what they touch, and they take a round thing at one point without any hold
# against turning: a bottle between them swung like a pendulum. A unit's contact rules rank with the pads', so the
# pair has the pads' grip and the unit's hold against turning, as a pad's width gives it (about width / 4 = TORSION).
WITH_PADS = 1
WRAP_SHARE = 0.8  # of a round unit's body height that the print covers
FACES = (
    (0.5, 0.5, 0.5, 0.5),
    (0.0, 0.0, 0.70710678, 0.70710678),
    (0.5, 0.5, -0.5, -0.5),
    (0.70710678, 0.70710678, 0.0, 0.0),
)
NORMALS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def prepare(spec, names) -> None:
    """The print materials and meshes of the products named, each made once."""
    for name in sorted(set(names)):
        kind = KINDS[PRODUCTS[name].kind]
        key = _key(name)
        if kind.name == CARTON:
            half = [kind.width / 2, kind.width / 2, kind.height / 2]
            corners = [[x * half[0], y * half[1], z * half[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            spec.add_mesh(name=f"solid_{key}", uservert=np.ravel(corners))
            _material(spec, f"print_{key}", prints.unit_print(name, kind.width * 1000, kind.height * 1000, 1))
            _plate(spec, f"print_{key}", kind.width / 2, kind.height / 2)
        else:
            height = WRAP_SHARE * kind.body_height
            around = 3.14159 * kind.width
            _material(spec, f"print_{key}", prints.unit_print(name, around * 1000, height * 1000, 2))
            _sleeve(spec, f"print_{key}", kind.width / 2 + SKIN, height)


def _key(name: str) -> str:
    return name.lower().replace(" ", "_")


def add(world, unit: str, product_name: str, position, yaw: float) -> None:
    """One unit standing with its foot's centre at `position`, on a free joint named `<unit>_joint`."""
    product = PRODUCTS[product_name]
    kind, key = KINDS[product.kind], _key(product_name)
    centre = [position[0], position[1], position[2] + kind.height / 2 + 0.0005]
    body = world.add_body(name=unit, pos=centre, quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    body.add_freejoint(name=f"{unit}_joint")
    friction = [kind.friction, TORSION, ROLLING]
    foot = -kind.height / 2
    if kind.name == CARTON:
        half = [kind.width / 2, kind.width / 2, kind.height / 2]
        body.add_geom(
            name=unit,
            type=MESH,
            meshname=f"solid_{key}",
            mass=kind.kg,
            friction=friction,
            condim=4,
            priority=WITH_PADS,
            group=HIDDEN,
        )
        body.add_geom(
            name=f"{unit}_board", type=BOX, size=half, rgba=[*product.colour, 1.0], contype=0, conaffinity=0, mass=0
        )
        for k, (quat, (nx, ny)) in enumerate(zip(FACES, NORMALS)):
            _skin(body, f"{unit}_print{k}", f"print_{key}", [nx * half[0], ny * half[1], 0], quat)
        return
    radius = kind.width / 2
    more = {"friction": friction, "condim": 6, "priority": WITH_PADS}
    body.add_geom(
        name=unit, type=CYLINDER, pos=[0, 0, foot + kind.body_height / 2], size=[radius, kind.body_height / 2, 0],
        rgba=[*product.colour, 1.0], mass=kind.kg - 0.02, **more,
    )  # fmt: skip
    _skin(body, f"{unit}_print", f"print_{key}", [0, 0, foot + kind.body_height / 2])
    if kind.name == BOTTLE:
        rest = kind.height - kind.body_height
        body.add_geom(
            name=f"{unit}_neck", type=CYLINDER, pos=[0, 0, foot + kind.body_height + rest / 2],
            size=[NECK / 2, rest / 2, 0],
            rgba=[*product.accent, 1.0], mass=0.02, **more,
        )  # fmt: skip
        body.add_geom(
            name=f"{unit}_shoulder", type=CYLINDER, pos=[0, 0, foot + kind.body_height + 0.012],
            size=[radius - 0.008, 0.012, 0],
            rgba=[*product.colour, 1.0], contype=0, conaffinity=0, mass=0,
        )  # fmt: skip
    else:
        body.add_geom(
            name=f"{unit}_lid", type=CYLINDER, pos=[0, 0, -foot - 0.001], size=[radius - 0.004, 0.0015, 0],
            rgba=[0.80, 0.81, 0.82, 1.0], contype=0, conaffinity=0, mass=0.02,
        )  # fmt: skip
