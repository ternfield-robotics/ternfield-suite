"""pick: the packages in the MuJoCo model. A package is one rigid body: a box (it touches things with a convex mesh
of its corners), or a cylinder with a cap, in the package's plain colour, with the printed label as a thin textured
skin on it that touches nothing. A carton has the label on its top and on both long sides; a can or bottle has it
wrapped around its body."""

import math

import mujoco
import numpy as np

from . import labels
from .catalogue import BOTTLE, PRODUCTS, Product
from .shapes import half_sizes

BOX, CYLINDER, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH
HIDDEN = 3  # the geom group that no camera shows
SKIN = 0.0004  # m: how far a label stands off the package
SEGMENTS = 48  # of a wrap-around label
CARTON_FRICTION = (0.5, 0.005, 0.0001)  # printed board on board, on plastic and on a belt
ROUND_FRICTION = (0.5, 0.005, 0.002)  # the last: a can or bottle on its side rolls, and stops
TOP = (1.0, 0.0, 0.0, 0.0)
SIDES = ((0.0, 0.0, 0.70710678, 0.70710678), (0.70710678, 0.70710678, 0.0, 0.0))  # the label on the +y and on the -y face


def _material(spec, name: str, picture) -> None:
    data = labels.pixels(picture)
    texture = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=data.shape[1], height=data.shape[0], nchannel=3)
    texture.data = data.tobytes()
    material = spec.add_material(name=name, specular=0.1)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name


def _plate(spec, name: str, half_x: float, half_y: float) -> None:
    """A flat label: a thin slab with the picture on its upper face, the picture's top along the slab's +y."""
    corners = [(x, y) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    vertices = [(x * half_x, y * half_y, z) for z in (0.0, SKIN) for x, y in corners]
    coords = [((x + 1) / 2, (1 - y) / 2) for _ in (0, 1) for x, y in corners]
    faces = [(4, 5, 6), (4, 6, 7), (0, 2, 1), (0, 3, 2)]
    faces += [f for k in range(4) for f in ((k, (k + 1) % 4, 4 + (k + 1) % 4), (k, 4 + (k + 1) % 4, 4 + k))]
    spec.add_mesh(name=name, uservert=np.ravel(vertices), userface=np.ravel(faces), usertexcoord=np.ravel(coords))


def _sleeve(spec, name: str, radius: float, height: float) -> None:
    """A wrap-around label: a prism about z with the picture once around it, reading left to right from outside."""
    vertices, coords = [], []
    for z, v in ((-height / 2, 1.0), (height / 2, 0.0)):
        for k in range(SEGMENTS + 1):  # the first column again at the end: the picture's two edges meet there
            angle = 2 * math.pi * k / SEGMENTS
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))
            coords.append((k / SEGMENTS, v))
    low, high = len(vertices), len(vertices) + 1
    vertices += [(0.0, 0.0, -height / 2), (0.0, 0.0, height / 2)]
    coords += [(0.0, 1.0), (0.0, 0.0)]
    faces, n = [], SEGMENTS + 1
    for k in range(SEGMENTS):
        faces += [(k, k + 1, n + k + 1), (k, n + k + 1, n + k), (low, k + 1, k), (high, n + k, n + k + 1)]
    spec.add_mesh(name=name, uservert=np.ravel(vertices), userface=np.ravel(faces), usertexcoord=np.ravel(coords))


def _print(spec, product: Product) -> None:
    """The label materials and meshes of one product, made once however many packages of it there are."""
    half = half_sizes(product)
    for face, picture in labels.faces(product.code).items():
        name = f"label_{product.code}_{face}"
        _material(spec, name, picture)
        if face == "wrap":
            _sleeve(spec, name, half[0] + SKIN, labels.wrap_height(product))
        else:
            _plate(spec, name, half[0], half[1] if face == "top" else half[2])


def _skin(body, name: str, label: str, pos, quat=TOP) -> None:
    body.add_geom(name=name, type=MESH, meshname=label, material=label, pos=pos, quat=quat, contype=0, conaffinity=0, mass=0)


def _solid(spec, product: Product) -> None:
    """What a carton touches with: its eight corners as a convex mesh. MuJoCo's own box-on-box routine now and then
    reported a box at rest on a floor as sunk decimetres into it, which threw the box over; the convex routine
    that meshes go through does not."""
    half = half_sizes(product)
    corners = [[x * half[0], y * half[1], z * half[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    spec.add_mesh(name=f"solid_{product.code}", uservert=np.ravel(corners))


def _carton(body, name: str, product: Product) -> None:
    half = half_sizes(product)
    body.add_geom(name=name, type=MESH, meshname=f"solid_{product.code}", mass=product.kg, friction=CARTON_FRICTION, condim=4, group=HIDDEN)  # fmt: skip
    body.add_geom(name=f"{name}_board", type=BOX, size=half.tolist(), rgba=[*product.design.colour, 1.0], contype=0, conaffinity=0, mass=0)  # fmt: skip
    _skin(body, f"{name}_top", f"label_{product.code}_top", [0, 0, half[2]])
    for k, (side, quat) in enumerate(zip((1, -1), SIDES)):
        _skin(body, f"{name}_side{k}", f"label_{product.code}_side", [0, side * half[1], 0], quat)


def _round(body, name: str, product: Product) -> None:
    """A can or bottle: the body, a shoulder and the cap. The body and the cap are solid."""
    design = product.design
    radius, body_height, height = design.size[0] / 2, design.size[1], design.size[2]
    base, cap = -height / 2, design.cap_diameter / 2
    more = {"friction": ROUND_FRICTION, "condim": 6}
    body.add_geom(name=name, type=CYLINDER, pos=[0, 0, base + body_height / 2], size=[radius, body_height / 2, 0], rgba=[*design.colour, 1.0], mass=product.kg - 0.02, **more)  # fmt: skip
    neck = 0.35 * (height - body_height)
    body.add_geom(name=f"{name}_cap", type=CYLINDER, pos=[0, 0, base + body_height + neck + (height - body_height - neck) / 2], size=[cap, (height - body_height - neck) / 2, 0], rgba=[*design.accent, 1.0], mass=0.02, **more)  # fmt: skip
    shoulder = [radius - 0.004, neck / 2, 0] if design.shape == BOTTLE else [cap + 0.004, neck / 2, 0]
    shade = design.colour if design.shape == BOTTLE else (0.78, 0.79, 0.80)
    body.add_geom(name=f"{name}_shoulder", type=CYLINDER, pos=[0, 0, base + body_height + neck / 2], size=shoulder, rgba=[*shade, 1.0], contype=0, conaffinity=0, mass=0)  # fmt: skip
    if design.shape != BOTTLE:  # the rolled seam at the foot of a can
        body.add_geom(name=f"{name}_seam", type=CYLINDER, pos=[0, 0, base + 0.003], size=[radius + 0.0006, 0.003, 0], rgba=[0.78, 0.79, 0.80, 1.0], contype=0, conaffinity=0, mass=0)  # fmt: skip
    _skin(body, f"{name}_wrap", f"label_{product.code}_wrap", [0, 0, base + body_height / 2])


def add(spec, world, packages) -> None:
    """Put the packages into the model, each on a free joint named after it."""
    for code in sorted({package.code for package in packages}):
        _print(spec, PRODUCTS[code])
        if not PRODUCTS[code].round:
            _solid(spec, PRODUCTS[code])
    for package in packages:
        product = PRODUCTS[package.code]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ravel(package.rotation))
        lifted = [package.position[0], package.position[1], package.position[2] + 0.0005]
        body = world.add_body(name=package.name, pos=lifted, quat=quat.tolist())
        body.add_freejoint(name=f"{package.name}_joint")
        (_round if product.round else _carton)(body, package.name, product)
