"""lab: meshes the model is drawn with, made from numbers: solids lofted through loops of points (a holder's
shell, the housing's top with the round opening of the bowl), a disc and an arc of a sleeve that carry a picture.
They touch nothing: what things collide with is built from boxes, capsules and cylinders in scene.py."""

import math

import mujoco
import numpy as np

from ternfield.families.pick.packages import _material, _plate, _skin

SEGMENTS = 48


def circle(radius: float, z: float, centre=(0.0, 0.0), segments: int = SEGMENTS) -> list[tuple[float, float, float]]:
    return [
        (centre[0] + radius * math.cos(2 * math.pi * k / segments), centre[1] + radius * math.sin(2 * math.pi * k / segments), z)
        for k in range(segments)
    ]  # fmt: skip


def rectangle(x0: float, x1: float, y0: float, y1: float, z: float, centre, segments: int = SEGMENTS):
    """Points on a rectangle's outline, one on each ray of `circle` about `centre`, the corners moved onto."""
    points = []
    for k in range(segments):
        angle = 2 * math.pi * k / segments
        c, s = math.cos(angle), math.sin(angle)
        reach = min(
            ((x1 if c > 0 else x0) - centre[0]) / c if abs(c) > 1e-9 else math.inf,
            ((y1 if s > 0 else y0) - centre[1]) / s if abs(s) > 1e-9 else math.inf,
        )
        points.append([centre[0] + reach * c, centre[1] + reach * s, z])
    for corner in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):  # the nearest ray's point becomes the corner
        nearest = min(range(segments), key=lambda k: math.dist(points[k][:2], corner))
        points[nearest][:2] = corner
    return [tuple(point) for point in points]


def loft(spec, name: str, loops) -> None:
    """A closed solid through `loops` (each the same number of points, going the same way round), the last joined
    to the first. Every band between two loops has corners of its own, so the edges between bands stay sharp."""
    vertices, faces = [], []
    count = len(loops[0])
    for a, b in zip(loops, [*loops[1:], loops[0]]):
        first = len(vertices)
        vertices += [*a, *b]
        for k in range(count):
            k1 = (k + 1) % count
            faces += [(first + k, first + k1, first + count + k1), (first + k, first + count + k1, first + count + k)]
    mesh = spec.add_mesh(name=name, uservert=np.ravel(vertices), userface=np.ravel(faces))
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL


def shell(spec, name: str, inner: float, outer: float, height: float, segments: int = 32) -> None:
    """An open tube standing on z = 0."""
    loops = [circle(outer, height, segments=segments), circle(inner, height, segments=segments)]
    loops += [circle(inner, 0.0, segments=segments), circle(outer, 0.0, segments=segments)]
    loft(spec, name, loops)


def disc(spec, name: str, radius: float, thick: float = 0.0004, segments: int = SEGMENTS) -> None:
    """A thin disc with a picture on its upper face, the picture's top along +y."""
    vertices, coords, faces = [(0.0, 0.0, thick), (0.0, 0.0, 0.0)], [(0.5, 0.5), (0.5, 0.5)], []
    for k in range(segments):
        c, s = math.cos(2 * math.pi * k / segments), math.sin(2 * math.pi * k / segments)
        vertices += [(radius * c, radius * s, thick), (radius * c, radius * s, 0.0)]
        coords += [((1 + c) / 2, (1 - s) / 2)] * 2
    for k in range(segments):
        a, b = 2 + 2 * k, 2 + 2 * ((k + 1) % segments)
        faces += [(0, a, b), (1, b + 1, a + 1), (a, a + 1, b + 1), (a, b + 1, b)]
    spec.add_mesh(name=name, uservert=np.ravel(vertices), userface=np.ravel(faces), usertexcoord=np.ravel(coords))


def sleeve_arc(spec, name: str, radius: float, height: float, arc: float, segments: int = 24) -> None:
    """A label stuck part of the way round a tube: an arc of a thin sleeve about z, middle at z = 0, with the
    picture once along it, reading left to right from outside."""
    thick = 0.0002
    vertices, coords, faces = [], [], []
    for k in range(segments + 1):
        angle = -arc / 2 + arc * k / segments
        c, s = math.cos(angle), math.sin(angle)
        for r in (radius, radius - thick):
            for z, v in ((-height / 2, 1.0), (height / 2, 0.0)):
                vertices.append((r * c, r * s, z))
                coords.append((k / segments, v))
    for k in range(segments):
        a, b = 4 * k, 4 * (k + 1)  # per column: outer low, outer high, inner low, inner high
        faces += [(a, b, b + 1), (a, b + 1, a + 1), (a + 2, b + 3, b + 2), (a + 2, a + 3, b + 3)]
        faces += [(a + 1, b + 1, b + 3), (a + 1, b + 3, a + 3), (a, b + 2, b), (a, a + 2, b + 2)]
    last = 4 * segments
    faces += [(0, 1, 3), (0, 3, 2), (last, last + 3, last + 1), (last, last + 2, last + 3)]
    mesh = spec.add_mesh(
        name=name, uservert=np.ravel(vertices), userface=np.ravel(faces), usertexcoord=np.ravel(coords)
    )
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL


def sticker(spec, body, name: str, picture, half, pos, quat) -> None:
    """A printed plate or sticker of `half` sizes on `body`: the picture's top along the plate's +y."""
    _material(spec, name, picture)
    _plate(spec, name, *half)
    _skin(body, name, name, pos, quat)
