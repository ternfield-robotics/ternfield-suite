"""pick: the MuJoCo model. A goods-to-person pick station of a parts distributor: the general interface's robot
(ternfield/general) on its pedestal, the stock tote on the end of a tote conveyor in front of it, the order carton
on the packing table on its right, and in the stream jobs the returns belt on its left."""

import math

import mujoco

from ternfield.cells import mill_scene as cnc
from ternfield.cells.stacking_scene import KRAFT, _box
from ternfield.general import cameras, model

from . import belt_scene, packages, scenery, transfer_scene
from . import layout as L

TOTE_BLUE = (0.13, 0.30, 0.58)
TOTE_FRICTION = (0.4, 0.005, 0.0001)  # polypropylene
BOARD_FRICTION = (0.5, 0.005, 0.0001)  # corrugated board
BOARD_INSIDE = (0.74, 0.60, 0.43)
SOLID = 0.15  # m of unseen solid under every floor and table top that a package can be dropped on
REST_MARGIN = 0.001  # m; see _solid
FLAP_ANGLE = math.radians(22.0)  # the carton's flaps hang outward by this much from straight down


def _solid(body, name: str, top, half, friction, margin: float = 0.0) -> None:
    """What a thing dropped on a floor or a table top lands on: an unseen block SOLID deep under the surface. A thin
    plate lets a package that falls on it pass half through and then holds it there.

    With a margin the block lies that much lower and its contacts begin that much above it, so a package rests at
    the same height. MuJoCo then finds the contacts of a box lying flat from the distance between the two, which
    holds still; found from their overlap they come and go, and the box rocks and slowly turns where it stands."""
    x, y, z = top
    block = _box(body, name, [x, y, z - margin - SOLID / 2], [*half, SOLID / 2], None, collide=True, friction=friction, group=packages.HIDDEN)
    block.margin = margin


def _walls(body, name: str, outer, wall: float, floor: float, rgba, friction) -> None:
    """An open-topped container on a body whose origin is under the middle of its footprint: floor and four walls."""
    hx, hy, height = outer[0] / 2, outer[1] / 2, outer[2]
    more = {"rgba": [*rgba, 1.0], "friction": friction, "collide": True}
    _box(body, f"{name}_floor_seen", [0, 0, floor / 2], [hx, hy, floor / 2], None, rgba=[*rgba, 1.0])
    _solid(body, f"{name}_floor", [0, 0, floor], [hx, hy], friction, REST_MARGIN)
    for side, sign in (("0", -1), ("1", 1)):
        _box(body, f"{name}_x{side}", [sign * (hx - wall / 2), 0, height / 2], [wall / 2, hy, height / 2], None, **more)
        _box(body, f"{name}_y{side}", [0, sign * (hy - wall / 2), height / 2], [hx - wall, wall / 2, height / 2], None, **more)


def _tote(world, tote):
    """A 600 x 400 mm Euro container: walls, the rim, grip openings in the short ends, ribs, and its licence plate."""
    body = world.add_body(name="tote", pos=[tote.x, tote.y, L.TOTE_STAND], euler=[0, 0, tote.yaw])
    hx, hy, height = L.TOTE_OUTER[0] / 2, L.TOTE_OUTER[1] / 2, L.TOTE_OUTER[2]
    _walls(body, "tote", L.TOTE_OUTER, L.TOTE_WALL - 0.006, L.TOTE_FLOOR, TOTE_BLUE, TOTE_FRICTION)
    dark, rim = [c * 0.8 for c in TOTE_BLUE], 0.012
    for side, sign in (("0", -1), ("1", 1)):  # the rim's hollow section is solid: the walls are thicker there
        more = {"rgba": [*TOTE_BLUE, 1.0], "friction": TOTE_FRICTION, "collide": True}
        _box(body, f"tote_rim_x{side}", [sign * (hx - L.TOTE_WALL / 2), 0, height - rim], [L.TOTE_WALL / 2, hy, rim], None, **more)
        _box(body, f"tote_rim_y{side}", [0, sign * (hy - L.TOTE_WALL / 2), height - rim], [hx, L.TOTE_WALL / 2, rim], None, **more)
        _box(body, f"tote_grip{side}", [0, sign * (hy + 0.0005), height - 0.060], [0.055, 0.001, 0.016], None, rgba=[0.03, 0.05, 0.09, 1.0])
        _box(body, f"tote_foot_x{side}", [sign * (hx + 0.001), 0, 0.012], [0.002, hy, 0.012], None, rgba=[*dark, 1.0])
        for k, y in enumerate((-0.2, -0.1, 0.1, 0.2)):
            _box(body, f"tote_rib_x{side}_{k}", [sign * (hx + 0.001), y, height / 2 - 0.01], [0.002, 0.004, height / 2 - 0.02], None, rgba=[*dark, 1.0])
        for k, x in enumerate((-0.12, 0.12)):
            _box(body, f"tote_rib_y{side}_{k}", [x, sign * (hy + 0.001), height / 2 - 0.01], [0.004, 0.002, height / 2 - 0.02], None, rgba=[*dark, 1.0])
    _box(body, "tote_plate", [-hx - 0.0015, 0.0, height / 2], [0.001, 0.055, 0.030], "white")
    for k, (y, half) in enumerate(((-0.040, 0.004), (-0.028, 0.002), (-0.018, 0.005), (-0.004, 0.002), (0.006, 0.004), (0.020, 0.002), (0.030, 0.006), (0.044, 0.002))):  # fmt: skip
        _box(body, f"tote_plate_bar{k}", [-hx - 0.0027, y, height / 2 + 0.006], [0.0003, half, 0.016], "black")
    return body


def _carton(world, carton, outer: tuple[float, float, float]) -> None:
    """An open shipping carton of single-wall board, its four flaps folded outward. The carton stands fixed on the
    table and the flaps are drawn but touch nothing. The flaps of a carton lower than they are long lie spread
    out with their edges on the table."""
    body = world.add_body(name="carton", pos=[carton.x, carton.y, L.TABLE_TOP], euler=[0, 0, carton.yaw])
    hx, hy, height = outer[0] / 2, outer[1] / 2, outer[2]
    _walls(body, "carton", outer, L.BOARD, L.BOARD, KRAFT, BOARD_FRICTION)
    _box(body, "carton_liner", [0, 0, L.BOARD + 0.0004], [hx - L.BOARD, hy - L.BOARD, 0.0004], None, rgba=[*BOARD_INSIDE, 1.0])
    flap = hy / 2
    angle = FLAP_ANGLE if 2 * flap * math.cos(FLAP_ANGLE) <= height else math.acos(height / (2 * flap))
    s, c = math.sin(angle), math.cos(angle)
    for side, sign in (("0", -1), ("1", 1)):
        _box(body, f"carton_flap_y{side}", [0, sign * (hy + s * flap), height - c * flap], [hx - 0.002, L.BOARD / 2, flap], None, euler=[sign * angle, 0, 0], rgba=[*BOARD_INSIDE, 1.0])
        _box(body, f"carton_flap_x{side}", [sign * (hx + s * flap), 0, height - c * flap], [L.BOARD / 2, hy - 0.002, flap], None, euler=[0, -sign * angle, 0], rgba=[*BOARD_INSIDE, 1.0])
        _box(body, f"carton_tape{side}", [sign * (hx + 0.0005), 0, 0.030], [0.0005, 0.024, 0.030], "tape")


def _table(world) -> None:
    """The packing table: a laminate top on a steel frame. The top is solid."""
    (cx, cy), (sx, sy), top = *L.TABLE, L.TABLE_TOP
    _box(world, "table_seen", [cx, cy, top - 0.015], [sx / 2, sy / 2, 0.015], "bench")
    _solid(world, "table", [cx, cy, top], [sx / 2, sy / 2], BOARD_FRICTION)
    _box(world, "table_edge", [cx, cy + sy / 2 + 0.001, top - 0.015], [sx / 2, 0.001, 0.015], "steel_dark")
    _box(world, "table_apron", [cx, cy, top - 0.07], [sx / 2 - 0.03, sy / 2 - 0.03, 0.04], "steel_dark")
    for k, (dx, dy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _box(world, f"table_leg{k}", [cx + dx * (sx / 2 - 0.05), cy + dy * (sy / 2 - 0.05), (top - 0.03) / 2], [0.025, 0.025, (top - 0.03) / 2], "steel_dark")
    _box(world, "table_shelf", [cx, cy, 0.20], [sx / 2 - 0.05, sy / 2 - 0.05, 0.01], "steel_dark")


def build_model(scene, perturbation) -> mujoco.MjModel:
    station = scene.extra
    spec = model.robot_spec()
    spec.option.timestep = cnc.TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 4
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 2
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.28, 0.28, 0.28]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 60
    spec.stat.extent = 3.0
    spec.stat.center = [0.5, 0, 1.0]
    cnc._cnc_materials(spec)
    spec.body(model.BASE).pos = list(L.BASE)
    world = spec.worldbody
    world.add_light(pos=[-1.5, 1.0, 6.0], dir=[0.25, -0.15, -1], diffuse=[0.60, 0.60, 0.58], specular=[0.2, 0.2, 0.2], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_light(pos=[0.5, -0.3, 2.4], dir=[0.0, 0.0, -1], diffuse=[0.30, 0.30, 0.30], specular=[0, 0, 0], castshadow=False, cutoff=70, type=mujoco.mjtLightType.mjLIGHT_SPOT)
    cnc._room(world)
    cnc._pedestal(world)
    for key in list(spec.keys):  # the arm's keyframe does not fit a scene with more joints
        spec.delete(key)
    leaves = station.dwell_s is not None  # the dwell jobs: the tote is carried off to the left
    scenery.build(world, with_belt=station.belt is not None, line_open_from=transfer_scene.LINE_OPEN_FROM if leaves else None)
    _table(world)
    tote = _tote(world, station.tote)
    if leaves:
        transfer_scene.mount(spec, tote, station.tote.yaw)
        transfer_scene.build(world)
    _carton(world, station.carton, station.carton_outer)
    if station.belt is not None:
        belt_scene.build(spec, world)
    packages.add(spec, world, station.packages)
    for camera in L.CAMERAS:
        cameras.add_fixed(spec, camera, L.BASE)
    return spec.compile()
