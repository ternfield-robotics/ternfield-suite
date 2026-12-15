"""fridge: the shop around the cooler, from task version 2 on: the drinks wall of a convenience store. The cooler is
the last of a row of four along the back wall; the others stand on its hinge side, stocked, their doors shut. A run
of wall shelving with drinks stands along the side wall beyond the cart and another across the aisle behind the
robot, under a tiled ceiling with light panels. Everything here is fixed. The coolers can be touched (the nearest
is within the arms' reach); the shelving is out of reach of both arms and touches nothing. Sizes are real ones:
the coolers are the cooler's own, the shelving is 1 m bays, 0.47 m deep at the base and 0.37 m at the shelves."""

import math

import mujoco

from ternfield.families.pick.packages import HIDDEN, SKIN, _material, _plate, _skin, _sleeve

from . import glass, prints, stock
from . import layout as L
from .catalogue import BOTTLE, CAN, CARTON, KINDS, NECK, PRODUCTS, of_kind

BOX, CYLINDER = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
CASE, TRIM, INSIDE, WIRE = [0.10, 0.10, 0.11, 1], [0.60, 0.61, 0.63, 1], [0.93, 0.94, 0.95, 1], [0.82, 0.83, 0.85, 1]
STEEL, STRIP = [0.86, 0.86, 0.84, 1], [0.97, 0.97, 0.95, 1]
PANEL = [1.0, 1.0, 0.97, 1]
FRONT = (0.5, 0.5, -0.5, -0.5)  # a plate's picture turned to face -x, its top up
TO_FRONT = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]  # a round unit's print turned to face -x
KIND_OF_SHELF = (CARTON, BOTTLE, CAN, BOTTLE)  # in a neighbouring cooler, the lowest shelf first
FACED = 3  # units in a neighbouring cooler's lane, from the front
BAY, BASE_DEPTH, SHELF_DEPTH, KICK = 1.0, 0.47, 0.37, 0.15
SHELF_LEVELS = (0.18, 0.55, 0.90, 1.25, 1.58)  # upper faces of the base deck and the shelves above the floor
SHELVING_HEIGHT = 1.95
FACING = 0.085  # m from one unit to the next along a shelf
STRIP_HEIGHT = 0.05  # the ticket strip on a shelf's front edge
PRODUCT_NAMES = tuple(PRODUCTS)
COARSE = 4  # the shop's pictures have this many of the cooler's dots to one of theirs, each way


def _box(body, name, low, high, rgba, collide=False):
    pos = [(a + b) / 2 for a, b in zip(low, high)]
    half = [abs(b - a) / 2 for a, b in zip(low, high)]
    hit = {} if collide else {"contype": 0, "conaffinity": 0}
    return body.add_geom(name=name, type=BOX, pos=pos, size=half, rgba=rgba, **hit)


def _quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _unit(body, name: str, product_name: str, foot) -> None:
    """One unit as it looks, standing at `foot` with its print towards -x; it touches nothing."""
    product = PRODUCTS[product_name]
    kind, key = KINDS[product.kind], stock._key(product_name)
    seen = {"contype": 0, "conaffinity": 0}
    if kind.name == CARTON:
        half = [kind.width / 2, kind.width / 2, kind.height / 2]
        centre = [foot[0], foot[1], foot[2] + half[2]]
        body.add_geom(name=name, type=BOX, pos=centre, size=half, rgba=[*product.colour, 1.0], **seen)
        _skin(body, f"{name}_print", f"shop_print_{key}", [centre[0] - half[0], centre[1], centre[2]], FRONT)
        return
    radius, high = kind.width / 2, kind.body_height
    middle = [foot[0], foot[1], foot[2] + high / 2]
    body.add_geom(name=name, type=CYLINDER, pos=middle, size=[radius, high / 2, 0], rgba=[*product.colour, 1.0], **seen)
    _skin(body, f"{name}_print", f"shop_print_{key}", middle, TO_FRONT)
    if kind.name == BOTTLE:
        rest = kind.height - high
        body.add_geom(
            name=f"{name}_neck", type=CYLINDER, pos=[foot[0], foot[1], foot[2] + high + rest / 2],
            size=[NECK / 2, rest / 2, 0], rgba=[*product.accent, 1.0], **seen,
        )  # fmt: skip


def _label(spec, body, name: str, product_name: str, pos) -> None:
    key = f"shop_label_{stock._key(product_name)}"
    body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=key, material=key, quat=FRONT, pos=pos,
        contype=0, conaffinity=0,
    )  # fmt: skip


def prepare(spec) -> None:
    """The shelf label and the print of every product, each made once, for the neighbouring coolers and the
    shelving. They are the cooler's own pictures at a quarter of the detail: no camera comes near them."""
    for name in PRODUCT_NAMES:
        kind, key = KINDS[PRODUCTS[name].kind], stock._key(name)
        label = prints.shelf_label(name, L.LABEL[0] * 1000, L.LABEL[1] * 1000)
        _material(spec, f"shop_label_{key}", label.reduce(COARSE))
        _plate(spec, f"shop_label_{key}", L.LABEL[0] / 2, L.LABEL[1] / 2)
        if kind.name == CARTON:
            picture = prints.unit_print(name, kind.width * 1000, kind.height * 1000, 1)
            _plate(spec, f"shop_print_{key}", kind.width / 2, kind.height / 2)
        else:
            height = stock.WRAP_SHARE * kind.body_height
            picture = prints.unit_print(name, math.pi * kind.width * 1000, height * 1000, 2)
            _sleeve(spec, f"shop_print_{key}", kind.width / 2 + SKIN, height)
        _material(spec, f"shop_print_{key}", picture.reduce(COARSE))


def _cooler(spec, room, number: int) -> None:
    """A cooler like the job's own, `number` places along the row from it, with its door shut. Its case, door and
    handle are solid; what is behind the glass is only seen."""
    name = f"cooler{number}"
    body = room.add_body(name=name, pos=[0.0, -number * (L.WIDTH + L.ROW_GAP), 0.0])
    w, d, h, t = L.WIDTH, L.DEPTH, L.HEIGHT, L.DOOR_THICK
    _box(body, f"{name}_plinth", [0, 0, 0], [d, w, L.PLINTH], CASE, collide=True)
    _box(body, f"{name}_grille", [-0.004, 0.04, 0.07], [0, w - 0.04, L.PLINTH - 0.04], [0.03, 0.03, 0.03, 1])
    _box(body, f"{name}_wall_hinge", [0, 0, L.PLINTH], [d, L.WALL, h], CASE, collide=True)
    _box(body, f"{name}_wall_handle", [0, w - L.WALL, L.PLINTH], [d, w, h], CASE, collide=True)
    _box(body, f"{name}_wall_back", [d - L.BACK_WALL, L.WALL, L.PLINTH], [d, w - L.WALL, h], CASE, collide=True)
    _box(body, f"{name}_roof", [0, L.WALL, h - L.TOP_RAIL], [d - L.BACK_WALL, w - L.WALL, h], CASE, collide=True)
    top = h - L.TOP_RAIL
    for part, low, high in (
        ("hinge", [0.002, L.WALL, L.PLINTH], [L.INNER_DEPTH, L.WALL + 0.002, top]),
        ("handle", [0.002, w - L.WALL - 0.002, L.PLINTH], [L.INNER_DEPTH, w - L.WALL, top]),
        ("back", [L.INNER_DEPTH - 0.002, L.WALL, L.PLINTH], [L.INNER_DEPTH, w - L.WALL, top]),
        ("lamp", [0.004, L.WALL + 0.02, top - 0.012], [0.03, w - L.WALL - 0.02, top]),
    ):
        _box(body, f"{name}_lining_{part}", low, high, INSIDE)
    z0, z1 = L.DOOR_Z
    f, dw = L.DOOR_FRAME, L.DOOR_WIDTH
    _box(body, f"{name}_door", [-t, 0, z0], [0, dw, z1], None, collide=True).group = HIDDEN
    for part, low, high in (
        ("hinge", [-t, 0, z0], [0, f, z1]),
        ("handle", [-t, dw - f, z0], [0, dw, z1]),
        ("bottom", [-t, f, z0], [0, dw - f, z0 + f]),
        ("top", [-t, f, z1 - f], [0, dw - f, z1]),
    ):
        _box(body, f"{name}_door_frame_{part}", low, high, CASE)
    glass.pane(body, f"{name}_glass", [-t / 2 - 0.008, f, z0 + f], [-t / 2 + 0.008, dw - f, z1 - f])
    x = -t - L.HANDLE_OUT
    body.add_geom(
        name=f"{name}_bar", type=CYLINDER, pos=[x, L.HANDLE_Y, sum(L.HANDLE_Z) / 2],
        size=[L.HANDLE_RADIUS, (L.HANDLE_Z[1] - L.HANDLE_Z[0]) / 2, 0], rgba=TRIM,
    )  # fmt: skip
    for k, z in enumerate((L.HANDLE_Z[0] + 0.03, L.HANDLE_Z[1] - 0.03)):
        low, high = [x, L.HANDLE_Y - 0.008, z - 0.008], [-t, L.HANDLE_Y + 0.008, z + 0.008]
        _box(body, f"{name}_post{k}", low, high, TRIM, collide=True)
    front, back = L.SHELF_X
    for shelf, z in enumerate(L.SHELF_Z):
        _box(body, f"{name}_shelf{shelf}", [front, L.INNER_Y[0], z - L.SHELF_THICK], [back, L.INNER_Y[1], z], WIRE)
        top = z + L.FRONT_LIP
        rail = [front - L.RAIL[0], L.INNER_Y[0], top - L.RAIL[1]]
        _box(body, f"{name}_rail{shelf}", rail, [front, L.INNER_Y[1], top], [0.20, 0.20, 0.22, 1])
        products = of_kind(KIND_OF_SHELF[shelf])
        for lane in range(L.LANES):
            product = products[(lane + number) % len(products)]
            y = L.lane_y(lane)
            _label(spec, body, f"{name}_label_{shelf}_{lane}", product, [rail[0], y, top - L.RAIL[1] / 2])
            pitch = KINDS[PRODUCTS[product].kind].width + 0.004
            for k in range(FACED):
                _unit(body, f"{name}_unit_{shelf}_{lane}_{k}", product, [front + 0.045 + k * pitch, y, z])


def _shelving(spec, room, name: str, corner, yaw: float, bays: int, first: int) -> None:
    """A run of wall shelving of `bays` bays. In its own frame, as in the cooler's: x from the base's front edge
    into the wall, y along the run. Each bay's shelf holds two products, faced to the front edge."""
    body = room.add_body(name=name, pos=[corner[0], corner[1], 0.0], quat=_quat(yaw))
    length, back = bays * BAY, BASE_DEPTH
    _box(body, f"{name}_back", [back - 0.02, 0, KICK], [back, length, SHELVING_HEIGHT], STEEL)
    _box(body, f"{name}_kick", [0.03, 0, 0], [back, length, KICK], [0.35, 0.35, 0.37, 1])
    for k in range(bays + 1):
        low, high = [back - 0.06, k * BAY - 0.015, 0], [back, k * BAY + 0.015, SHELVING_HEIGHT]
        _box(body, f"{name}_upright{k}", low, high, TRIM)
    for level, z in enumerate(SHELF_LEVELS):
        front = 0.0 if level == 0 else BASE_DEPTH - SHELF_DEPTH
        _box(body, f"{name}_shelf{level}", [front, 0, z - 0.03], [back - 0.02, length, z], STEEL)
        _box(body, f"{name}_strip{level}", [front - 0.002, 0, z - STRIP_HEIGHT], [front, length, z], STRIP)
        for half in range(2 * bays):
            product = PRODUCT_NAMES[(first + 5 * level + 2 * half + half // 2) % len(PRODUCT_NAMES)]
            y0 = half * BAY / 2
            on_strip = [front - 0.002, y0 + BAY / 4, z - STRIP_HEIGHT / 2]
            _label(spec, body, f"{name}_label_{level}_{half}", product, on_strip)
            for k in range(int((BAY / 2 - 0.04) // FACING)):
                _unit(body, f"{name}_unit_{level}_{half}_{k}", product, [front + 0.05, y0 + 0.065 + k * FACING, z])


def _ceiling(spec, room, x: tuple[float, float], y: tuple[float, float], z: float) -> None:
    """A lay-in ceiling of 0.6 m tiles with a light panel in every third tile of every second row."""
    grid = spec.add_texture(
        name="ceiling_tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        mark=mujoco.mjtMark.mjMARK_EDGE, width=128, height=128, rgb1=[0.90, 0.90, 0.88], markrgb=[0.70, 0.70, 0.69],
    )  # fmt: skip
    tiles = spec.add_material(name="ceiling_tiles", texrepeat=[(x[1] - x[0]) / 0.6, (y[1] - y[0]) / 0.6])
    tiles.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = grid.name
    spec.add_material(name="light_panel", rgba=PANEL, emission=1.0)
    room.add_geom(
        name="ceiling", type=BOX, pos=[sum(x) / 2, sum(y) / 2, z + 0.01],
        size=[(x[1] - x[0]) / 2, (y[1] - y[0]) / 2, 0.01], material="ceiling_tiles", contype=0, conaffinity=0,
    )  # fmt: skip
    k = 0
    px = x[0] + 0.9
    while px < x[1] - 0.3:
        py = y[0] + 0.9
        while py < y[1] - 0.3:
            room.add_geom(
                name=f"light_panel{k}", type=BOX, pos=[px, py, z - 0.002], size=[0.29, 0.29, 0.004],
                material="light_panel", contype=0, conaffinity=0,
            )  # fmt: skip
            k += 1
            py += 1.8
        px += 1.2


def dress(spec, room) -> None:
    """Everything of the shop but the floor and the walls, into the room's frame (the cooler's)."""
    prepare(spec)
    for number in range(1, L.ROW_COOLERS + 1):
        _cooler(spec, room, number)
    side_bays = int((L.AISLE_WALL + L.DEPTH + L.WALL_GAP) // BAY)
    front = L.SIDE_WALL - BASE_DEPTH  # of the side wall's shelving; the run across the aisle ends against it
    _shelving(spec, room, "side_shelving", [L.DEPTH + L.WALL_GAP, front], math.pi / 2, side_bays, 0)
    aisle_bays = int((front + L.END_WALL) // BAY)
    _shelving(spec, room, "aisle_shelving", [-L.AISLE_WALL + BASE_DEPTH, front], math.pi, aisle_bays, 7)
    _ceiling(spec, room, (-L.AISLE_WALL, L.DEPTH + L.WALL_GAP), (-L.END_WALL, L.SIDE_WALL), L.CEILING)
