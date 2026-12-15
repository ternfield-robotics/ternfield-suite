"""fridge: the MuJoCo model. The two-arm robot of the general interface at the world's origin, the cooler with its
self-closing glass door, the shelves with their label rails, the stock, the cart with the crate, and the shop.
Everything is boxes and cylinders in real sizes (layout.py); the door's spring and damper are the hinge joint's, the
gasket is in cell.py."""

import math

import mujoco

from ternfield.families.pick.packages import HIDDEN, _material, _plate
from ternfield.general import cameras, dual_model

from . import glass, prints, stock, store, views
from . import layout as L

BOX, CYLINDER, PLANE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_PLANE
TIMESTEP = 0.002
SHELF_FRICTION = (0.2, 0.005, 0.0001)  # coated wire; a unit's own friction is higher and counts
REST_MARGIN = 0.001  # m: contacts with a shelf or the crate's floor begin this far above it, so units stand still
CASE, TRIM, INSIDE, WIRE = [0.10, 0.10, 0.11, 1], [0.60, 0.61, 0.63, 1], [0.93, 0.94, 0.95, 1], [0.82, 0.83, 0.85, 1]
CRATE_BLUE, CART_STEEL = [0.10, 0.28, 0.55, 1], [0.70, 0.71, 0.73, 1]
DOOR = "door"
DOOR_JOINT = "door_hinge"


def _box(body, name, low, high, rgba, collide=True, **more):
    """A box by two opposite corners."""
    pos = [(a + b) / 2 for a, b in zip(low, high)]
    half = [abs(b - a) / 2 for a, b in zip(low, high)]
    hit = {} if collide else {"contype": 0, "conaffinity": 0}
    return body.add_geom(name=name, type=BOX, pos=pos, size=half, rgba=rgba, **hit, **more)


def _quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _cabinet(spec, world, at: L.Frame, labels) -> None:
    body = world.add_body(name="cabinet", pos=[at.x, at.y, 0.0], quat=_quat(at.yaw))
    w, d, h = L.WIDTH, L.DEPTH, L.HEIGHT
    _box(body, "plinth", [0, 0, 0.03], [d, w, L.PLINTH], CASE)
    _box(body, "grille", [-0.004, 0.04, 0.07], [0, w - 0.04, L.PLINTH - 0.04], [0.03, 0.03, 0.03, 1], collide=False)
    for k, (x, y) in enumerate(((0.05, 0.05), (0.05, w - 0.05), (d - 0.05, 0.05), (d - 0.05, w - 0.05))):
        body.add_geom(name=f"foot{k}", type=CYLINDER, pos=[x, y, 0.015], size=[0.025, 0.015, 0], rgba=TRIM)
    _box(body, "wall_hinge", [0, 0, L.PLINTH], [d, L.WALL, h], CASE)
    _box(body, "wall_handle", [0, w - L.WALL, L.PLINTH], [d, w, h], CASE)
    _box(body, "wall_back", [d - L.BACK_WALL, L.WALL, L.PLINTH], [d, w - L.WALL, h], CASE)
    _box(body, "roof", [0, L.WALL, h - L.TOP_RAIL], [d - L.BACK_WALL, w - L.WALL, h], CASE)
    for name, low, high in (
        ("lining_hinge", [0.002, L.WALL, L.PLINTH], [L.INNER_DEPTH, L.WALL + 0.002, h - L.TOP_RAIL]),
        ("lining_handle", [0.002, w - L.WALL - 0.002, L.PLINTH], [L.INNER_DEPTH, w - L.WALL, h - L.TOP_RAIL]),
        ("lining_back", [L.INNER_DEPTH - 0.002, L.WALL, L.PLINTH], [L.INNER_DEPTH, w - L.WALL, h - L.TOP_RAIL]),
        ("lamp", [0.004, L.WALL + 0.02, h - L.TOP_RAIL - 0.012], [0.03, w - L.WALL - 0.02, h - L.TOP_RAIL]),
    ):
        _box(body, name, low, high, INSIDE, collide=False)
    for shelf, z in enumerate(L.SHELF_Z):
        _shelf(spec, body, shelf, z, labels[shelf])
    _door(body)


def _shelf(spec, body, shelf: int, z: float, names) -> None:
    front, back = L.SHELF_X
    y0, y1 = L.INNER_Y
    _box(body, f"shelf{shelf}", [front, y0, z - L.SHELF_THICK], [back, y1, z], WIRE, collide=False)
    solid = _box(
        body, f"shelf{shelf}_solid", [front, y0, z - L.SHELF_THICK - REST_MARGIN], [back, y1, z - REST_MARGIN], None,
        friction=SHELF_FRICTION, group=HIDDEN,
    )  # fmt: skip
    solid.margin = REST_MARGIN
    for k in range(13):  # the wires that run from front to back, seen but not felt
        y = y0 + (k + 0.5) * (y1 - y0) / 13
        _box(body, f"shelf{shelf}_wire{k}", [front, y - 0.002, z], [back, y + 0.002, z + 0.0015], TRIM, collide=False)
    _box(body, f"shelf{shelf}_lip", [front, y0, z], [front + 0.004, y1, z + L.FRONT_LIP], TRIM, friction=SHELF_FRICTION)
    for lane in range(1, L.LANES):
        y = y0 + lane * L.LANE_WIDTH
        low, high = [front, y - L.DIVIDER[0] / 2, z], [back, y + L.DIVIDER[0] / 2, z + L.DIVIDER[1]]
        _box(body, f"shelf{shelf}_divider{lane}", low, high, TRIM, friction=SHELF_FRICTION)
    top = z + L.FRONT_LIP
    _box(body, f"shelf{shelf}_rail", [front - L.RAIL[0], y0, top - L.RAIL[1]], [front, y1, top], [0.20, 0.20, 0.22, 1])
    for lane, name in enumerate(names):
        key = f"label_{shelf}_{lane}"
        _material(spec, key, prints.shelf_label(name, L.LABEL[0] * 1000, L.LABEL[1] * 1000))
        _plate(spec, key, L.LABEL[0] / 2, L.LABEL[1] / 2)
        # The plate's picture faces its +z with the picture's top along +y: turned to face the front, top up.
        body.add_geom(
            name=key, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=key, material=key, quat=[0.5, 0.5, -0.5, -0.5],
            pos=[front - L.RAIL[0], L.lane_y(lane), top - L.RAIL[1] / 2], contype=0, conaffinity=0, mass=0,
        )  # fmt: skip


def _door(cabinet) -> None:
    """The door: a frame with a glass pane, one solid slab to touch, and the bar handle on two posts. The hinge's
    spring pulls it shut from every angle, harder the further it is open, and a damper slows it."""
    z0, z1 = L.DOOR_Z
    door = cabinet.add_body(name=DOOR, pos=[L.HINGE[0], L.HINGE[1], 0.0])
    low_torque, high_torque = L.CLOSING_TORQUE
    stiffness = (high_torque - low_torque) / (math.pi / 2)
    door.add_joint(
        name=DOOR_JOINT, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[0, L.DOOR_STOP], stiffness=stiffness,
        springref=-low_torque / stiffness, damping=L.DOOR_DAMPING, armature=0.02,
    )  # fmt: skip
    t, w, f = L.DOOR_THICK / 2, L.DOOR_WIDTH, L.DOOR_FRAME
    _box(door, "door_solid", [-t, 0, z0], [t, w, z1], None, mass=L.DOOR_KG, group=HIDDEN)
    for name, low, high in (
        ("door_frame_hinge", [-t, 0, z0], [t, f, z1]),
        ("door_frame_handle", [-t, w - f, z0], [t, w, z1]),
        ("door_frame_bottom", [-t, f, z0], [t, w - f, z0 + f]),
        ("door_frame_top", [-t, f, z1 - f], [t, w - f, z1]),
    ):
        _box(door, name, low, high, CASE, collide=False, mass=0)
    glass.pane(door, "door_glass", [-0.008, f, z0 + f], [0.008, w - f, z1 - f], mass=0)
    x = -t - L.HANDLE_OUT
    door.add_geom(
        name="handle", type=CYLINDER, pos=[x, L.HANDLE_Y, sum(L.HANDLE_Z) / 2],
        size=[L.HANDLE_RADIUS, (L.HANDLE_Z[1] - L.HANDLE_Z[0]) / 2, 0], rgba=TRIM, mass=0.6,
        friction=[0.6, 0.005, 0.0001],
    )  # fmt: skip
    for k, z in enumerate((L.HANDLE_Z[0] + 0.03, L.HANDLE_Z[1] - 0.03)):
        _box(
            door,
            f"handle_post{k}",
            [x, L.HANDLE_Y - 0.008, z - 0.008],
            [-t, L.HANDLE_Y + 0.008, z + 0.008],
            TRIM,
            mass=0.05,
        )


def _cart(world, at: L.Frame) -> None:
    """A two-shelf steel cart, and on it the crate: four rows, open to the low front wall."""
    length, width, top = L.CART_TOP
    cart = world.add_body(name="cart", pos=[at.x, at.y, 0.0], quat=_quat(at.yaw))
    _box(cart, "cart_top", [-length / 2, -width / 2, top - 0.02], [length / 2, width / 2, top], CART_STEEL)
    _box(cart, "cart_shelf", [-length / 2, -width / 2, 0.20], [length / 2, width / 2, 0.22], CART_STEEL)
    for k, (x, y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        px, py = x * (length / 2 - 0.02), y * (width / 2 - 0.02)
        _box(cart, f"cart_leg{k}", [px - 0.015, py - 0.015, 0.09], [px + 0.015, py + 0.015, top - 0.02], CART_STEEL)
        cart.add_geom(
            type=CYLINDER,
            pos=[px, py, 0.045],
            size=[0.045, 0.012, 0],
            quat=[0.7071, 0.7071, 0, 0],
            rgba=[0.1, 0.1, 0.1, 1],
        )
    cl, cw = L.CRATE
    wall, high = L.CRATE_WALL
    z = top
    floor = _box(
        cart, "crate_floor", [-cl / 2, -cw / 2, z - REST_MARGIN],
        [cl / 2, cw / 2, z + L.CRATE_FLOOR - REST_MARGIN], None,
        friction=SHELF_FRICTION, group=HIDDEN,
    )  # fmt: skip
    floor.margin = REST_MARGIN
    _box(
        cart, "crate_floor_seen", [-cl / 2, -cw / 2, z], [cl / 2, cw / 2, z + L.CRATE_FLOOR], CRATE_BLUE, collide=False
    )
    _box(cart, "crate_back", [-cl / 2, cw / 2 - wall, z], [cl / 2, cw / 2, z + high], CRATE_BLUE)
    _box(cart, "crate_front", [-cl / 2, -cw / 2, z], [cl / 2, -cw / 2 + wall, z + L.CRATE_FRONT], CRATE_BLUE)
    for k, x in enumerate((-cl / 2, cl / 2 - wall)):
        _box(cart, f"crate_side{k}", [x, -cw / 2, z], [x + wall, cw / 2, z + high], CRATE_BLUE)
    for row in range(1, L.ROWS):
        x = -cl / 2 + wall + row * L.ROW_WIDTH
        _box(cart, f"crate_divider{row}", [x - 0.002, -cw / 2, z], [x + 0.002, cw / 2, z + L.CRATE_FRONT], CRATE_BLUE)


def _room(spec, world, at: L.Frame) -> None:
    """The shop: a tiled floor and four walls, square to the cooler, which stands against one of them, and what
    store.py puts between them."""
    floor = spec.add_texture(
        name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        mark=mujoco.mjtMark.mjMARK_EDGE, width=256, height=256,
        rgb1=[0.78, 0.77, 0.74], markrgb=[0.62, 0.61, 0.59],
    )  # fmt: skip
    tiles = spec.add_material(name="tiles", texrepeat=[20, 20], specular=0.1, reflectance=0.04)
    tiles.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = floor.name
    room = world.add_body(name="room", pos=[at.x, at.y, 0.0], quat=_quat(at.yaw))
    room.add_geom(name="floor", type=PLANE, size=[6, 6, 0.1], material="tiles")
    back, side, end, aisle, height = L.DEPTH + L.WALL_GAP, L.SIDE_WALL, -L.END_WALL, -L.AISLE_WALL, L.CEILING
    wall = [0.90, 0.89, 0.85, 1]
    _box(room, "room_wall_back", [back, end, 0], [back + 0.1, side, height], wall)
    _box(room, "room_wall_front", [aisle - 0.1, end, 0], [aisle, side, height], wall)
    _box(room, "room_wall_side", [aisle, side, 0], [back, side + 0.1, height], wall)
    _box(room, "room_wall_other", [aisle, end - 0.1, 0], [back, end, height], wall)
    _box(room, "skirting_back", [back - 0.012, end, 0], [back, side, 0.10], [0.35, 0.35, 0.37, 1], collide=False)
    store.dress(spec, room)


def build_model(scene, perturbation) -> mujoco.MjModel:
    place = scene.extra
    spec = dual_model.robot_spec()
    spec.option.timestep = TIMESTEP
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
    glass.material(spec)
    world = spec.worldbody
    world.add_light(
        pos=[-1.0, 0.5, 2.6],
        dir=[0.3, -0.1, -1],
        diffuse=[0.60, 0.60, 0.58],
        specular=[0.2, 0.2, 0.2],
        castshadow=False,  # as under a ceiling of light panels; a shadow lamp also lit only a patch round the robot
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
        pos=[0.3, 0.6, 2.5],
        dir=[0.2, 0.0, -1],
        diffuse=[0.30, 0.30, 0.30],
        specular=[0, 0, 0],
        castshadow=False,
        cutoff=70,
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
    )
    _room(spec, world, place.cabinet)
    _cabinet(spec, world, place.cabinet, place.labels)
    _cart(world, place.cart)
    stock.prepare(spec, [unit.product for unit in place.units])
    for unit in place.units:
        stock.add(world, unit.name, unit.product, unit.position, unit.yaw)
    for camera in views.FIXED:
        cameras.add_fixed(spec, camera, (0.0, 0.0, 0.0))
    return spec.compile()
