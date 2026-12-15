"""Stacking cell: the MuJoCo model of the cell. UR10e (MuJoCo Menagerie) on a pedestal with an area vacuum gripper,
GMA pallet, roller conveyor, staging table, the cases of the order, and the surroundings the cameras see."""

import math

import mujoco
import numpy as np

from ternfield.fetch_assets import menagerie

from . import stacking_layout as L

TIMESTEP = 0.002
CASE_FRICTION = (0.5, 0.01, 0.0005)  # corrugated board on board and on wood
PAD_FRICTION = (0.9, 0.01, 0.0005)
PARK_ORIGIN = (-9.0, -6.0, -2.0)  # cases that have not been released wait here, below the floor
PARK_PITCH = 0.7
WELD_SOLREF = (0.004, 1.0)

BOX, CYLINDER, PLANE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_PLANE
CAMERAS = ("cell", "pallet_top", "wrist")
CAMERA_FOVY = {"cell": 40.0, "pallet_top": 30.0, "wrist": 70.0}

KRAFT = (0.70, 0.55, 0.38)
STEEL = (0.62, 0.64, 0.66)
YELLOW = (0.95, 0.76, 0.10)


def _materials(spec) -> None:
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.82, 0.83],
        rgb2=[0.62, 0.64, 0.66],
        width=256,
        height=1536,
    )
    spec.add_texture(
        name="concrete",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        width=512,
        height=512,
        rgb1=[0.58, 0.58, 0.56],
        rgb2=[0.58, 0.58, 0.56],
        mark=mujoco.mjtMark.mjMARK_RANDOM,
        markrgb=[0.52, 0.52, 0.51],
        random=0.06,
    )
    floor = spec.add_material(name="concrete", texrepeat=[10, 10], specular=0.2, shininess=0.3)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "concrete"
    plain = {
        "wood": ((0.76, 0.62, 0.42), 0.05),
        "wood_dark": ((0.66, 0.52, 0.34), 0.05),
        "steel": (STEEL, 0.6),
        "steel_dark": ((0.30, 0.32, 0.34), 0.4),
        "roller": ((0.74, 0.76, 0.78), 0.8),
        "yellow": (YELLOW, 0.2),
        "foam": ((0.10, 0.10, 0.11), 0.0),
        "anodised": ((0.16, 0.20, 0.26), 0.7),
        "cabinet": ((0.80, 0.82, 0.80), 0.3),
        "wall": ((0.84, 0.85, 0.83), 0.0),
        "wall_band": ((0.36, 0.42, 0.48), 0.0),
        "rack_blue": ((0.12, 0.28, 0.55), 0.3),
        "rack_orange": ((0.90, 0.42, 0.08), 0.3),
        "white": ((0.95, 0.95, 0.93), 0.1),
        "tape": ((0.84, 0.72, 0.50), 0.3),
        "hose": ((0.10, 0.30, 0.65), 0.4),
        "wrap": ((0.78, 0.80, 0.82), 0.6),
    }
    for name, (rgb, specular) in plain.items():
        spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=0.4)
    spec.add_material(name="mesh_panel", rgba=[0.55, 0.60, 0.62, 0.28], specular=0.3)
    spec.add_material(name="lamp", rgba=[1.0, 1.0, 0.96, 1.0], emission=1.0)


def _box(body, name, pos, half, material, collide=False, **more):
    geom = body.add_geom(name=name, type=BOX, pos=pos, size=half, material=material, **more)
    if not collide:
        geom.contype, geom.conaffinity = 0, 0
    return geom


def _room(world) -> None:
    """Floor, walls, lamps, floor tape, fence, cabinet and racking: seen by the cameras, out of the arm's reach."""
    world.add_geom(name="floor", type=PLANE, size=[14, 14, 0.1], material="concrete")
    for name, pos, half in (
        ("wall_x", [-9.0, 0, 3.5], [0.1, 14, 3.5]),
        ("wall_y", [0, 9.0, 3.5], [14, 0.1, 3.5]),
        ("wall_x2", [12.0, 0, 3.5], [0.1, 14, 3.5]),
        ("wall_y2", [0, -12.0, 3.5], [14, 0.1, 3.5]),
    ):
        _box(world, name, pos, half, "wall")
    _box(world, "wall_x_band", [-8.88, 0, 0.6], [0.02, 14, 0.6], "wall_band")
    _box(world, "wall_y_band", [0, 8.88, 0.6], [14, 0.02, 0.6], "wall_band")
    for i, (x, y) in enumerate([(-3.0, 0.0), (-3.0, 4.5), (1.5, 4.5), (1.5, 0.0), (-6.0, 2.0)]):
        _box(world, f"lamp{i}", [x, y, 6.2], [0.75, 0.12, 0.03], "lamp")
    # Yellow tape around the cell on the two open sides, and the pallet position.
    _box(world, "tape_x", [1.75, 0.0, 0.001], [0.04, 1.70, 0.001], "yellow")
    _box(world, "tape_y", [0.10, -1.70, 0.001], [1.69, 0.04, 0.001], "yellow")
    (cx, cy), (sx, sy) = L.PALLET_CENTRE, np.divide(L.PALLET_SIZE, 2) + 0.06
    for i, (dx, dy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        _box(world, f"mark{i}a", [cx + dx * (sx - 0.15), cy + dy * sy, 0.001], [0.19, 0.03, 0.001], "yellow")
        _box(world, f"mark{i}b", [cx + dx * sx, cy + dy * (sy - 0.15), 0.001], [0.03, 0.19, 0.001], "yellow")
    _fence(world, "fence_a", start=(-1.6, 1.6), step=(1.0, 0.0), panels=3)
    _fence(world, "fence_b", start=(-1.6, -0.2), step=(0.0, 0.9), panels=2)
    _fence(world, "fence_c", start=(-1.6, -2.1), step=(0.0, 0.9), panels=1)
    _cabinet(world, (-1.22, 1.22))
    _rack(world, "rack_a", origin=(-5.2, 4.2), bays=4)
    _rack(world, "rack_b", origin=(-5.2, 6.9), bays=4)


def _fence(world, name, start, step, panels) -> None:
    height, post = 2.0, 0.025
    along = np.array(step) / np.linalg.norm(step)
    for i in range(panels + 1):
        x, y = np.add(start, np.multiply(step, i))
        _box(world, f"{name}_post{i}", [x, y, height / 2], [post, post, height / 2], "yellow")
        _box(world, f"{name}_foot{i}", [x, y, 0.005], [0.08, 0.08, 0.005], "steel_dark")
        if i == panels:
            break
        mx, my = np.add((x, y), np.multiply(step, 0.5))
        half_len = float(np.linalg.norm(step)) / 2 - post
        thin = [half_len if along[0] else 0.004, half_len if along[1] else 0.004, 0.0]
        _box(world, f"{name}_mesh{i}", [mx, my, 1.08], [thin[0], thin[1], 0.86], "mesh_panel")
        for k, z in enumerate((0.20, 1.08, 1.96)):
            _box(world, f"{name}_rail{i}_{k}", [mx, my, z], [thin[0] or 0.012, thin[1] or 0.012, 0.012], "black")


def _cabinet(world, xy) -> None:
    x, y = xy
    _box(world, "cabinet", [x, y, 0.85], [0.30, 0.22, 0.85], "cabinet")
    _box(world, "cabinet_door", [x + 0.301, y, 0.90], [0.002, 0.19, 0.72], "white")
    _box(world, "cabinet_hmi", [x + 0.305, y - 0.02, 1.30], [0.004, 0.11, 0.08], "black")
    _box(world, "cabinet_switch", [x + 0.305, y + 0.13, 0.95], [0.006, 0.025, 0.04], "black")
    world.add_geom(
        name="estop", type=CYLINDER, pos=[x + 0.31, y - 0.02, 1.08], euler=[0, math.pi / 2, 0],
        size=[0.022, 0.012, 0], rgba=[0.85, 0.10, 0.08, 1], contype=0, conaffinity=0,
    )  # fmt: skip
    world.add_geom(
        name="light_pole", type=CYLINDER, pos=[x, y, 1.80], size=[0.012, 0.10, 0],
        material="steel_dark", contype=0, conaffinity=0,
    )  # fmt: skip
    for k, (colour, rgb) in enumerate((("green", (0.1, 0.8, 0.2)), ("amber", (0.5, 0.36, 0.05)), ("red", (0.4, 0.06, 0.05)))):
        world.add_geom(
            name=f"light_{colour}", type=CYLINDER, pos=[x, y, 1.93 + 0.062 * k], size=[0.032, 0.03, 0],
            rgba=[*rgb, 1.0], contype=0, conaffinity=0,
        )  # fmt: skip


def _rack(world, name, origin, bays) -> None:
    """Selective pallet racking with wrapped loads, as far-away scenery."""
    x0, y0 = origin
    bay, depth, height = 2.7, 1.05, 5.4
    for i in range(bays + 1):
        for k, dy in enumerate((0.0, depth)):
            _box(world, f"{name}_up{i}_{k}", [x0 + i * bay, y0 + dy, height / 2], [0.05, 0.04, height / 2], "rack_blue")
    rng = np.random.default_rng(7)  # scenery only: the same in every episode
    for i in range(bays):
        mid = x0 + (i + 0.5) * bay
        for level, z in enumerate((0.0, 1.9, 3.7)):
            if level:
                for k, dy in enumerate((0.0, depth)):
                    _box(world, f"{name}_beam{i}_{level}_{k}", [mid, y0 + dy, z - 0.06], [bay / 2, 0.025, 0.06], "rack_orange")
            for slot, dx in enumerate((-0.66, 0.66)):
                if rng.random() < 0.15:
                    continue
                load = float(rng.uniform(0.9, 1.45))
                shade = "wrap" if rng.random() < 0.4 else None
                rgb = np.array(KRAFT) * rng.uniform(0.85, 1.1)
                tag = f"{name}_{i}_{level}_{slot}"
                _box(world, f"{tag}_pallet", [mid + dx, y0 + depth / 2, z + 0.07], [0.50, 0.60, 0.07], "wood_dark")
                geom = _box(world, f"{tag}_load", [mid + dx, y0 + depth / 2, z + 0.14 + load / 2], [0.49, 0.58, load / 2], shade)
                if shade is None:
                    geom.rgba = [*np.clip(rgb, 0, 1), 1.0]


def _pedestal(world) -> None:
    h = L.PEDESTAL_HEIGHT
    _box(world, "pedestal", [0, 0, h / 2], [L.PEDESTAL_HALF, L.PEDESTAL_HALF, h / 2], "steel_dark", collide=True)
    _box(world, "pedestal_foot", [-0.02, 0, 0.008], [0.17, 0.20, 0.008], "steel_dark")
    _box(world, "pedestal_top", [0, 0, h - 0.008], [0.12, 0.12, 0.008], "steel")


def _pallet(world) -> None:
    """Seven top boards across three stringers on five bottom boards; one box carries the contacts."""
    (cx, cy), (sx, sy), top = L.PALLET_CENTRE, L.PALLET_SIZE, L.PALLET_HEIGHT
    board, stringer = 0.016, top - 0.032
    solid = _box(world, "pallet", [cx, cy, top / 2], [sx / 2, sy / 2, top / 2], "wood", collide=True, group=3)
    solid.friction, solid.priority = CASE_FRICTION, 1
    widths = [0.140] + [0.089] * 5 + [0.140]
    gap = (sy - sum(widths)) / 6
    y = cy - sy / 2
    for i, width in enumerate(widths):
        _box(world, f"pallet_top{i}", [cx, y + width / 2, top - board / 2], [sx / 2, width / 2, board / 2], "wood")
        y += width + gap
    for i, dx in enumerate((-sx / 2 + 0.019, 0.0, sx / 2 - 0.019)):
        _box(world, f"pallet_stringer{i}", [cx + dx, cy, board + stringer / 2], [0.019, sy / 2, stringer / 2], "wood_dark")
    for i, dy in enumerate((-sy / 2 + 0.07, -sy / 4, 0.0, sy / 4, sy / 2 - 0.07)):
        _box(world, f"pallet_bottom{i}", [cx, cy + dy, board / 2], [sx / 2, 0.07 if abs(dy) > 0.5 else 0.045, board / 2], "wood")


def _conveyor(spec) -> None:
    world = spec.worldbody
    y, top, half_w = L.CONVEYOR_Y, L.CONVEYOR_TOP, L.CONVEYOR_WIDTH / 2
    x0, x1 = L.CONVEYOR_START_X, L.STOP_X
    mid, half_len = (x0 + x1) / 2, (x1 - x0) / 2
    # The bed is a convex mesh, not a box: MuJoCo's box-against-box routine now and then reports a contact far
    # inside so long a box, which throws a resting case into the air. The cases stay boxes, so that a stack
    # rests on steady box-against-box contacts and does not creep.
    corners = [[sx * half_len, sy * half_w, sz * 0.03] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    spec.add_mesh(name="conveyor_bed", uservert=np.ravel(corners))
    bed = world.add_geom(
        name="conveyor_bed", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="conveyor_bed",
        pos=[mid, y, top - 0.03], material="steel_dark", group=3,
    )  # fmt: skip
    bed.friction, bed.priority = (0.35, 0.005, 0.0001), 1
    count = int((x1 - x0 - 0.04) / L.ROLLER_PITCH)
    for i in range(count):
        world.add_geom(
            name=f"roller{i}", type=CYLINDER, pos=[x1 - 0.045 - i * L.ROLLER_PITCH, y, top - L.ROLLER_RADIUS],
            euler=[math.pi / 2, 0, 0], size=[L.ROLLER_RADIUS, half_w, 0], material="roller", contype=0, conaffinity=0,
        )  # fmt: skip
    for k, side in enumerate((-1, 1)):
        edge = y + side * (half_w + 0.02)
        _box(world, f"conveyor_frame{k}", [mid, edge, top - 0.06], [half_len, 0.02, 0.065], "steel", collide=True)
        _box(world, f"conveyor_guide{k}", [mid, edge, top + L.GUIDE_HEIGHT - 0.012], [half_len, 0.008, 0.012], "steel", collide=True)
        for j, x in enumerate(np.arange(x1 - 0.3, x0, -1.2)):
            _box(world, f"conveyor_post{k}_{j}", [x, edge, top + 0.02], [0.006, 0.01, 0.03], "steel")
            _box(world, f"conveyor_leg{k}_{j}", [x, edge, (top - 0.12) / 2], [0.025, 0.02, (top - 0.12) / 2], "steel_dark")
    for j, x in enumerate(np.arange(x1 - 0.3, x0, -1.2)):
        _box(world, f"conveyor_brace{j}", [x, y, 0.25], [0.015, half_w, 0.015], "steel_dark")
    _box(world, "conveyor_stop", [x1 + 0.01, y, top + 0.03], [0.01, half_w + 0.04, 0.07], "yellow", collide=True)
    # Photo-eye across the stop, and the barcode scanner on a post outside the lane, looking at the label side.
    eye_x = x1 - 0.10
    _box(world, "eye_emitter", [eye_x, y - half_w - 0.05, top + 0.05], [0.02, 0.015, 0.02], "black")
    _box(world, "eye_reflector", [eye_x, y + half_w + 0.045, top + 0.05], [0.015, 0.004, 0.02], "white")
    world.add_geom(
        name="eye_lens", type=CYLINDER, pos=[eye_x, y - half_w - 0.034, top + 0.05], euler=[math.pi / 2, 0, 0],
        size=[0.006, 0.002, 0], rgba=[0.9, 0.1, 0.1, 1], contype=0, conaffinity=0,
    )  # fmt: skip
    post_y = y - half_w - 0.16
    _box(world, "scanner_post", [x1 - 0.25, post_y, 0.80], [0.02, 0.02, 0.80], "steel", collide=True)
    _box(world, "scanner_arm", [x1 - 0.25, post_y + 0.07, 1.58], [0.015, 0.09, 0.015], "steel", collide=True)
    _box(world, "scanner", [x1 - 0.25, post_y + 0.15, 1.53], [0.05, 0.035, 0.04], "black", collide=True)
    _box(world, "scanner_window", [x1 - 0.25, post_y + 0.15, 1.488], [0.035, 0.022, 0.002], None, rgba=[0.8, 0.1, 0.1, 1])


def _table(world) -> None:
    (cx, cy), (sx, sy), top = L.TABLE_CENTRE, L.TABLE_SIZE, L.TABLE_TOP
    plate = _box(world, "table", [cx, cy, top - 0.02], [sx / 2, sy / 2, 0.02], "steel", collide=True)
    plate.friction, plate.priority = CASE_FRICTION, 1
    for i, (dx, dy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        leg = [cx + dx * (sx / 2 - 0.04), cy + dy * (sy / 2 - 0.04), (top - 0.04) / 2]
        _box(world, f"table_leg{i}", leg, [0.025, 0.025, (top - 0.04) / 2], "steel_dark")
    _box(world, "table_shelf", [cx, cy, 0.20], [sx / 2 - 0.04, sy / 2 - 0.04, 0.01], "steel_dark")


def _reject_table(world) -> None:
    """The reject table of the full store pallets: a steel table with a red top edge, behind the robot."""
    (cx, cy), (sx, sy), top = L.REJECT_CENTRE, L.REJECT_SIZE, L.REJECT_TOP
    plate = _box(world, "reject_top", [cx, cy, top - 0.02], [sx / 2, sy / 2, 0.02], "steel", collide=True)
    plate.friction, plate.priority = CASE_FRICTION, 1
    for i, (dx, dy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        leg = [cx + dx * (sx / 2 - 0.04), cy + dy * (sy / 2 - 0.04), (top - 0.04) / 2]
        _box(world, f"reject_leg{i}", leg, [0.025, 0.025, (top - 0.04) / 2], "steel_dark")
    for i, dy in enumerate((-1, 1)):
        world.add_geom(
            name=f"reject_edge{i}", type=BOX, pos=[cx, cy + dy * (sy / 2 + 0.004), top - 0.02], size=[sx / 2, 0.004, 0.02],
            rgba=[0.78, 0.21, 0.17, 1.0], contype=0, conaffinity=0,
        )  # fmt: skip
    world.add_geom(
        name="reject_edge2", type=BOX, pos=[cx - sx / 2 - 0.004, cy, top - 0.02], size=[0.004, sy / 2 + 0.008, 0.02],
        rgba=[0.78, 0.21, 0.17, 1.0], contype=0, conaffinity=0,
    )  # fmt: skip


def _gripper(spec) -> None:
    """Area gripper on the tool flange: adapter plate, aluminium body, foam pad, vacuum hose stub. The TCP is the
    centre of the pad face; its x axis runs along the pad."""
    for body in spec.bodies[1:]:
        body.gravcomp = 1.0  # the robot's controller carries the arm's own weight
    wrist = spec.body("wrist_3_link")
    tool = wrist.add_body(name="gripper", pos=[0, 0.1, 0], quat=[-math.sqrt(0.5), math.sqrt(0.5), 0, 0], gravcomp=1.0)
    px, py = np.divide(L.PAD_SIZE, 2)
    tool.add_geom(name="gripper_flange", type=CYLINDER, pos=[0, 0, 0.012], size=[0.045, 0.012, 0], material="steel", mass=0.15)
    body = _box(tool, "gripper_body", [0, 0, 0.052], [px, py, 0.028], "anodised", collide=True, mass=1.15)
    pad = _box(tool, "gripper_pad", [0, 0, 0.09], [px - 0.002, py - 0.002, 0.01], "foam", collide=True, mass=0.2)
    body.friction = pad.friction = PAD_FRICTION
    _box(tool, "gripper_ejector", [0.07, 0, 0.012], [0.035, 0.03, 0.012], "black")
    tool.add_geom(
        name="gripper_hose", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.115, 0, 0.012, 0.19, 0, -0.05],
        size=[0.011, 0, 0], material="hose", contype=0, conaffinity=0, mass=0,
    )  # fmt: skip
    tool.add_site(name="tcp", pos=[0, 0, L.GRIPPER_HEIGHT], size=[0.004, 0, 0], group=4)
    tool.add_camera(name="wrist", pos=[0, 0.12, 0.0], xyaxes=[1, 0, 0, 0, -1, 0], fovy=CAMERA_FOVY["wrist"])


def park_pos(index: int) -> list[float]:
    return [PARK_ORIGIN[0], PARK_ORIGIN[1] + PARK_PITCH * index, PARK_ORIGIN[2]]


def _cases(spec, cases) -> None:
    """Corrugated cases: kraft board, a tape seam along the top, a white label with a barcode on one long side,
    and the SKU's print on both ends."""
    world = spec.worldbody
    for index, case in enumerate(cases):
        sku = case.sku
        hx, hy, hz = np.divide(sku.size, 2)
        body = world.add_body(name=case.name, pos=park_pos(index))
        body.add_freejoint(name=f"{case.name}_joint")
        shade = 0.94 + 0.12 * ((index * 7919) % 10) / 10
        body.add_geom(
            name=case.name, type=BOX, size=[hx, hy, hz],
            rgba=[*np.clip(np.multiply(KRAFT, shade), 0, 1), 1.0],
            mass=sku.weight_kg, friction=CASE_FRICTION, priority=1, condim=4,
        )  # fmt: skip
        look = dict(contype=0, conaffinity=0, mass=0)
        _box(body, f"{case.name}_tape", [0, 0, hz], [hx, 0.025, 0.0006], "tape", **look)
        _box(body, f"{case.name}_label", [-hx * 0.35, -hy, 0.0], [0.05, 0.0006, min(0.038, hz * 0.7)], "white", **look)
        _box(body, f"{case.name}_code", [-hx * 0.35, -hy - 0.0004, -0.006], [0.036, 0.0006, min(0.014, hz * 0.3)], "black", **look)
        for k, side in enumerate((-1, 1)):
            body.add_geom(
                name=f"{case.name}_print{k}", type=BOX, pos=[side * hx, 0, 0], size=[0.0006, hy * 0.62, hz * 0.45],
                rgba=[*sku.rgb, 1.0], **look,
            )  # fmt: skip
        weld = spec.add_equality(
            name=f"{case.name}_weld", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="gripper", name2=case.name, active=False,
        )  # fmt: skip
        weld.solref = WELD_SOLREF


def _cameras(world) -> None:
    world.add_body(name="cell_target", pos=[0.25, -0.15, 0.72])
    world.add_camera(
        name="cell", pos=[3.3, -3.0, 2.25], fovy=CAMERA_FOVY["cell"],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="cell_target",
    )  # fmt: skip
    world.add_camera(
        name="pallet_top", pos=[*L.PALLET_CENTRE, 3.4], xyaxes=[0, -1, 0, 1, 0, 0], fovy=CAMERA_FOVY["pallet_top"]
    )


def build_model(scene, perturbation) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(menagerie("universal_robots_ur10e") / "ur10e.xml"))
    spec.option.timestep = TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5.0
    spec.option.noslip_iterations = 4
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.quality.shadowsize = 1024
    spec.visual.quality.offsamples = 2
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 60
    spec.stat.extent = 3.0
    spec.stat.center = [0.3, 0, 0.7]
    _materials(spec)
    spec.body("base").pos = [0, 0, L.PEDESTAL_HEIGHT]
    _gripper(spec)
    world = spec.worldbody
    world.add_light(pos=[1.2, -1.0, 6.0], dir=[-0.15, 0.25, -1], diffuse=[0.62, 0.62, 0.60], specular=[0.2, 0.2, 0.2], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_light(pos=[-3, 3, 6.0], dir=[0.3, -0.2, -1], diffuse=[0.22, 0.22, 0.22], specular=[0, 0, 0], castshadow=False, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    _room(world)
    _pedestal(world)
    _pallet(world)
    _conveyor(spec)
    _table(world)
    if hasattr(scene.extra, "lines"):  # a full store pallet: its cell has the reject table
        _reject_table(world)
    _cases(spec, scene.extra.cases)
    _cameras(world)
    return spec.compile()
