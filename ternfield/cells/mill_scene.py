"""Mill cell: the MuJoCo model of the cell. UR10e and Robotiq 2F-85 (MuJoCo Menagerie) on a pedestal in front of
a vertical machining centre built from primitives, a raw tray, a finished tray, a gauge station, a scrap bin, the
billets of the batch, and the shop the cameras see."""

import math

import mujoco
import numpy as np

from ternfield.cells.stacking_scene import _box, _materials
from ternfield.fetch_assets import menagerie

from . import mill_layout as L

TIMESTEP = 0.002
BILLET_FRICTION = (0.4, 0.005, 0.0001)  # aluminium on steel
WELD_SOLREF = (0.004, 1.0)
BOX, CYLINDER, PLANE = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_PLANE
CAMERAS = ("cell", "door", "wrist")
CAMERA_FOVY = {"cell": 42.0, "door": 44.0, "wrist": 70.0}
GRIPPER_PREFIX = "g_"
CHIPS = 8
PARALLELS = (-0.010, -0.040)  # x of the two parallels from the fixed jaw's face
NOZZLE_OFFSET = (0.072, 0.0, 0.10)  # in the gripper base frame: beside the hand, across the finger axis, pointing along the tool axis

JAW_SOLREF = [0.004, 1.0]  # hard jaws: the clamped gap reads the part's width
TRIM = 0.008  # trim stands this proud of the sheet metal: no two faces share a plane in the picture
DOOR_GAP = 0.03  # between the front sheet metal and the sliding door behind it
ROBOT_ONLY = 2  # collision bit of moving machine parts that meet the robot but not the machine's own sheet metal

PLAIN = {
    "machine": ((0.90, 0.91, 0.90), 0.3),
    "machine_dark": ((0.20, 0.23, 0.27), 0.3),
    "machine_inside": ((0.70, 0.72, 0.73), 0.5),
    "aluminium": ((0.80, 0.81, 0.83), 0.9),
    "cut": ((0.52, 0.54, 0.57), 0.9),
    "vise": ((0.18, 0.30, 0.48), 0.5),
    "ground_steel": ((0.72, 0.73, 0.74), 0.9),
    "granite": ((0.16, 0.17, 0.18), 0.6),
    "red": ((0.78, 0.10, 0.08), 0.3),
    "cart": ((0.64, 0.70, 0.73), 0.4),  # slate: red is kept for what has failed
    "bench": ((0.45, 0.33, 0.20), 0.1),
    "screen": ((0.10, 0.25, 0.40), 0.6),
}


def _cnc_materials(spec) -> None:
    _materials(spec)
    for name, (rgb, specular) in PLAIN.items():
        spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=0.5)
    spec.add_material(name="glass", rgba=[0.60, 0.75, 0.82, 0.22], specular=0.8, shininess=0.9)
    spec.add_material(name="air", rgba=[0.85, 0.93, 1.0, 0.0])


def _cyl(body, name, pos, radius, half, material, axis="z", **more):
    euler = {"z": [0, 0, 0], "x": [0, math.pi / 2, 0], "y": [math.pi / 2, 0, 0]}[axis]
    return body.add_geom(
        name=name, type=CYLINDER, pos=pos, euler=euler, size=[radius, half, 0], material=material,
        contype=0, conaffinity=0, **more,
    )  # fmt: skip


def _room(world) -> None:
    world.add_geom(name="floor", type=PLANE, size=[14, 14, 0.1], material="concrete")
    for name, pos, half in (
        ("wall_back", [4.6, 0, 3.5], [0.1, 14, 3.5]),
        ("wall_left", [0, 9.0, 3.5], [14, 0.1, 3.5]),
        ("wall_right", [0, -9.0, 3.5], [14, 0.1, 3.5]),
        ("wall_front", [-10.0, 0, 3.5], [0.1, 14, 3.5]),
    ):
        _box(world, name, pos, half, "wall")
    _box(world, "wall_back_band", [4.48, 0, 0.6], [0.02, 14, 0.6], "wall_band")
    _box(world, "wall_right_band", [0, -8.88, 0.6], [14, 0.02, 0.6], "wall_band")
    _box(world, "wall_left_band", [0, 8.88, 0.6], [14, 0.02, 0.6], "wall_band")
    for i, (x, y) in enumerate([(-1.5, 0.0), (-1.5, 4.0), (-1.5, -4.0), (2.0, 4.0), (2.0, -4.0), (-5.0, 0.0)]):
        _box(world, f"lamp{i}", [x, y, 6.2], [0.12, 0.75, 0.03], "lamp")
    # Yellow tape around the cell.
    for name, pos, half in (
        ("tape_rear", [-1.45, 0.0, 0.001], [0.04, 1.55, 0.001]),
        ("tape_left", [-0.41, 1.55, 0.001], [1.08, 0.04, 0.001]),
        ("tape_right", [-0.41, -1.55, 0.001], [1.08, 0.04, 0.001]),
    ):
        _box(world, name, pos, half, "yellow")


def _machine(spec, world, name: str, x0: float, y_shift: float, live: bool) -> None:
    """A vertical machining centre. `live` is the cell's machine, with door, vise and spindle that move; the other
    is scenery with its door shut."""
    y0, y1 = L.MACHINE_Y[0] + y_shift, L.MACHINE_Y[1] + y_shift
    x1, top, s = x0 + L.MACHINE_DEPTH, L.MACHINE_HEIGHT, L.SKIN
    (d0, d1), (z0, z1) = (L.DOOR_Y[0] + y_shift, L.DOOR_Y[1] + y_shift), L.DOOR_Z
    mid_y, mid_x = (y0 + y1) / 2, (x0 + x1) / 2
    panels = (
        ("front_left", [x0 + s / 2, (d1 + y1) / 2, top / 2], [s / 2, (y1 - d1) / 2, top / 2], "machine"),
        ("front_right", [x0 + s / 2, (y0 + d0) / 2, top / 2], [s / 2, (d0 - y0) / 2, top / 2], "machine"),
        ("front_low", [x0 + s / 2, (d0 + d1) / 2, z0 / 2], [s / 2, (d1 - d0) / 2, z0 / 2], "machine"),
        ("front_high", [x0 + s / 2, (d0 + d1) / 2, (z1 + top) / 2], [s / 2, (d1 - d0) / 2, (top - z1) / 2], "machine"),
        ("side_left", [mid_x, y1 - s / 2, top / 2], [L.MACHINE_DEPTH / 2 - s, s / 2, top / 2], "machine"),
        ("side_right", [mid_x, y0 + s / 2, top / 2], [L.MACHINE_DEPTH / 2 - s, s / 2, top / 2], "machine"),
        ("back", [x1 - s / 2, mid_y, top / 2], [s / 2, (y1 - y0) / 2, top / 2], "machine"),
        ("roof", [mid_x, mid_y, top - s / 2 - TRIM], [L.MACHINE_DEPTH / 2 - s, (y1 - y0) / 2 - s, s / 2], "machine"),
        ("skirt", [x0 - TRIM / 2, mid_y, 0.09], [TRIM / 2, (y1 - y0) / 2 - TRIM, 0.09], "machine_dark"),
        ("stripe", [x0 - TRIM / 2, mid_y, top - 0.14], [TRIM / 2, (y1 - y0) / 2 - TRIM, 0.07], "machine_dark"),
        ("door_rail", [x0 - TRIM / 2, (d0 + d1) / 2 + 0.45, z1 + 0.05], [TRIM / 2, (d1 - d0) / 2 + 0.50, 0.02], "steel_dark"),
        ("head_cover", [x0 + 1.25, y_shift, (top + L.HEAD_COVER_TOP) / 2], [0.45, 0.33, (L.HEAD_COVER_TOP - top) / 2], "machine"),
    )
    for part, pos, half, material in panels:
        _box(world, f"{name}_{part}", pos, half, material, collide=live)
    # Pendant on the right of the door, chip conveyor and chip bin on the right side.
    px, py = x0 - 0.05, d0 - 0.42
    _box(world, f"{name}_pendant", [px, py, 1.50], [0.05, 0.19, 0.22], "machine_dark", collide=live)
    _box(world, f"{name}_screen", [px - 0.051, py, 1.58], [0.002, 0.13, 0.10], "screen")
    _box(world, f"{name}_keys", [px - 0.051, py, 1.39], [0.002, 0.14, 0.07], "steel")
    _cyl(world, f"{name}_estop", [px - 0.055, py - 0.12, 1.33], 0.02, 0.01, None, axis="x", rgba=[0.85, 0.1, 0.08, 1])
    _box(world, f"{name}_chute", [x0 + 0.9, y0 - 0.25, 0.55], [0.18, 0.28, 0.10], "machine_dark", euler=[0.5, 0, 0])
    _box(world, f"{name}_chip_bin", [x0 + 0.9, y0 - 0.62, 0.30], [0.30, 0.22, 0.30], "steel_dark")
    # Stack light on a bracket over the pendant.
    lx, ly = x0 - 0.07, py
    _box(world, f"{name}_light_arm", [x0 - 0.035, ly, 1.86], [0.035, 0.015, 0.012], "steel_dark")
    _cyl(world, f"{name}_light_pole", [lx, ly, 1.86], 0.012, 0.10, "steel_dark")
    for k, (colour, rgb) in enumerate((("red", (0.4, 0.06, 0.05)), ("yellow", (0.45, 0.36, 0.05)), ("green", (0.05, 0.3, 0.1)))):
        label = f"light_{colour}" if live else f"{name}_light_{colour}"
        _cyl(world, label, [lx, ly, 2.07 - 0.085 * k], 0.045, 0.04, None, rgba=[*rgb, 1.0])
    # Inside: floor pan, table, column.
    _box(world, f"{name}_pan", [mid_x, mid_y, 0.60], [L.MACHINE_DEPTH / 2 - s, (y1 - y0) / 2 - s, 0.01], "machine_inside")
    _box(world, f"{name}_column", [x0 + 1.55, y_shift, 1.2], [0.30, 0.30, 1.0], "machine_inside", collide=live)
    if not live:
        _box(world, f"{name}_door", [x0 + s / 2, (d0 + d1) / 2, (z0 + z1) / 2], [s / 2 + 0.004, (d1 - d0) / 2, (z1 - z0) / 2], "machine")
        _box(world, f"{name}_window", [x0 - TRIM / 2, (d0 + d1) / 2, 1.45], [TRIM / 2, 0.30, 0.30], "machine_dark")
        return
    tx, ty = L.TABLE_SIZE
    _box(world, "saddle", [L.VISE_X, 0, (L.TABLE_TOP - 0.08 + 0.6) / 2], [0.26, 0.30, (L.TABLE_TOP - 0.08 - 0.6) / 2], "machine_inside", collide=True)
    _box(world, "mill_table", [L.VISE_X, 0, L.TABLE_TOP - 0.04], [tx / 2, ty / 2, 0.04], "ground_steel", collide=True)
    for k, dx in enumerate((-0.10, 0.0, 0.10)):
        _box(world, f"t_slot{k}", [L.VISE_X + dx, 0, L.TABLE_TOP], [0.008, ty / 2, 0.0006], "steel_dark")
    _vise(spec, world)
    _door(spec, world, x0)
    _spindle(spec, world)


def _vise(spec, world) -> None:
    """A 6 in machinist vise: fixed jaw at the back, pneumatic moving jaw toward the door, parallels, work stop."""
    jaw_half = L.JAW_WIDTH / 2
    bed, fixed = L.VISE_BED, L.FIXED_JAW_X
    _box(world, "vise_body", [L.VISE_X + 0.02, L.VISE_Y, (L.TABLE_TOP + bed) / 2], [0.20, jaw_half - 0.012, (bed - L.TABLE_TOP) / 2], "vise", collide=True)
    _box(world, "vise_fixed", [fixed + 0.030, L.VISE_Y, bed + 0.019], [0.030, jaw_half, 0.019], "vise", collide=True)
    jaw = _box(world, "jaw_fixed", [fixed + 0.008, L.VISE_Y, bed + 0.022], [0.008, jaw_half, 0.022], "ground_steel", collide=True)
    seats = []
    for k, dx in enumerate(PARALLELS):
        seats.append(_box(world, f"parallel{k}", [fixed + dx, L.VISE_Y, (bed + L.SEAT_Z) / 2], [0.005, 0.06, (L.SEAT_Z - bed) / 2], "ground_steel", collide=True))
    stop = _box(world, "work_stop", [fixed + 0.012, L.STOP_Y - 0.008, L.SEAT_Z + 0.014], [0.014, 0.008, 0.016], "steel_dark", collide=True)
    stop.solref = JAW_SOLREF
    _box(world, "work_stop_arm", [fixed + 0.034, L.STOP_Y - 0.030, bed + 0.030], [0.012, 0.040, 0.008], "steel_dark")
    # The stop reaches in front of the fixed jaw far enough to meet the billet's end face.
    stop.pos[0] = fixed - 0.012
    moving = world.add_body(name="jaw", pos=[fixed - L.JAW_OPEN, L.VISE_Y, bed + 0.001])
    moving.add_joint(name="jaw_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, L.JAW_OPEN - L.JAW_MIN], damping=6000.0)
    face = _box(moving, "jaw_moving", [-0.008, 0, 0.022], [0.008, jaw_half, 0.022], "ground_steel", collide=True, mass=1.0)
    _box(moving, "jaw_carrier", [-0.046, 0, 0.019], [0.030, jaw_half, 0.019], "vise", collide=True, mass=3.0)
    _cyl(moving, "jaw_cylinder", [-0.13, 0, 0.0], 0.032, 0.055, "steel", axis="x", mass=0)
    for geom in (jaw, face, stop, *seats):
        geom.friction, geom.priority = BILLET_FRICTION, 2
    act = spec.add_actuator(name="jaw", trntype=mujoco.mjtTrn.mjTRN_JOINT, target="jaw_slide")
    act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0], act.biasprm[1] = 80000.0, -80000.0
    act.forcelimited, act.forcerange = True, [-L.JAW_FORCE, L.JAW_FORCE]
    jaw.solref = face.solref = JAW_SOLREF
    rng = np.random.default_rng(3)  # where the chips lie: scenery, the same in every episode
    for k in range(CHIPS):
        x, y = fixed + PARALLELS[k % 2] + rng.uniform(-0.003, 0.003), L.VISE_Y + rng.uniform(-0.055, 0.055)
        world.add_geom(
            name=f"chip{k}", type=BOX, pos=[x, y, L.SEAT_Z + 0.001], euler=[0, 0, rng.uniform(0, 3)],
            size=[0.005, 0.002, 0.0012], rgba=[0.96, 0.97, 1.0, 0.0], contype=0, conaffinity=0,
        )  # fmt: skip


def _door(spec, world, x0: float) -> None:
    (d0, d1), (z0, z1) = L.DOOR_Y, L.DOOR_Z
    half_y, half_z, mid_z = (d1 - d0) / 2 + 0.01, (z1 - z0) / 2 + 0.01, (z0 + z1) / 2
    door = world.add_body(name="door", pos=[x0 + L.SKIN + 0.012 + DOOR_GAP, (d0 + d1) / 2, mid_z])
    door.add_joint(name="door_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, L.DOOR_TRAVEL], damping=400.0)
    bar = 0.06
    for part, pos, half in (
        ("low", [0, 0, -half_z + 0.16], [0.012, half_y, 0.16]),
        ("high", [0, 0, half_z - bar], [0.012, half_y, bar]),
        ("lead", [0, -half_y + bar, 0], [0.012, bar, half_z]),
        ("trail", [0, half_y - bar, 0], [0.012, bar, half_z]),
    ):
        _box(door, f"door_{part}", pos, half, "machine", collide=True, mass=4.0)
    _box(door, "door_glass", [0, 0, 0.10], [0.004, half_y - 2 * bar, half_z - bar - 0.10], "glass", collide=True, mass=2.0)
    _box(door, "door_handle", [-0.035, -half_y + 0.06, 0.0], [0.012, 0.012, 0.16], "steel_dark", mass=0)
    act = spec.add_actuator(name="door", trntype=mujoco.mjtTrn.mjTRN_JOINT, target="door_slide")
    act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0], act.biasprm[1] = 4000.0, -4000.0
    act.forcelimited, act.forcerange = True, [-150.0, 150.0]


def _spindle(spec, world) -> None:
    head = world.add_body(name="spindle", pos=[L.VISE_X, L.VISE_Y, L.SPINDLE_UP], gravcomp=1.0)
    head.add_joint(name="spindle_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[L.SPINDLE_CUT - L.SPINDLE_UP, 0], damping=3000.0)
    _cyl(head, "tool", [0, 0, 0.035], 0.008, 0.035, "ground_steel", mass=0)
    _cyl(head, "tool_holder", [0, 0, 0.11], 0.030, 0.04, "steel_dark", mass=0)
    _cyl(head, "spindle_nose", [0, 0, 0.21], 0.075, 0.06, "steel", mass=0)
    box = _box(head, "spindle_head", [0.18, 0, 0.52], [0.30, 0.16, 0.26], "machine", mass=60.0)
    box.contype, box.conaffinity = ROBOT_ONLY, 0
    act = spec.add_actuator(name="spindle", trntype=mujoco.mjtTrn.mjTRN_JOINT, target="spindle_slide")
    act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0], act.biasprm[1] = 60000.0, -60000.0


def _bench(world, name: str, table) -> None:
    (cx, cy), (sx, sy), top = table[0], table[1], L.BENCH_TOP
    _box(world, name, [cx, cy, top - 0.02], [sx / 2, sy / 2, 0.02], "bench", collide=True)
    _box(world, f"{name}_apron", [cx, cy, top - 0.08], [sx / 2 - 0.03, sy / 2 - 0.03, 0.04], "steel_dark")
    for i, (dx, dy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        leg = [cx + dx * (sx / 2 - 0.05), cy + dy * (sy / 2 - 0.05), (top - 0.04) / 2]
        _box(world, f"{name}_leg{i}", leg, [0.025, 0.025, (top - 0.04) / 2], "steel_dark")
    _box(world, f"{name}_shelf", [cx, cy, 0.22], [sx / 2 - 0.05, sy / 2 - 0.05, 0.01], "steel_dark")


def _tray(world, name: str, centre, count: int, material: str) -> None:
    nx, ny = L.ROWS[count]
    (px, py), top = L.PITCH, L.BENCH_TOP
    hx, hy = nx * px / 2 + 0.012, ny * py / 2 + 0.012
    plate = _box(world, name, [centre[0], centre[1], top + L.TRAY_PLATE / 2], [hx, hy, L.TRAY_PLATE / 2], material, collide=True)
    plate.friction, plate.priority = BILLET_FRICTION, 2
    rib_z = top + L.TRAY_PLATE + L.POCKET_DEPTH / 2
    gap_x, gap_y = px - L.BILLET[0] - 0.002, py - L.BILLET[1] - 0.002
    for i in range(nx + 1):
        x = centre[0] + (i - nx / 2) * px
        _box(world, f"{name}_rib_x{i}", [x, centre[1], rib_z], [gap_x / 2, hy, L.POCKET_DEPTH / 2], "steel_dark", collide=True)
    for j in range(ny + 1):
        y = centre[1] + (j - ny / 2) * py
        _box(world, f"{name}_rib_y{j}", [centre[0], y, rib_z], [hx, gap_y / 2, L.POCKET_DEPTH / 2], "steel_dark", collide=True)
    _box(world, f"{name}_label", [centre[0] - hx - 0.035, centre[1], top + 0.0015], [0.025, 0.05, 0.0015], None, rgba=[0.93, 0.94, 0.92, 1])


def _gauge(spec, world) -> None:
    """Bench height gauge: granite plate, a nest of two fences, a low column with a probe arm that slides out over
    the part for a reading."""
    gx, gy = L.GAUGE
    plate = _box(world, "gauge_plate", [gx, gy - 0.04, (L.BENCH_TOP + L.GAUGE_Z) / 2], [0.13, 0.15, (L.GAUGE_Z - L.BENCH_TOP) / 2], "granite", collide=True)
    plate.friction, plate.priority = BILLET_FRICTION, 2
    hx, hy = L.BILLET[0] / 2, L.BILLET[1] / 2
    _box(world, "gauge_fence_x", [gx - hx - 0.011, gy, L.GAUGE_Z + 0.008], [0.008, hy, 0.008], "ground_steel", collide=True)
    _box(world, "gauge_fence_y", [gx, gy - hy - 0.011, L.GAUGE_Z + 0.008], [hx, 0.008, 0.008], "ground_steel", collide=True)
    _box(world, "gauge_column", [gx, gy - 0.16, L.GAUGE_Z + 0.05], [0.025, 0.02, 0.05], "steel_dark", collide=True)
    _box(world, "gauge_display", [gx + 0.085, gy - 0.16, L.GAUGE_Z + 0.04], [0.04, 0.015, 0.03], "machine_dark")
    _box(world, "gauge_readout", [gx + 0.085, gy - 0.144, L.GAUGE_Z + 0.045], [0.03, 0.001, 0.014], None, rgba=[0.55, 0.85, 0.55, 1])
    probe = world.add_body(name="probe", pos=[gx, gy - 0.16, L.GAUGE_Z + L.BILLET[2] + 0.035], gravcomp=1.0)
    probe.add_joint(name="probe_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, 0.16], damping=60.0)
    _box(probe, "probe_arm", [0, -0.05, 0], [0.012, 0.07, 0.010], "steel", mass=0.5)
    _cyl(probe, "probe_tip", [0, 0.012, -0.018], 0.004, 0.018, "ground_steel", mass=0)
    act = spec.add_actuator(name="probe", trntype=mujoco.mjtTrn.mjTRN_JOINT, target="probe_slide")
    act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0], act.biasprm[1] = 300.0, -300.0


def _bin(world) -> None:
    (cx, cy), (sx, sy), h = L.BIN
    t = 0.008
    floor = _box(world, "bin_floor", [cx, cy, 0.04], [sx / 2, sy / 2, 0.01], "red", collide=True)
    floor.solref = [0.02, 1.0]
    for name, pos, half in (
        ("bin_x0", [cx - sx / 2, cy, h / 2], [t, sy / 2, h / 2]),
        ("bin_x1", [cx + sx / 2, cy, h / 2], [t, sy / 2, h / 2]),
        ("bin_y0", [cx, cy - sy / 2, h / 2], [sx / 2, t, h / 2]),
        ("bin_y1", [cx, cy + sy / 2, h / 2], [sx / 2, t, h / 2]),
    ):
        _box(world, name, pos, half, "red", collide=True)
    _box(world, "bin_label", [cx - sx / 2 - t - 0.001, cy, h * 0.6], [0.001, 0.10, 0.05], "white")


def _scenery(world) -> None:
    """A tool cart and a pallet of sawn stock: seen by the cameras, out of the arm's reach."""
    x, y = 0.1, -2.05
    _box(world, "cart", [x, y, 0.50], [0.35, 0.25, 0.38], "cart")
    for k in range(4):
        _box(world, f"cart_drawer{k}", [x - 0.352, y, 0.24 + 0.17 * k], [0.002, 0.22, 0.07], "machine_dark")
        _box(world, f"cart_pull{k}", [x - 0.358, y, 0.29 + 0.17 * k], [0.004, 0.10, 0.006], "steel")
    _box(world, "cart_top", [x, y, 0.89], [0.36, 0.26, 0.01], "steel_dark")
    for k, (dx, dy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        _cyl(world, f"cart_wheel{k}", [x + dx * 0.28, y + dy * 0.2, 0.06], 0.06, 0.02, "black", axis="y")
    _box(world, "stock_pallet", [-1.6, -3.2, 0.07], [0.5, 0.6, 0.07], "wood_dark")
    for k in range(5):
        _box(world, f"stock_bar{k}", [-1.6, -3.6 + 0.2 * k, 0.165], [0.45, 0.0375, 0.025], "aluminium")


def _pedestal(world) -> None:
    h = L.PEDESTAL_HEIGHT
    _box(world, "pedestal", [0, 0, h / 2], [L.PEDESTAL_HALF, L.PEDESTAL_HALF, h / 2], "steel_dark", collide=True)
    _box(world, "pedestal_foot", [0, 0, 0.008], [0.22, 0.22, 0.008], "steel_dark")
    _box(world, "pedestal_top", [0, 0, h - 0.008], [0.12, 0.12, 0.008], "steel")


def _gripper(spec) -> None:
    """Robotiq 2F-85 on the tool flange, an air-blow nozzle beside it. The TCP is the pinch point between the
    pads; its x axis is the direction in which the fingers close."""
    hand = mujoco.MjSpec.from_file(str(menagerie("robotiq_2f85") / "2f85.xml"))
    spec.attach(hand, prefix=GRIPPER_PREFIX, site=spec.site("attachment_site"))
    for body in spec.bodies[1:]:
        body.gravcomp = 1.0  # the robot's controller carries the arm's and the tool's own weight
    for geom in spec.geoms:
        if geom.conaffinity:
            geom.conaffinity |= ROBOT_ONLY
    base = spec.body(f"{GRIPPER_PREFIX}base")
    base.add_site(name="tcp", pos=[0, 0, 0.145], quat=[math.sqrt(0.5), 0, 0, math.sqrt(0.5)], size=[0.003, 0, 0], group=4)
    nx, ny, nz = NOZZLE_OFFSET
    _box(base, "nozzle_bracket", [nx / 2 + 0.01, ny, 0.03], [nx / 2, 0.012, 0.006], "steel_dark", mass=0.02)
    _cyl(base, "nozzle", [nx, ny, 0.065], 0.006, 0.035, "hose", mass=0.02)
    base.add_geom(
        name="nozzle_hose", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[nx, ny, 0.03, nx + 0.02, ny, -0.06],
        size=[0.005, 0, 0], material="hose", contype=0, conaffinity=0, mass=0,
    )  # fmt: skip
    base.add_site(name="nozzle", pos=[nx, ny, nz], size=[0.003, 0, 0], group=4)
    _cyl(base, "air_jet", [nx, ny, nz + 0.07], 0.012, 0.07, None, rgba=[0.85, 0.93, 1.0, 0.0], mass=0)
    base.add_camera(name="wrist", pos=[0, -0.07, 0.02], xyaxes=[1, 0, 0, 0, -1, 0], fovy=CAMERA_FOVY["wrist"])


def _billets(spec, billets, count: int) -> None:
    world = spec.worldbody
    places = L.pockets(L.RAW_TRAY, count)
    for billet in billets:
        hx, hy, hz = np.divide(billet.size, 2)
        x, y = places[billet.pocket]
        body = world.add_body(name=billet.name, pos=[x + billet.dx, y + billet.dy, L.POCKET_Z + hz + 0.0005])
        body.add_freejoint(name=f"{billet.name}_joint")
        body.add_geom(
            name=billet.name, type=BOX, size=[hx, hy, hz], material="aluminium", mass=billet.mass_kg,
            friction=BILLET_FRICTION, condim=4,
        )  # fmt: skip
        look = dict(contype=0, conaffinity=0, mass=0)
        body.add_geom(name=f"{billet.name}_pocket", type=BOX, pos=[0, 0, hz], size=[hx * 0.62, hy * 0.62, 0.0006], rgba=[0.30, 0.32, 0.35, 0.0], **look)
        for k, side in enumerate((-1, 1)):
            body.add_geom(name=f"{billet.name}_saw{k}", type=BOX, pos=[0, side * hy, 0], size=[hx * 0.96, 0.0005, hz * 0.96], material="cut", **look)
        weld = spec.add_equality(
            name=f"{billet.name}_weld", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=f"{GRIPPER_PREFIX}base", name2=billet.name, active=False,
        )  # fmt: skip
        weld.solref = WELD_SOLREF


def _cameras(world) -> None:
    world.add_body(name="cell_target", pos=[0.45, -0.05, 1.00])
    world.add_camera(
        name="cell", pos=[-2.55, 1.75, 2.25], fovy=CAMERA_FOVY["cell"],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="cell_target",
    )  # fmt: skip
    world.add_body(name="door_target", pos=[L.VISE_X, L.VISE_Y, L.SEAT_Z + 0.03])
    world.add_camera(
        name="door", pos=[L.MACHINE_FRONT + 0.06, 0.34, 1.50], fovy=CAMERA_FOVY["door"],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="door_target",
    )  # fmt: skip


def build_model(scene, perturbation) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(menagerie("universal_robots_ur10e") / "ur10e.xml"))
    spec.option.timestep = TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 4
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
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
    _cnc_materials(spec)
    spec.body("base").pos = [0, 0, L.PEDESTAL_HEIGHT]
    _gripper(spec)
    world = spec.worldbody
    world.add_light(pos=[-1.5, 1.0, 6.0], dir=[0.25, -0.15, -1], diffuse=[0.60, 0.60, 0.58], specular=[0.2, 0.2, 0.2], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_light(pos=[L.VISE_X - 0.2, 0.0, 1.95], dir=[0.1, 0, -1], diffuse=[0.35, 0.35, 0.35], specular=[0, 0, 0], castshadow=False, cutoff=70, type=mujoco.mjtLightType.mjLIGHT_SPOT)
    _room(world)
    _pedestal(world)
    _machine(spec, world, "vmc", L.MACHINE_FRONT, 0.0, live=True)
    _machine(spec, world, "vmc2", L.MACHINE_FRONT, -3.5, live=False)
    _bench(world, "raw_table", L.RAW_TABLE)
    _bench(world, "out_table", L.OUT_TABLE)
    count = len(scene.extra.billets)
    _tray(world, "raw_tray", L.RAW_TRAY, count, "steel")
    _tray(world, "finished_tray", L.FINISHED_TRAY, count, "rack_blue")
    _gauge(spec, world)
    _bin(world)
    _scenery(world)
    _billets(spec, scene.extra.billets, count)
    _cameras(world)
    return spec.compile()
