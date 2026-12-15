"""pick: the returns belt in the MuJoCo model: frame, legs, low side guides, the belt with its lacing seam and
wear marks, the head roller, the returns bin under it, and the induction tunnel the belt comes out of. The frame,
the guides, the belt, the roller and the bin are solid; the tunnel stands out of the arm's reach."""

import math

import mujoco

from ternfield.cells.mill_scene import _cyl
from ternfield.cells.stacking_scene import _box

from . import belt as B

BOX, CYLINDER = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
SLIDE, HINGE = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
BELT_THICK = 0.006
SOLID = 0.15  # m of unseen solid under the carrying surface
HIDDEN = 3  # the geom group that no camera shows
BELT_GREY = (0.16, 0.17, 0.19)
DRIVE_INERTIA = 1.0e4  # kg, and kg m2 on the roller: what lies on the belt does not slow it within a control period
LEGS_X = (-2.90, -2.20, -1.50, -0.85, -0.25, 0.30)
TUNNEL_X = (-3.30, -1.90)  # the induction tunnel covers the belt from its tail to here
BIN_GREY = (0.36, 0.38, 0.41)
BIN_FLOOR = 0.03  # m: a rubber mat lies in the bin


def _moving(spec, world) -> None:
    """The carrying run and the head roller: the two bodies that carry the packages."""
    half_w, mid_x = B.WIDTH / 2, (B.TAIL_X + B.HEAD_X) / 2
    top = world.add_body(name="belt", pos=[mid_x, B.Y, B.TOP - BELT_THICK / 2])
    top.add_joint(name="belt_slide", type=SLIDE, axis=[1, 0, 0], armature=DRIVE_INERTIA)
    top.add_geom(
        name="belt_seen", type=BOX, size=[B.LENGTH / 2, half_w, BELT_THICK / 2], rgba=[*BELT_GREY, 1.0], mass=0.0,
        contype=0, conaffinity=0,
    )  # fmt: skip
    top.add_geom(  # what carries: solid under the surface, so that a package dropped on the belt does not pass through it
        name="belt", type=BOX, pos=[0, 0, (BELT_THICK - SOLID) / 2], size=[B.LENGTH / 2, half_w, SOLID / 2], mass=5.0,
        friction=B.FRICTION, priority=2, condim=6, group=HIDDEN,
    )  # fmt: skip
    roller = world.add_body(name="belt_head", pos=[B.HEAD_X, B.Y, B.TOP - B.ROLLER_RADIUS])
    roller.add_joint(name="belt_head", type=HINGE, axis=[0, 1, 0], armature=DRIVE_INERTIA)
    roller.add_geom(
        name="belt_head", type=CYLINDER, euler=[math.pi / 2, 0, 0], size=[B.ROLLER_RADIUS, half_w, 0],
        rgba=[*BELT_GREY, 1.0], mass=2.0, friction=B.FRICTION, priority=2,
    )  # fmt: skip
    spec.add_exclude(bodyname1="belt", bodyname2="belt_head")


def _marks(world) -> None:
    """The lacing seam and the scuffs: drawn on the belt, moved by `belt.run`."""
    world.add_geom(
        name="belt_mark0", type=BOX, pos=[0, B.Y, 0], size=[0.005, B.WIDTH / 2 - 0.002, 0.0003], rgba=[0.62, 0.63, 0.62, 1],
        contype=0, conaffinity=0,
    )  # fmt: skip
    for k, (_, across, half_long, half_wide, shade) in enumerate(B.scuffs(), start=1):
        colour = [c + shade for c in BELT_GREY]
        world.add_geom(
            name=f"belt_mark{k}", type=BOX, pos=[0, B.Y + across, 0], size=[half_long, half_wide, 0.0003],
            rgba=[*colour, 1.0], contype=0, conaffinity=0,
        )  # fmt: skip


def _frame(world) -> None:
    """Side rails with the guides on them, the slider bed under the carrying run, the return run, legs and braces."""
    half_w, mid_x, half_len = B.WIDTH / 2, (B.TAIL_X + B.HEAD_X) / 2, B.LENGTH / 2
    rail_low = B.TOP - 2 * B.ROLLER_RADIUS - 0.02
    rail_half_z = (B.TOP + B.GUIDE_HEIGHT - rail_low) / 2
    _box(world, "belt_bed", [mid_x, B.Y, B.TOP - BELT_THICK - 0.006], [half_len - 0.04, half_w - 0.004, 0.004], "steel")
    _box(world, "belt_return", [mid_x, B.Y, B.TOP - 2 * B.ROLLER_RADIUS + 0.002], [half_len, half_w - 0.002, 0.002], None, rgba=[*BELT_GREY, 1.0])
    _cyl(world, "belt_tail", [B.TAIL_X, B.Y, B.TOP - B.ROLLER_RADIUS], B.ROLLER_RADIUS - 0.001, half_w - 0.002, None, axis="y", rgba=[*BELT_GREY, 1.0])
    for k, side in enumerate((-1, 1)):
        y = B.Y + side * (half_w + 0.002 + B.RAIL / 2)
        _box(world, f"belt_rail{k}", [mid_x + 0.015, y, rail_low + rail_half_z], [half_len + 0.045, B.RAIL / 2, rail_half_z], "steel", collide=True)
        _cyl(world, f"belt_bearing{k}", [B.HEAD_X, y + side * (B.RAIL / 2 + 0.004), B.TOP - B.ROLLER_RADIUS], 0.022, 0.005, "steel_dark", axis="y")
        for j, x in enumerate(LEGS_X):
            _box(world, f"belt_leg{k}_{j}", [x, y, rail_low / 2], [0.02, B.RAIL / 2, rail_low / 2], "steel_dark", collide=True)
            _box(world, f"belt_foot{k}_{j}", [x, y, 0.004], [0.04, 0.025, 0.004], "steel_dark")
    for j, x in enumerate(LEGS_X):
        _box(world, f"belt_brace{j}", [x, B.Y, 0.30], [0.012, half_w, 0.012], "steel_dark", collide=True)
    _box(world, "belt_motor", [-1.20, B.Y, rail_low - 0.07], [0.09, 0.06, 0.06], "machine_dark")
    _cyl(world, "belt_motor_fan", [-1.08, B.Y, rail_low - 0.07], 0.055, 0.03, "steel_dark", axis="x")
    _box(world, "belt_eye", [-0.95, B.Y - half_w - 0.035, B.TOP + 0.05], [0.015, 0.012, 0.02], "machine_dark")
    _box(world, "belt_eye_mirror", [-0.95, B.Y + half_w + 0.035, B.TOP + 0.05], [0.012, 0.004, 0.02], "steel")


def _bin(world) -> None:
    """The returns bin: a plastic pallet box, open at the top, on the floor under the head roller, with a rubber
    mat in it that takes the fall."""
    (cx, cy), (sx, sy), height = B.BIN
    wall = 0.012
    floor = _box(world, "returns_bin_floor", [cx, cy, BIN_FLOOR - 0.005], [sx / 2, sy / 2, 0.005], "black", collide=True)
    floor.solref = [0.02, 1.0]
    half_z = (height - BIN_FLOOR) / 2
    for name, pos, half in (
        ("x0", [cx - sx / 2 + wall / 2, cy], [wall / 2, sy / 2]),
        ("x1", [cx + sx / 2 - wall / 2, cy], [wall / 2, sy / 2]),
        ("y0", [cx, cy - sy / 2 + wall / 2], [sx / 2 - wall, wall / 2]),
        ("y1", [cx, cy + sy / 2 - wall / 2], [sx / 2 - wall, wall / 2]),
    ):
        _box(world, f"returns_bin_{name}", [*pos, BIN_FLOOR + half_z], [*half, half_z], None, collide=True, rgba=[*BIN_GREY, 1.0])
    rim = [c * 0.8 for c in BIN_GREY]
    for k, side in enumerate((-1, 1)):
        _box(world, f"returns_bin_rim_x{k}", [cx + side * (sx / 2 + 0.004), cy, height - 0.02], [0.006, sy / 2 + 0.01, 0.02], None, rgba=[*rim, 1.0])
        _box(world, f"returns_bin_rim_y{k}", [cx, cy + side * (sy / 2 + 0.004), height - 0.02], [sx / 2 + 0.01, 0.006, 0.02], None, rgba=[*rim, 1.0])
        _box(world, f"returns_bin_skid{k}", [cx, cy + side * (sy / 2 - 0.05), 0.0125], [sx / 2, 0.03, 0.0125], None, rgba=[*rim, 1.0])
    _box(world, "returns_bin_plate", [cx, cy + sy / 2 + 0.001, height - 0.14], [0.10, 0.001, 0.05], "white")
    _box(world, "returns_bin_plate_bar", [cx, cy + sy / 2 + 0.002, height - 0.115], [0.08, 0.0005, 0.012], "black")


def _tunnel(world) -> None:
    """The induction tunnel at the belt's tail: a sheet-steel hood with a strip curtain where the belt comes out,
    a scanner frame over the belt in front of it, and the control cabinet beside it."""
    x0, x1 = TUNNEL_X
    mid, half, wide, top = (x0 + x1) / 2, (x1 - x0) / 2, B.WIDTH / 2 + 0.10, B.TOP + 0.42
    _box(world, "tunnel_roof", [mid, B.Y, top], [half, wide, 0.01], "machine_dark")
    for k, side in enumerate((-1, 1)):
        _box(world, f"tunnel_side{k}", [mid, B.Y + side * wide, (top + 0.10) / 2], [half, 0.01, (top - 0.10) / 2], "machine_dark")
        _box(world, f"tunnel_post{k}", [x1 + 0.45, B.Y + side * (wide - 0.02), (B.TOP + 0.40) / 2], [0.02, 0.02, (B.TOP + 0.40) / 2], "steel")
    _box(world, "tunnel_lintel", [x1, B.Y, top - 0.06], [0.012, wide, 0.06], "yellow")
    for k in range(9):  # the strip curtain
        y = B.Y - B.WIDTH / 2 + (k + 0.5) * B.WIDTH / 9
        _box(world, f"tunnel_strip{k}", [x1 + 0.002, y, B.TOP + 0.16], [0.001, B.WIDTH / 18 - 0.002, 0.15], None, rgba=[0.55, 0.62, 0.60, 0.55])
    _box(world, "scanner_bar", [x1 + 0.45, B.Y, B.TOP + 0.40], [0.02, wide, 0.02], "steel")
    _box(world, "scanner", [x1 + 0.45, B.Y, B.TOP + 0.35], [0.05, 0.07, 0.035], "machine_dark")
    _box(world, "scanner_window", [x1 + 0.45, B.Y, B.TOP + 0.314], [0.035, 0.05, 0.001], "screen")
    _box(world, "tunnel_cabinet", [mid + 0.2, B.Y + wide + 0.22, 0.55], [0.30, 0.20, 0.55], "steel")
    _box(world, "tunnel_cabinet_door", [mid + 0.2, B.Y + wide + 0.01, 0.60], [0.26, 0.002, 0.42], "machine_dark")
    _box(world, "tunnel_cabinet_switch", [mid + 0.36, B.Y + wide + 0.006, 0.90], [0.02, 0.006, 0.03], "yellow")


def build(spec, world) -> None:
    _moving(spec, world)
    _marks(world)
    _frame(world)
    _bin(world)
    _tunnel(world)
