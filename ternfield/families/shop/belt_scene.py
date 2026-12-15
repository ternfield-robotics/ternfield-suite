"""shop: the outfeed belt in the MuJoCo model: frame, legs, low side guides, the belt with its lacing seam and
wear marks, the head roller, the catch bin under it, and the bandsaw the belt comes from. The frame, the guides,
the belt, the roller and the bin are solid; the saw stands out of the arm's reach."""

import math

import mujoco

from ternfield.cells.mill_scene import _cyl
from ternfield.cells.stacking_scene import _box

from . import belt as B

BOX, CYLINDER = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
SLIDE, HINGE = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
BELT_THICK = 0.006
BELT_GREEN = (0.10, 0.30, 0.22)
DRIVE_INERTIA = 1.0e4  # kg, and kg m2 on the roller: what lies on the belt does not slow it within a control period
LEGS_X = (-1.40, -0.80, -0.25, 0.30)
SAW_X = B.TAIL_X - 0.42  # middle of the saw's base


def _moving(spec, world) -> None:
    """The carrying run and the head roller: the two bodies that carry the blank."""
    half_w, mid_x = B.WIDTH / 2, (B.TAIL_X + B.HEAD_X) / 2
    top = world.add_body(name="belt", pos=[mid_x, B.Y, B.TOP - BELT_THICK / 2])
    top.add_joint(name="belt_slide", type=SLIDE, axis=[1, 0, 0], armature=DRIVE_INERTIA)
    top.add_geom(
        name="belt", type=BOX, size=[B.LENGTH / 2, half_w, BELT_THICK / 2], rgba=[*BELT_GREEN, 1.0], mass=5.0,
        friction=B.FRICTION, priority=2,
    )  # fmt: skip
    roller = world.add_body(name="belt_head", pos=[B.HEAD_X, B.Y, B.TOP - B.ROLLER_RADIUS])
    roller.add_joint(name="belt_head", type=HINGE, axis=[0, 1, 0], armature=DRIVE_INERTIA)
    roller.add_geom(
        name="belt_head", type=CYLINDER, euler=[math.pi / 2, 0, 0], size=[B.ROLLER_RADIUS, half_w, 0],
        rgba=[*BELT_GREEN, 1.0], mass=2.0, friction=B.FRICTION, priority=2,
    )  # fmt: skip
    spec.add_exclude(bodyname1="belt", bodyname2="belt_head")


def _marks(world) -> None:
    """The lacing seam and the scuffs: drawn on the belt, moved by `belt.run`."""
    world.add_geom(
        name="belt_mark0", type=BOX, pos=[0, B.Y, 0], size=[0.005, B.WIDTH / 2 - 0.002, 0.0003], rgba=[0.62, 0.63, 0.62, 1],
        contype=0, conaffinity=0,
    )  # fmt: skip
    for k, (_, across, half_long, half_wide, shade) in enumerate(B.scuffs(), start=1):
        colour = [c + shade for c in BELT_GREEN]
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
    _box(world, "belt_return", [mid_x, B.Y, B.TOP - 2 * B.ROLLER_RADIUS + 0.002], [half_len, half_w - 0.002, 0.002], None, rgba=[*BELT_GREEN, 1.0])
    _cyl(world, "belt_tail", [B.TAIL_X, B.Y, B.TOP - B.ROLLER_RADIUS], B.ROLLER_RADIUS - 0.001, half_w - 0.002, None, axis="y", rgba=[*BELT_GREEN, 1.0])
    for k, side in enumerate((-1, 1)):
        y = B.Y + side * (half_w + 0.002 + B.RAIL / 2)
        _box(world, f"belt_rail{k}", [mid_x + 0.015, y, rail_low + rail_half_z], [half_len + 0.045, B.RAIL / 2, rail_half_z], "steel", collide=True)
        _cyl(world, f"belt_bearing{k}", [B.HEAD_X, y + side * (B.RAIL / 2 + 0.004), B.TOP - B.ROLLER_RADIUS], 0.022, 0.005, "steel_dark", axis="y")
        for j, x in enumerate(LEGS_X):
            _box(world, f"belt_leg{k}_{j}", [x, y, rail_low / 2], [0.02, B.RAIL / 2, rail_low / 2], "steel_dark", collide=True)
            _box(world, f"belt_foot{k}_{j}", [x, y, 0.004], [0.04, 0.025, 0.004], "steel_dark")
    for j, x in enumerate(LEGS_X):
        _box(world, f"belt_brace{j}", [x, B.Y, 0.30], [0.012, half_w, 0.012], "steel_dark", collide=True)
    # The gear motor hangs under the frame behind the robot, with the saw's control box.
    _box(world, "belt_motor", [B.TAIL_X + 0.35, B.Y, rail_low - 0.07], [0.09, 0.06, 0.06], "machine_dark")
    _cyl(world, "belt_motor_fan", [B.TAIL_X + 0.47, B.Y, rail_low - 0.07], 0.055, 0.03, "steel_dark", axis="x")


def _bin(world) -> None:
    """The catch bin: sheet steel, open at the top, on the floor under the head roller."""
    (cx, cy), (sx, sy), height = B.BIN
    sheet = 0.003
    floor = _box(world, "catch_bin_floor", [cx, cy, 0.03], [sx / 2, sy / 2, 0.005], "steel_dark", collide=True)
    floor.solref = [0.02, 1.0]
    for name, pos, half in (
        ("x0", [cx - sx / 2 + sheet, cy, height / 2], [sheet, sy / 2, height / 2 - 0.025]),
        ("x1", [cx + sx / 2 - sheet, cy, height / 2], [sheet, sy / 2, height / 2 - 0.025]),
        ("y0", [cx, cy - sy / 2 + sheet, height / 2], [sx / 2, sheet, height / 2 - 0.025]),
        ("y1", [cx, cy + sy / 2 - sheet, height / 2], [sx / 2, sheet, height / 2 - 0.025]),
    ):
        _box(world, f"catch_bin_{name}", [pos[0], pos[1], pos[2] + 0.025], half, "steel", collide=True)
    for k, side in enumerate((-1, 1)):
        _box(world, f"catch_bin_skid{k}", [cx, cy + side * (sy / 2 - 0.04), 0.0125], [sx / 2, 0.02, 0.0125], "steel_dark")


def _saw(world) -> None:
    """A horizontal bandsaw at the belt's tail: base, vise, the bow with its two wheel covers, the bar it cuts."""
    x, y, bed = SAW_X, B.Y, B.TOP
    _box(world, "saw_base", [x, y, (bed - 0.06) / 2], [0.36, 0.42, (bed - 0.06) / 2], "machine_dark")
    _box(world, "saw_table", [x, y, bed - 0.03], [0.38, 0.44, 0.03], "steel")
    _box(world, "saw_vise_fixed", [x - 0.10, y - 0.10, bed + 0.05], [0.12, 0.02, 0.05], "steel_dark")
    _box(world, "saw_vise_moving", [x - 0.10, y + 0.10, bed + 0.05], [0.12, 0.02, 0.05], "steel_dark")
    _box(world, "saw_bow", [x + 0.12, y, bed + 0.42], [0.05, 0.52, 0.07], "rack_blue")
    for k, side in enumerate((-1, 1)):
        _cyl(world, f"saw_wheel{k}", [x + 0.12, y + side * 0.40, bed + 0.30], 0.21, 0.045, "rack_blue", axis="x")
        _box(world, f"saw_guide{k}", [x + 0.12, y + side * 0.09, bed + 0.17], [0.02, 0.015, 0.09], "steel_dark")
    _box(world, "saw_blade", [x + 0.12, y, bed + 0.095], [0.0006, 0.09, 0.017], "steel")
    _box(world, "saw_column", [x + 0.12, y - 0.58, bed + 0.25], [0.06, 0.05, 0.32], "machine_dark")
    _box(world, "saw_panel", [x + 0.30, y - 0.50, bed + 0.22], [0.08, 0.10, 0.12], "machine_dark")
    _box(world, "saw_stock", [x - 0.95, y, bed + 0.025], [1.05, 0.0375, 0.025], "aluminium")
    for j, dx in enumerate((-0.9, -1.7)):
        _box(world, f"saw_stand{j}", [x + dx, y, (bed - 0.03) / 2], [0.03, 0.16, (bed - 0.03) / 2], "steel_dark")
        _cyl(world, f"saw_stand_roller{j}", [x + dx, y, bed - 0.02], 0.02, 0.15, "steel", axis="y")


def build(spec, world) -> None:
    _moving(spec, world)
    _marks(world)
    _frame(world)
    _bin(world)
    _saw(world)
