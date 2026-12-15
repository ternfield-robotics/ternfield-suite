"""lab: the room around the workplace: floor, walls, the casework under the bench and the cupboards on the wall,
and what stands about on a specimen-processing bench. None of it moves. What the arm could reach is solid."""

import mujoco
import numpy as np

from ternfield.cells.mill_scene import _cyl
from ternfield.cells.stacking_scene import _box
from ternfield.families.pick.packages import _material, _plate, _skin

from . import layout as L
from . import prints, shapes

PLANE = mujoco.mjtGeom.mjGEOM_PLANE
PLAIN = {
    "lab_housing": ((0.90, 0.91, 0.92), 0.35),
    "lab_housing_dark": ((0.30, 0.32, 0.35), 0.2),
    "lab_panel": ((0.17, 0.19, 0.22), 0.3),
    "lab_bezel": ((0.05, 0.05, 0.06), 0.5),
    "lab_bowl": ((0.74, 0.76, 0.78), 0.8),
    "lab_rotor": ((0.24, 0.25, 0.27), 0.5),
    "lab_knob": ((0.80, 0.82, 0.84), 0.9),
    "lab_holder": ((0.82, 0.84, 0.86), 0.7),
    "lab_top": ((0.13, 0.14, 0.15), 0.35),  # epoxy resin
    "lab_casework": ((0.86, 0.88, 0.89), 0.15),
    "lab_kick": ((0.10, 0.10, 0.11), 0.1),
    "lab_wall": ((0.90, 0.91, 0.88), 0.05),
    "lab_ceiling": ((0.95, 0.95, 0.94), 0.0),
    "lab_handle": ((0.70, 0.71, 0.72), 0.8),
    "lab_sharps": ((0.95, 0.80, 0.10), 0.3),  # yellow: red in a scene is kept for what has failed
    "lab_sharps_lid": ((0.93, 0.93, 0.90), 0.3),
    "lab_card": ((0.62, 0.48, 0.34), 0.05),
    "lab_screen": ((0.07, 0.09, 0.12), 0.7),
    "lab_plastic": ((0.93, 0.93, 0.92), 0.4),
    "lab_blue": ((0.30, 0.50, 0.78), 0.3),
}
CUPBOARD_Z, CUPBOARD_DEPTH = (1.50, 2.15), 0.33
DOOR = 0.50  # width of a casework door
CEILING = 2.70


def materials(spec) -> None:
    for name, (rgb, specular) in PLAIN.items():
        spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=0.5)
    spec.add_material(name="lab_lid", rgba=[0.28, 0.33, 0.40, 1.0], specular=0.6, shininess=0.8)
    spec.add_material(name="lab_port", rgba=[0.55, 0.68, 0.76, 0.45], specular=0.9, shininess=0.9)
    rng = np.random.default_rng(7)  # the floor's speckle: the same in every scene
    speckle = np.clip(
        np.array([196, 200, 198]) + rng.normal(0, 9, (256, 256, 1)) + rng.normal(0, 3, (256, 256, 3)), 0, 255
    )
    data = speckle.astype(np.uint8)
    data[:2, :, :] = data[:, :2, :] = 172  # the seams of the tiles
    texture = spec.add_texture(name="lab_floor", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256, nchannel=3)
    texture.data = data.tobytes()
    floor = spec.add_material(name="lab_floor", texrepeat=[20, 20], specular=0.25, shininess=0.4)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lab_floor"


ON_WALL = [0.5, 0.5, -0.5, -0.5]  # a plate on the wall behind the bench, read from the robot's side
FACING_ROBOT = ON_WALL


def room(world) -> None:
    world.add_geom(name="floor", type=PLANE, size=[6, 6, 0.1], material="lab_floor")
    x = L.WALL_X
    _box(world, "wall_bench", [x + 0.05, 0, CEILING / 2], [0.05, 4.0, CEILING / 2], "lab_wall", collide=True)
    _box(world, "wall_left", [-1.0, 3.6, CEILING / 2], [2.2, 0.05, CEILING / 2], "lab_wall")
    _box(world, "wall_right", [-1.0, -3.6, CEILING / 2], [2.2, 0.05, CEILING / 2], "lab_wall")
    _box(world, "wall_back", [-3.2, 0, CEILING / 2], [0.05, 3.6, CEILING / 2], "lab_wall")
    _box(world, "ceiling", [-1.0, 0, CEILING + 0.02], [2.2, 3.6, 0.02], "lab_ceiling")
    for k, y in enumerate((-1.8, 0.0, 1.8)):
        _box(world, f"ceiling_lamp{k}", [-0.2, y, CEILING - 0.005], [0.30, 0.60, 0.005], "lamp")
    _box(world, "skirting", [x - 0.006, 0, 0.05], [0.006, 3.5, 0.05], "lab_kick")
    for camera in L.CAMERAS:  # each fixed camera hangs on a rod from the ceiling
        x, y, z = np.add(camera.position, L.BASE) - 0.03 * camera.rotation()[:, 2]
        _cyl(world, f"{camera.name}_rod", [x, y, (z + CEILING) / 2], 0.010, (CEILING - z) / 2, "lab_kick")


def bench(world) -> None:
    (x0, x1), (y0, y1), top = L.BENCH_X, L.BENCH_Y, L.BENCH_TOP
    mid_y, half_y = (y0 + y1) / 2, (y1 - y0) / 2
    _box(
        world,
        "bench_top",
        [(x0 + x1) / 2, mid_y, top - L.BENCH_SLAB / 2],
        [(x1 - x0) / 2, half_y, L.BENCH_SLAB / 2],
        "lab_top",
        collide=True,
        friction=[0.5, 0.005, 0.0001],
    )
    _box(
        world,
        "bench_splash",
        [x1 - 0.010, mid_y, top + L.SPLASH_HEIGHT / 2],
        [0.010, half_y, L.SPLASH_HEIGHT / 2],
        "lab_top",
        collide=True,
    )
    front = x0 + 0.025  # the casework stands back from the top's edge
    low = 0.10
    _box(
        world,
        "casework",
        [(front + x1) / 2, mid_y, (low + top - L.BENCH_SLAB) / 2],
        [(x1 - front) / 2, half_y - 0.01, (top - L.BENCH_SLAB - low) / 2],
        "lab_casework",
        collide=True,
    )
    _box(
        world,
        "casework_kick",
        [(front + 0.06 + x1) / 2, mid_y, low / 2],
        [(x1 - front - 0.06) / 2, half_y - 0.01, low / 2],
        "lab_kick",
    )
    doors = round((y1 - y0) / DOOR)
    for k in range(doors + 1):  # the gaps between the doors, and under the drawers
        y = y0 + 0.01 + k * (y1 - y0 - 0.02) / doors
        _box(
            world,
            f"casework_gap{k}",
            [front - 0.0005, y, (low + top - L.BENCH_SLAB) / 2],
            [0.001, 0.0015, (top - L.BENCH_SLAB - low) / 2],
            "lab_kick",
        )
        if k < doors:
            mid = y + (y1 - y0 - 0.02) / doors / 2
            _box(world, f"casework_pull{k}", [front - 0.012, mid, 0.69], [0.005, 0.06, 0.005], "lab_handle")
            _box(world, f"casework_drawer_pull{k}", [front - 0.012, mid, 0.80], [0.005, 0.06, 0.005], "lab_handle")
    _box(world, "casework_drawer_line", [front - 0.0005, mid_y, 0.735], [0.001, half_y - 0.01, 0.0015], "lab_kick")


def _cupboard(world, name: str, y0: float, y1: float) -> None:
    x1, (z0, z1) = L.WALL_X, CUPBOARD_Z
    x0 = x1 - CUPBOARD_DEPTH
    _box(
        world,
        name,
        [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
        [(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2],
        "lab_casework",
        collide=True,
    )
    doors = max(1, round((y1 - y0) / DOOR))
    for k in range(1, doors):
        _box(
            world,
            f"{name}_gap{k}",
            [x0 - 0.0005, y0 + k * (y1 - y0) / doors, (z0 + z1) / 2],
            [0.001, 0.0015, (z1 - z0) / 2],
            "lab_kick",
        )
    for k in range(doors):
        side = 1 if k % 2 == 0 else -1  # pulls of a pair of doors meet in the middle
        y = y0 + (k + 0.5) * (y1 - y0) / doors + side * ((y1 - y0) / doors / 2 - 0.04)
        _box(world, f"{name}_pull{k}", [x0 - 0.012, y, z0 + 0.10], [0.005, 0.005, 0.06], "lab_handle")


def things(spec, world) -> None:
    """What stands about: all of it right or left of where the work is done."""
    top, wall = L.BENCH_TOP, L.WALL_X - 0.020
    _cupboard(world, "cupboard_right", -1.25, -0.62)
    _cupboard(world, "cupboard_left", 0.95, 1.25)
    # sharps container, yellow, at the right end
    _box(world, "sharps", [0.90, -0.95, top + 0.10], [0.085, 0.075, 0.10], "lab_sharps", collide=True)
    _box(world, "sharps_lid", [0.90, -0.95, top + 0.21], [0.090, 0.080, 0.012], "lab_sharps_lid", collide=True)
    _box(world, "sharps_slot", [0.885, -0.95, top + 0.2225], [0.030, 0.050, 0.0006], "lab_kick")
    shapes.sticker(
        spec,
        world,
        "sharps_label",
        prints.plate("SHARPS\nBIOHAZARD", 90, 50, (250, 250, 246)),
        (0.045, 0.025),
        [0.815 - 0.0002, -0.95, top + 0.10],
        FACING_ROBOT,
    )
    # boxes of gloves, one on the other
    for k, size in enumerate(("M", "L")):
        z = top + 0.035 + 0.070 * k
        _box(
            world,
            f"gloves{k}",
            [0.96, -0.66, z],
            [0.062, 0.120, 0.035],
            "lab_blue" if k else "lab_plastic",
            collide=True,
        )
        shapes.sticker(
            spec,
            world,
            f"gloves_label{k}",
            prints.plate(f"NITRILE EXAM GLOVES\nSIZE {size}   100 PCS", 180, 46, border=False),
            (0.090, 0.023),
            [0.898 - 0.0002, -0.66, z],
            FACING_ROBOT,
        )
    # hand sanitizer with a pump, and a bench timer
    _cyl(world, "sanitizer", [0.97, -0.40, top + 0.075], 0.032, 0.075, "lab_plastic")
    _cyl(world, "sanitizer_neck", [0.97, -0.40, top + 0.165], 0.010, 0.015, "lab_plastic")
    _box(world, "sanitizer_pump", [0.955, -0.40, top + 0.185], [0.028, 0.008, 0.005], "lab_plastic")
    _box(world, "sanitizer_solid", [0.97, -0.40, top + 0.095], [0.032, 0.032, 0.095], None, collide=True, group=3)
    shapes.sticker(
        spec,
        world,
        "sanitizer_label",
        prints.plate("HAND\nSANITIZER", 40, 50, (214, 232, 244), border=False),
        (0.020, 0.025),
        [0.938 - 0.0004, -0.40, top + 0.075],
        FACING_ROBOT,
    )
    _box(
        world,
        "timer",
        [0.99, 0.52, top + 0.035],
        [0.012, 0.040, 0.035],
        "lab_plastic",
        collide=True,
        euler=[0, -0.25, 0],
    )
    _box(world, "timer_face", [0.976, 0.52, top + 0.045], [0.0005, 0.030, 0.014], "lab_screen", euler=[0, -0.25, 0])
    # the bench's computer at the left end
    _box(world, "monitor_foot", [0.93, 0.98, top + 0.006], [0.09, 0.11, 0.006], "lab_kick", collide=True)
    _box(world, "monitor_neck", [0.97, 0.98, top + 0.10], [0.012, 0.025, 0.10], "lab_kick")
    _box(world, "monitor", [0.95, 0.98, top + 0.27], [0.012, 0.27, 0.165], "lab_kick", collide=True)
    _box(world, "monitor_screen", [0.9375, 0.98, top + 0.275], [0.0005, 0.26, 0.15], "lab_screen")
    _box(world, "keyboard", [0.62, 0.98, top + 0.010], [0.065, 0.215, 0.010], "lab_plastic", collide=True)
    _box(world, "keyboard_keys", [0.62, 0.98, top + 0.0205], [0.055, 0.205, 0.0006], "lab_housing_dark")
    # a clipboard with the pick-up log, a socket strip, the wall clock
    _box(
        world,
        "clipboard",
        [0.50, -0.88, top + 0.003],
        [0.115, 0.160, 0.003],
        "lab_card",
        collide=True,
        euler=[0, 0, 0.12],
    )
    _box(world, "clipboard_paper", [0.505, -0.88, top + 0.0065], [0.100, 0.145, 0.0006], "white", euler=[0, 0, 0.12])
    _box(world, "clipboard_clip", [0.50, -0.727, top + 0.010], [0.012, 0.045, 0.004], "lab_handle", euler=[0, 0, 0.12])
    for k, y in enumerate((-0.30, 0.62)):
        _box(world, f"socket{k}", [wall - 0.004, y, top + 0.24], [0.004, 0.075, 0.040], "lab_plastic")
        for j, dy in enumerate((-0.035, 0.035)):
            _box(world, f"socket{k}_{j}", [wall - 0.0085, y + dy, top + 0.24], [0.0005, 0.015, 0.012], "lab_casework")
    _cyl(world, "clock_rim", [L.WALL_X - 0.012, 0.30, 1.95], 0.150, 0.012, "lab_kick", axis="x")
    _material(spec, "clock_face", prints.clock_face(140, 8, 52))
    _plate(spec, "clock_face", 0.140, 0.140)
    _skin(world, "clock_face", "clock_face", [L.WALL_X - 0.0245, 0.30, 1.95], ON_WALL)
    shapes.sticker(
        spec,
        world,
        "notice",
        prints.plate("SERUM TUBES\nCLOT 30 MIN   SPIN 10 MIN\nSEPARATE WITHIN 2 H", 260, 110),
        (0.130, 0.055),
        [wall - 0.0002, -0.20, 1.32],
        ON_WALL,
    )
