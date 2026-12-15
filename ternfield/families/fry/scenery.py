"""fry: the kitchen around the fry station: quarry-tile floor with a rubber mat, the tiled wall behind the line,
the exhaust hood, the holding counter with its heat lamp, the second fryer, the cook chart and the clock on the
wall. None of it moves. What the arm could reach is solid."""

import mujoco
import numpy as np
from PIL import Image

from ternfield.cells.mill_scene import _cyl
from ternfield.families.lab import prints, shapes
from ternfield.cells.stacking_scene import _box
from ternfield.families.pick.packages import _material, _plate, _skin

from . import fryer
from . import layout as L

PLANE = mujoco.mjtGeom.mjGEOM_PLANE
CEILING = 2.70
HOOD_Z = (2.05, 2.45)
HOOD_X = (L.FRYER[0] - 0.04, L.WALL_X)
HOOD_Y = (-1.05, 0.72)
ON_WALL = [0.5, 0.5, -0.5, -0.5]  # a plate on the wall behind the line, read from the robot's side
CHART = ("NUGGETS 3 to 4 MIN", "TENDERS 5 to 6 MIN", "DRAIN 5 to 10 S", f"{L.OIL_F} F")
CHART_HALF = (0.26, 0.16)
CHART_AT = (-0.60, 1.07)  # world y and z of its middle
LAMP_X = L.FRYER[0] + 0.46
MAT = ((-0.45, L.FRYER[0] - 0.04), (-0.75, 0.75), 0.012)


def _tiles(spec, name: str, tile, grout, across: int, up: int, px: int = 24, repeat=(1, 1)) -> None:
    """A material of `across` x `up` tiles, each a shade of its own, with grout between."""
    rng = np.random.default_rng(11)  # the same in every scene
    shade = rng.normal(0, 4, (up, across, 1)).repeat(px, axis=0).repeat(px, axis=1)
    data = np.clip(np.array(tile) + shade, 0, 255).astype(np.uint8)
    for k in range(2):
        data[k::px, :, :] = grout
        data[:, k::px, :] = grout
    texture = spec.add_texture(
        name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=across * px, height=up * px, nchannel=3
    )
    texture.data = data.tobytes()
    material = spec.add_material(name=name, texrepeat=list(repeat), specular=0.3, shininess=0.5)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name


def materials(spec) -> None:
    _tiles(spec, "fry_floor", (118, 104, 96), (70, 66, 64), 8, 8, repeat=(10, 10))  # quarry tile, 150 mm
    _tiles(spec, "fry_wall", (236, 236, 230), (150, 150, 146), 48, 16)  # 150 mm, white
    for name, rgb, specular in (
        ("fry_mat", (0.06, 0.06, 0.07), 0.05),
        ("fry_ceiling", (0.93, 0.93, 0.92), 0.0),
        ("fry_paint", (0.88, 0.88, 0.84), 0.05),
        ("fry_rod", (0.12, 0.12, 0.13), 0.2),
    ):
        spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=0.4)
    spec.add_material(name="fry_lamp_glow", rgba=[1.0, 0.62, 0.25, 1.0], emission=0.9)


def chart() -> Image.Image:
    """The cook chart: a heading and the four lines, in capitals a camera across the station can read."""
    return prints.plate("\n".join(CHART), CHART_HALF[0] * 2000, CHART_HALF[1] * 2000)


def room(spec, world) -> None:
    world.add_geom(name="floor", type=PLANE, size=[6, 6, 0.1], material="fry_floor")
    x = L.WALL_X
    # The wall behind the line: tiled to the hood's upper edge, painted above.
    _box(world, "wall_line", [x + 0.05, 0, CEILING / 2], [0.05, 4.0, CEILING / 2], "fry_paint", collide=True)
    _plate(spec, "fry_wall", 3.6, HOOD_Z[1] / 2)
    _skin(world, "wall_tiles", "fry_wall", [x - 0.003, 0, HOOD_Z[1] / 2], ON_WALL)
    _box(world, "wall_left", [-1.0, 3.6, CEILING / 2], [2.6, 0.05, CEILING / 2], "fry_paint")
    _box(world, "wall_right", [-1.0, -3.6, CEILING / 2], [2.6, 0.05, CEILING / 2], "fry_paint")
    _box(world, "wall_back", [-3.2, 0, CEILING / 2], [0.05, 3.6, CEILING / 2], "fry_paint")
    _box(world, "ceiling", [-1.0, 0, CEILING + 0.02], [2.6, 3.6, 0.02], "fry_ceiling")
    for k, y in enumerate((-1.8, 0.0, 1.8)):
        _box(world, f"ceiling_lamp{k}", [-0.4, y, CEILING - 0.005], [0.30, 0.60, 0.005], "lamp")
    (x0, x1), (y0, y1), thick = MAT
    _box(
        world,
        "floor_mat",
        [(x0 + x1) / 2, (y0 + y1) / 2, thick / 2],
        [(x1 - x0) / 2, (y1 - y0) / 2, thick / 2],
        "fry_mat",
    )
    # The exhaust hood over the line.
    (hx0, hx1), (hy0, hy1), (hz0, hz1) = HOOD_X, HOOD_Y, HOOD_Z
    _box(world, "hood", [(hx0 + hx1) / 2, (hy0 + hy1) / 2, (hz0 + hz1) / 2], [(hx1 - hx0) / 2, (hy1 - hy0) / 2, (hz1 - hz0) / 2], "fry_steel", collide=True)  # fmt: skip
    _box(world, "hood_filters", [(hx0 + hx1) / 2 + 0.1, (hy0 + hy1) / 2, hz0 - 0.001], [(hx1 - hx0) / 2 - 0.15, (hy1 - hy0) / 2 - 0.05, 0.001], "fry_steel_dark")  # fmt: skip
    # Its duct to the ceiling and the lip round its lower edge: seen, not touched.
    _box(world, "hood_duct", [hx1 - 0.22, (hy0 + hy1) / 2, (hz1 + CEILING) / 2], [0.18, 0.25, (CEILING - hz1) / 2], "fry_steel")  # fmt: skip
    _box(world, "hood_lip", [hx0 - 0.004, (hy0 + hy1) / 2, hz0 + 0.03], [0.004, (hy1 - hy0) / 2 + 0.004, 0.03], "fry_steel_dark")  # fmt: skip
    for camera in L.CAMERAS:  # each fixed camera hangs on a rod from the ceiling
        cx, cy, cz = np.add(camera.position, L.BASE) - 0.03 * camera.rotation()[:, 2]
        _cyl(world, f"{camera.name}_rod", [cx, cy, (cz + CEILING) / 2], 0.010, (CEILING - cz) / 2, "fry_rod")


def station(spec, world) -> None:
    """The holding counter: a stainless table against the wall with an upstand, an undershelf, and the heat lamp
    on two arms from the wall."""
    (x0, x1), (y0, y1), top = L.COUNTER_X, L.COUNTER_Y, L.COUNTER_TOP
    mid = [(x0 + x1) / 2, (y0 + y1) / 2]
    half = [(x1 - x0) / 2, (y1 - y0) / 2]
    solid = {"collide": True, "friction": L.STEEL_FRICTION}
    _box(world, "counter_top", [*mid, top - 0.02], [*half, 0.02], "fry_steel", **solid)
    _box(world, "counter_upstand", [x1 - 0.01, mid[1], top + 0.06], [0.01, half[1], 0.06], "fry_steel", **solid)
    _box(world, "counter_shelf", [*mid, 0.30], [half[0] - 0.03, half[1] - 0.03, 0.012], "fry_steel", **solid)
    for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _box(world, f"counter_leg{k}", [mid[0] + sx * (half[0] - 0.03), mid[1] + sy * (half[1] - 0.03), (top - 0.04) / 2], [0.02, 0.02, (top - 0.04) / 2], "fry_steel_dark", **solid)  # fmt: skip
    z = L.LAMP_Z
    _box(world, "heat_lamp", [LAMP_X, mid[1], z + 0.035], [0.075, half[1] - 0.02, 0.035], "fry_steel", collide=True)
    _box(world, "heat_lamp_glow", [LAMP_X, mid[1], z + 0.001], [0.045, half[1] - 0.06, 0.002], "fry_lamp_glow")
    for k, side in enumerate((1, -1)):
        y = mid[1] + side * (half[1] - 0.05)
        _box(world, f"heat_lamp_arm{k}", [(LAMP_X + L.WALL_X) / 2, y, z + 0.05], [(L.WALL_X - LAMP_X) / 2, 0.012, 0.012], "fry_steel_dark", collide=True)  # fmt: skip
    # On the shelf under the counter: boxes of frozen product; on the counter's far end: a stack of spare pans.
    for k, y in enumerate((-0.42, -0.78)):
        _box(world, f"carton{k}", [mid[0], y, 0.312 + 0.11], [0.20, 0.15, 0.11], "bench", collide=True)
    _material(spec, "fry_chart", chart())
    _plate(spec, "fry_chart", *CHART_HALF)
    _box(
        world,
        "chart_board",
        [L.WALL_X - 0.008, CHART_AT[0], CHART_AT[1]],
        [0.004, CHART_HALF[0] + 0.012, CHART_HALF[1] + 0.012],
        "fry_steel_dark",
    )
    _skin(world, "fry_chart", "fry_chart", [L.WALL_X - 0.0125, CHART_AT[0], CHART_AT[1]], ON_WALL)


def things(spec, world) -> None:
    fryer.build(spec, world, "fryer2", L.SPARE_FRYER, live=False)
    # the wall clock, over the second fryer
    y, z = L.SPARE_FRYER[1] + 0.25, 1.70
    _cyl(world, "clock_rim", [L.WALL_X - 0.012, y, z], 0.150, 0.012, "fry_rod", axis="x")
    _material(spec, "clock_face", prints.clock_face(140, 11, 40))
    _plate(spec, "clock_face", 0.140, 0.140)
    _skin(world, "clock_face", "clock_face", [L.WALL_X - 0.0245, y, z], ON_WALL)
    # a filter-powder tub and a skimmer's hook rail are left out: nothing stands where the arm works
    shapes.sticker(spec, world, "hot_oil_sign", prints.plate("CAUTION\nHOT OIL", 160, 70, (244, 208, 40)), (0.08, 0.035), [L.WALL_X - 0.0045, 0.0, 1.45], ON_WALL)  # fmt: skip
