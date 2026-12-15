"""pick: what stands around the pick station. The tote conveyor that brings the stock tote, with totes waiting
on it; what lies on the packing table; shelving with stock behind the station and pallet racking along the walls.
Only the conveyor's bed under the stock tote and the things on the table are solid; the rest is out of the arm's
reach. It is the same in every episode."""

import numpy as np

from ternfield.cells.mill_scene import _cyl
from ternfield.cells.stacking_scene import KRAFT, _box, _rack

from . import layout as L

STREAM_SCENERY = 4021  # the scenery's own random stream: the same in every episode
LINE_END, LINE_START = 0.44, 3.60  # x of the tote conveyor's stop and of where it comes from
LINE_HALF = 0.33  # half the width between its side frames
ROLLER, PITCH = 0.025, 0.075
WAITING = (1.42, 2.02, 2.95)  # x of the totes that wait on the line
DOLLY = (0.30, 2.30)  # the dolly of empty totes that stands on the floor in the jobs without the belt
TOTE_COLOURS = ((0.13, 0.30, 0.58), (0.13, 0.30, 0.58), (0.35, 0.37, 0.40))
STOCK_COLOURS = (KRAFT, (0.13, 0.22, 0.40), (0.16, 0.36, 0.26), (0.80, 0.50, 0.12), (0.90, 0.90, 0.87), (0.42, 0.44, 0.47))


def _tote_line(world, rng, open_from: float | None) -> None:
    """A roller conveyor that ends at a stop in front of the robot. Its bed under the stock tote is solid. Where a
    transfer takes totes off to the left, the left side frame begins only at `open_from`."""
    top = L.TOTE_STAND
    for k in range(int((LINE_START - LINE_END) / PITCH)):
        _cyl(world, f"line_roller{k}", [LINE_END + (k + 0.5) * PITCH, 0, top - ROLLER], ROLLER, LINE_HALF - 0.004, "roller", axis="y")
    for k, side in enumerate((-1, 1)):
        y = side * (LINE_HALF + 0.015)
        start = open_from if open_from is not None and side > 0 else LINE_END
        mid, half = (start + LINE_START) / 2, (LINE_START - start) / 2
        _box(world, f"line_frame{k}", [mid, y, top - 0.045], [half, 0.015, 0.055], "steel")
        _box(world, f"line_guide{k}", [mid, y, top + 0.025], [half, 0.004, 0.012], "steel_dark")
        for j, x in enumerate(np.arange(LINE_END + 0.08, LINE_START, 0.78)):
            _box(world, f"line_leg{k}_{j}", [float(x), y, (top - 0.10) / 2], [0.02, 0.015, (top - 0.10) / 2], "steel_dark")
            _box(world, f"line_foot{k}_{j}", [float(x), y, 0.004], [0.04, 0.03, 0.004], "steel_dark")
    _box(world, "line_bed", [LINE_END + 0.30, 0, top - 0.06], [0.30, LINE_HALF + 0.03, 0.058], None, collide=True, rgba=[0, 0, 0, 0])
    _box(world, "line_stop", [LINE_END - 0.006, 0, top + 0.005], [0.006, LINE_HALF + 0.03, 0.035], "yellow", collide=True)
    _box(world, "line_sensor", [LINE_END + 0.05, -LINE_HALF - 0.04, top + 0.06], [0.015, 0.012, 0.02], "machine_dark")
    for k, (x, colour) in enumerate(zip(WAITING, TOTE_COLOURS)):
        _waiting_tote(world, rng, f"waiting{k}", x, colour)


def _tote_shell(world, name: str, x: float, y: float, z: float, colour) -> None:
    """A tote like the stock tote, drawn only: floor, four walls, the darker rim and a label plate on its end."""
    hx, hy, height = L.TOTE_OUTER[0] / 2, L.TOTE_OUTER[1] / 2, L.TOTE_OUTER[2]
    rim = [0.8 * c for c in colour]
    _box(world, f"{name}_floor", [x, y, z + 0.004], [hx, hy, 0.004], None, rgba=[*colour, 1.0])
    for side, sign in (("0", -1), ("1", 1)):
        _box(world, f"{name}_x{side}", [x + sign * (hx - 0.006), y, z + height / 2], [0.006, hy, height / 2], None, rgba=[*colour, 1.0])
        _box(world, f"{name}_y{side}", [x, y + sign * (hy - 0.006), z + height / 2], [hx - 0.012, 0.006, height / 2], None, rgba=[*colour, 1.0])
        _box(world, f"{name}_rim_x{side}", [x + sign * hx, y, z + height - 0.012], [0.004, hy + 0.004, 0.012], None, rgba=[*rim, 1.0])
        _box(world, f"{name}_rim_y{side}", [x, y + sign * hy, z + height - 0.012], [hx + 0.004, 0.004, 0.012], None, rgba=[*rim, 1.0])
    _box(world, f"{name}_plate", [x - hx - 0.005, y, z + height / 2 - 0.02], [0.001, 0.055, 0.030], "white")


def _waiting_tote(world, rng, name: str, x: float, colour) -> None:
    y, z = float(rng.uniform(-0.015, 0.015)), L.TOTE_STAND
    _tote_shell(world, name, x, y, z, colour)
    for k in range(4):  # stock in it, seen over the rim
        size = rng.uniform((0.05, 0.08, 0.05), (0.08, 0.12, 0.09))
        at = [x + float(rng.uniform(-0.09, 0.09)), y - 0.21 + 0.14 * k, z + 0.008 + size[2]]
        _box(world, f"{name}_stock{k}", at, size.tolist(), None, rgba=[*STOCK_COLOURS[int(rng.integers(len(STOCK_COLOURS)))], 1.0])


def _flat_cartons(world, rng) -> None:
    """A pallet of flat cartons in strapped bundles, behind the packing table."""
    x, y = L.TABLE[0][0] - 0.25, L.TABLE[0][1] - 1.25
    _box(world, "carton_pallet_deck", [x, y, 0.13], [0.60, 0.40, 0.012], "wood")
    for k, dx in enumerate((-0.55, 0.0, 0.55)):
        _box(world, f"carton_pallet_runner{k}", [x + dx, y, 0.06], [0.05, 0.40, 0.06], "wood_dark")
    for column, dx in enumerate((-0.29, 0.29)):
        top = 0.142
        for k in range(int(rng.integers(2, 5))):
            half = float(rng.uniform(0.035, 0.05))
            at = [x + dx + float(rng.uniform(-0.01, 0.01)), y + float(rng.uniform(-0.015, 0.015)), top + half]
            shade = np.multiply(KRAFT, rng.uniform(0.92, 1.03)).clip(0, 1)
            _box(world, f"flat_bundle{column}_{k}", at, [0.27, 0.36, half], None, rgba=[*shade, 1.0])
            for j, off in enumerate((-0.2, 0.2)):
                _box(world, f"flat_bundle{column}_{k}_strap{j}", [at[0], at[1] + off, at[2]], [0.272, 0.006, half + 0.001], "white")
            top += 2 * half + 0.002


def _on_table(world) -> None:
    """Packing things at the back of the table: a screen on a post, a label printer, a tape dispenser, flat cartons."""
    (cx, cy), (sx, sy), top = *L.TABLE, L.TABLE_TOP
    back, left = cy - sy / 2, cx - sx / 2
    _box(world, "screen_post", [cx + 0.42, back + 0.06, top + 0.20], [0.015, 0.015, 0.20], "steel_dark", collide=True)
    _box(world, "screen", [cx + 0.42, back + 0.085, top + 0.43], [0.15, 0.012, 0.10], "machine_dark", collide=True)
    _box(world, "screen_glass", [cx + 0.42, back + 0.098, top + 0.43], [0.14, 0.001, 0.09], "screen")
    for k in range(4):
        _box(world, f"screen_row{k}", [cx + 0.39, back + 0.0995, top + 0.49 - 0.035 * k], [0.09 - 0.012 * (k % 2), 0.0005, 0.007], "white")
    _box(world, "printer", [left + 0.16, back + 0.14, top + 0.075], [0.10, 0.11, 0.075], "machine_dark", collide=True)
    _box(world, "printer_slot", [left + 0.16, back + 0.251, top + 0.05], [0.06, 0.001, 0.004], "black")
    _box(world, "printer_label", [left + 0.16, back + 0.27, top + 0.049], [0.05, 0.02, 0.0005], "white")
    _box(world, "tape_base", [left + 0.42, back + 0.10, top + 0.02], [0.09, 0.035, 0.02], "steel_dark", collide=True)
    _cyl(world, "tape_roll", [left + 0.40, back + 0.10, top + 0.085], 0.055, 0.025, "tape", axis="y")
    _cyl(world, "tape_core", [left + 0.40, back + 0.10, top + 0.085], 0.038, 0.026, "wood", axis="y")
    for k in range(6):  # flat cartons on the shelf under the table
        _box(world, f"flat_carton{k}", [cx - 0.15, cy, 0.215 + 0.011 * k], [0.30, 0.25, 0.005], None, rgba=[*np.multiply(KRAFT, 0.94 + 0.02 * (k % 3)), 1.0])


def _shelving(world, rng, name: str, x: float, y0: float, bays: int, faces: int) -> None:
    """A run of static shelving along y with stock cartons and bins on it. `faces` is -1 when it is picked from -x."""
    bay, depth, height = 1.0, 0.5, 2.1
    for i in range(bays + 1):
        for k, dx in enumerate((0.0, depth)):
            _box(world, f"{name}_up{i}_{k}", [x + dx, y0 + i * bay, height / 2], [0.02, 0.02, height / 2], "rack_blue")
    front = x if faces < 0 else x + depth
    for i in range(bays):
        mid = y0 + (i + 0.5) * bay
        for level, z in enumerate((0.15, 0.55, 0.95, 1.35, 1.75)):
            _box(world, f"{name}_shelf{i}_{level}", [x + depth / 2, mid, z], [depth / 2, bay / 2, 0.012], "steel")
            _box(world, f"{name}_tag{i}_{level}", [front + faces * 0.001, mid, z], [0.001, bay / 2 - 0.03, 0.012], "white")
            at = y0 + i * bay + 0.04
            while at < y0 + (i + 1) * bay - 0.12:
                wide, tall = float(rng.uniform(0.08, 0.20)), float(rng.uniform(0.12, 0.32))
                colour = np.multiply(STOCK_COLOURS[int(rng.integers(len(STOCK_COLOURS)))], rng.uniform(0.9, 1.05)).clip(0, 1)
                if at + wide < y0 + (i + 1) * bay - 0.03 and rng.random() < 0.88:
                    _box(world, f"{name}_stock{i}_{level}_{int(at * 1000)}", [x + depth / 2, at + wide / 2, z + 0.012 + tall / 2], [depth / 2 - 0.03, wide / 2, tall / 2], None, rgba=[*colour, 1.0])
                at += wide + float(rng.uniform(0.01, 0.04))


def build(world, with_belt: bool, line_open_from: float | None = None) -> None:
    """`line_open_from`: the dwell jobs, where the take-away conveyor stands on the left in place of the dolly."""
    rng = np.random.default_rng(STREAM_SCENERY)
    _tote_line(world, rng, line_open_from)
    _on_table(world)
    _flat_cartons(world, rng)
    _shelving(world, rng, "shelf_a", 2.0, 0.75, 4, -1)
    _shelving(world, rng, "shelf_b", 2.0, -4.75, 4, -1)
    _shelving(world, rng, "shelf_c", 3.3, 0.75, 4, 1)
    _shelving(world, rng, "shelf_d", 3.3, -4.75, 4, 1)
    _rack(world, "rack_left", (-6.0, 7.6), 4)
    _rack(world, "rack_right", (-6.0, -8.7), 4)
    if not with_belt and line_open_from is None:  # where the returns belt runs in the stream jobs: a dolly of empty totes
        _box(world, "tote_dolly", [DOLLY[0], DOLLY[1], 0.16], [0.21, 0.31, 0.015], "steel_dark")
        for k, (dx, dy) in enumerate(((-0.17, -0.27), (-0.17, 0.27), (0.17, -0.27), (0.17, 0.27))):
            _cyl(world, f"tote_dolly_wheel{k}", [DOLLY[0] + dx, DOLLY[1] + dy, 0.05], 0.05, 0.015, "black", axis="y")
            _box(world, f"tote_dolly_fork{k}", [DOLLY[0] + dx, DOLLY[1] + dy, 0.12], [0.02, 0.02, 0.03], "steel")
        for k in range(3):
            _tote_shell(world, f"dolly_tote{k}", DOLLY[0], DOLLY[1], 0.175 + k * (L.TOTE_OUTER[2] - 0.02), TOTE_COLOURS[0])
