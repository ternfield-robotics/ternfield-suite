"""fry: the fryer in the MuJoCo model, in its own frame (layout.py): the cabinet on its legs, the vat with the
basket support and the oil's surface, the flue with the basket hanger, and the controller on the front with its
display and two timer buttons. What the display shows is switched by cell.py. The oil is drawn and touches
nothing. `build` with `live=False` makes the second fryer of the line: covered, its controller dark."""

import math

import mujoco
import numpy as np

from ternfield.cells.mill_scene import _cyl
from ternfield.families.lab import prints, shapes
from ternfield.families.lab.machine import DIGIT, LCD_OFF, LCD_ON, SEGMENTS
from ternfield.cells.stacking_scene import _box
from ternfield.families.pick.packages import _material, _plate
from ternfield.general import model

from . import layout as L

BOX, CYLINDER, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH
HIDDEN = 3
TILT = math.radians(90.0 - L.PANEL_DEG)  # a frame turned by this about y has its x along the way a button goes in
PRESS = (math.cos(TILT), 0.0, -math.sin(TILT))  # into the panel
UP_SLOPE = (math.sin(TILT), 0.0, math.cos(TILT))
PANEL_MID = (L.PANEL_RUN / 2, 0.0, sum(L.PANEL_Z) / 2)
WALL = (L.CABINET[1] - 2 * L.VAT_HALF_Y) / 2  # the cabinet's side wall beside the vat
TANK_LOW = L.SUPPORT_Z - 0.020
DIGITS = 3  # m:ss
DIGIT_PITCH = 0.0120
FIELD_U = 0.045  # a side's field is this far from the display's middle
TIME_V = -0.009
MESSAGE_V = 0.011
MESSAGE_HALF = (0.030, 0.008)
DONE, BLANK = "DONE", ""
BUTTON = {side: f"button_{side}" for side in L.SIDES}
OIL = (0.36, 0.24, 0.07, 0.85)
BRUSHED = "fry_brushed"
OIL_VOLUME = "oil_volume"


def on_panel(u: float, v: float, out: float = 0.0) -> list[float]:
    """A point of the panel in the fryer frame: `u` to the right as the operator reads it, `v` up the slope from
    the panel's middle, `out` off its face."""
    return [PANEL_MID[i] + v * UP_SLOPE[i] - out * PRESS[i] + (-u if i == 1 else 0.0) for i in range(3)]


def _panel_quat() -> list[float]:
    """Of a plate lying on the panel: its x to the operator's right, its y up the slope, its z out of the face."""
    columns = np.column_stack([(0.0, -1.0, 0.0), UP_SLOPE, [-c for c in PRESS]])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, columns.flatten())
    return quat.tolist()


def side_u(side: str) -> float:
    return -1.0 if side == L.LEFT else 1.0


def grain(spec, name: str, px: int, shade) -> None:
    """A texture a material's colour is multiplied with, laid on a geom at one scale whatever its size. `shade`
    gives the px x px picture, 0 to 1. It is a flat texture and not a cube's: a cube's is laid on from a geom's
    middle and its lines run together there."""
    rng = np.random.default_rng(7)  # the same in every scene
    face = (np.clip(shade(rng, px), 0, 1) * 255).astype(np.uint8)
    texture = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=px, height=px, nchannel=3)
    texture.data = face[:, :, None].repeat(3, axis=2).tobytes()


def _brushed(rng, px: int) -> np.ndarray:
    """Brushed stainless: fine lines along one way, of several widths, and a little noise drawn out along them."""
    lines = sum(rng.normal(0, depth, (px // width, 1)).repeat(width, axis=0) for width, depth in ((1, 0.035), (4, 0.02), (16, 0.015)))  # fmt: skip
    drawn = rng.normal(0, 0.03, (px, px + 32))
    drawn = np.stack([drawn[:, k : k + px] for k in range(32)]).mean(axis=0) * 3
    return 0.93 + lines + drawn


def finished(spec, name: str, rgb, specular: float, texture: str, per_metre: float, shininess: float = 0.6) -> None:
    material = spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=shininess, texuniform=True, texrepeat=[per_metre, per_metre])  # fmt: skip
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture


def materials(spec) -> None:
    grain(spec, BRUSHED, 256, _brushed)
    finished(spec, "fry_steel", (0.80, 0.81, 0.82), 0.9, BRUSHED, 4.0, 0.7)
    finished(spec, "fry_steel_dark", (0.56, 0.57, 0.59), 0.7, BRUSHED, 4.0)
    for name, rgb, specular in (
        ("fry_black", (0.07, 0.07, 0.08), 0.3),
        ("fry_panel", (0.13, 0.14, 0.16), 0.3),
        ("fry_bezel", (0.04, 0.04, 0.05), 0.5),
        ("fry_support", (0.36, 0.33, 0.28), 0.4),
    ):
        spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=0.6)
    spec.add_material(name="fry_oil", rgba=list(OIL), specular=1.0, shininess=0.95, reflectance=0.25)
    for text in (DONE, BLANK):
        _material(
            spec, f"fry_message_{text.lower()}", prints.message(text, MESSAGE_HALF[0] * 2000, MESSAGE_HALF[1] * 2000)
        )
    _plate(spec, "fry_message", *MESSAGE_HALF)


def _cabinet(body, name: str) -> None:
    depth, width = L.CABINET
    hy = width / 2
    solid = {"collide": True, "friction": L.STEEL_FRICTION}
    front = 0.020  # the door stands back from the panel's foot
    _box(body, f"{name}_body", [(front + depth) / 2, 0, (L.LEGS + TANK_LOW) / 2], [(depth - front) / 2, hy, (TANK_LOW - L.LEGS) / 2], "fry_steel", **solid)  # fmt: skip
    for k, (x, side) in enumerate((x, side) for x in (0.07, depth - 0.07) for side in (-1, 1)):
        _cyl(body, f"{name}_leg{k}", [x, side * (hy - 0.05), L.LEGS / 2], 0.022, L.LEGS / 2, "fry_steel_dark")
    # The door: its outline and its pull, and the maker's plate.
    low, high = L.LEGS + 0.02, TANK_LOW - 0.02
    for k, (y, half_y, z, half_z) in enumerate(
        ((0, hy - 0.015, low, 0.0015), (0, hy - 0.015, high, 0.0015), (hy - 0.015, 0.0015, (low + high) / 2, (high - low) / 2), (-hy + 0.015, 0.0015, (low + high) / 2, (high - low) / 2))
    ):  # fmt: skip
        _box(body, f"{name}_door_line{k}", [front - 0.0005, y, z], [0.001, half_y, half_z], "fry_steel_dark")
    _box(body, f"{name}_door_pull", [front - 0.014, 0, high - 0.06], [0.006, 0.09, 0.008], "fry_steel_dark")
    # The upper part: the deck before the vat, the tank's walls, the strip behind the vat, the flue.
    x0, x1 = L.VAT_X
    upper = (TANK_LOW + L.RIM) / 2, (L.RIM - TANK_LOW) / 2
    _box(
        body,
        f"{name}_deck",
        [(L.PANEL_RUN + x0) / 2, 0, upper[0]],
        [(x0 - L.PANEL_RUN) / 2, hy, upper[1]],
        "fry_steel",
        **solid,
    )
    _box(
        body,
        f"{name}_strip",
        [(x1 + L.FLUE_X) / 2, 0, upper[0]],
        [(L.FLUE_X - x1) / 2, hy, upper[1]],
        "fry_steel",
        **solid,
    )
    for k, side in enumerate((1, -1)):
        _box(body, f"{name}_wall{k}", [(x0 + x1) / 2, side * (hy - WALL / 2), upper[0]], [(x1 - x0) / 2, WALL / 2, upper[1]], "fry_steel", **solid)  # fmt: skip
    _box(body, f"{name}_flue", [(L.FLUE_X + depth) / 2, 0, (TANK_LOW + L.FLUE_TOP) / 2], [(depth - L.FLUE_X) / 2, hy, (L.FLUE_TOP - TANK_LOW) / 2], "fry_steel", **solid)  # fmt: skip
    _box(body, f"{name}_flue_mouth", [(L.FLUE_X + depth) / 2 + 0.01, 0, L.FLUE_TOP + 0.0005], [(depth - L.FLUE_X) / 2 - 0.03, hy - 0.03, 0.001], "fry_black")  # fmt: skip
    # The panel: a slab leaning back, with cheeks either side.
    slab = 0.006
    _box(body, f"{name}_panel", [PANEL_MID[i] + slab * PRESS[i] for i in range(3)], [slab, hy, L.PANEL_LENGTH / 2], "fry_panel", euler=[0, TILT, 0], **solid)  # fmt: skip
    _box(body, f"{name}_panel_back", [(front + L.PANEL_RUN) / 2 + 0.012, 0, (TANK_LOW + L.PANEL_Z[1]) / 2], [(L.PANEL_RUN - front) / 2, hy - 0.001, (L.PANEL_Z[1] - TANK_LOW) / 2], "fry_steel_dark")  # fmt: skip
    # The hanger: a plate on two brackets from the flue; its upper edge is the rail.
    _box(body, f"{name}_hanger", [L.HANGER_X + L.HANGER_THICK / 2, 0, (L.RIM + L.RAIL_Z) / 2], [L.HANGER_THICK / 2, L.VAT_HALF_Y, (L.RAIL_Z - L.RIM) / 2], "fry_steel_dark", **solid)  # fmt: skip
    for k, side in enumerate((1, -1)):
        _box(body, f"{name}_hanger_bracket{k}", [(L.HANGER_X + L.FLUE_X) / 2, side * (L.VAT_HALF_Y - 0.004), L.RIM + 0.10], [(L.FLUE_X - L.HANGER_X) / 2, 0.004, 0.06], "fry_steel_dark", **solid)  # fmt: skip


def _vat(body) -> None:
    x0, x1 = L.VAT_X
    mid, half = (x0 + x1) / 2, (x1 - x0) / 2
    _box(body, "vat_support", [mid, 0, (TANK_LOW + L.SUPPORT_Z) / 2], [half, L.VAT_HALF_Y, (L.SUPPORT_Z - TANK_LOW) / 2], "fry_support", collide=True, friction=L.STEEL_FRICTION)  # fmt: skip
    for k in range(9):  # the support's bars, as drawn
        _box(
            body,
            f"vat_support_bar{k}",
            [x0 + (k + 0.5) * 2 * half / 9, 0, L.SUPPORT_Z],
            [0.004, L.VAT_HALF_Y, 0.0015],
            "fry_steel_dark",
        )
    oil = [mid, 0, (L.SUPPORT_Z + L.OIL_Z) / 2], [half, L.VAT_HALF_Y, (L.OIL_Z - L.SUPPORT_Z) / 2]
    _box(body, "oil", *oil, "fry_oil")
    _box(body, OIL_VOLUME, *oil, None, group=HIDDEN)


def _cover(body, name: str) -> None:
    x0, x1 = L.VAT_X
    _box(
        body,
        f"{name}_cover",
        [(x0 + x1) / 2, 0, L.RIM + 0.006],
        [(x1 - x0) / 2 + 0.012, L.VAT_HALF_Y + 0.012, 0.006],
        "fry_steel",
        collide=True,
    )
    _box(
        body,
        f"{name}_cover_pull",
        [(x0 + x1) / 2, 0, L.RIM + 0.022],
        [0.012, 0.06, 0.010],
        "fry_steel_dark",
        collide=True,
    )


def _display(spec, body, name: str, live: bool) -> None:
    quat = _panel_quat()
    seen = {"contype": 0, "conaffinity": 0}
    hu, hv = L.DISPLAY_HALF
    body.add_geom(name=f"{name}_bezel", type=BOX, pos=on_panel(0, 0, 0.0005), quat=quat, size=[hu + 0.004, hv + 0.004, 0.0005], material="fry_bezel", **seen)  # fmt: skip
    body.add_geom(name=f"{name}_display", type=BOX, pos=on_panel(0, 0, 0.0012), quat=quat, size=[hu, hv, 0.0003], rgba=LCD_OFF if live else (0.10, 0.12, 0.10, 1.0), **seen)  # fmt: skip
    if not live:
        return
    body.add_geom(name="display_divider", type=BOX, pos=on_panel(0, 0, 0.0015), quat=quat, size=[0.0006, hv, 0.0002], rgba=LCD_ON, **seen)  # fmt: skip
    w, h, stroke = DIGIT
    for side in L.SIDES:
        u0 = side_u(side) * FIELD_U
        body.add_geom(name=f"message_{side}", type=MESH, meshname="fry_message", material="fry_message_", pos=on_panel(u0, MESSAGE_V, 0.0015), quat=quat, **seen)  # fmt: skip
        for digit in range(DIGITS):
            left = u0 + (digit - DIGITS / 2) * DIGIT_PITCH + (DIGIT_PITCH - w) / 2 + (0.003 if digit >= 1 else -0.003)
            for k, (su, sv, across) in enumerate(SEGMENTS):
                size = [w / 2 - stroke / 2, stroke / 2, 0.0002] if across else [stroke / 2, h / 4 - stroke / 2, 0.0002]
                body.add_geom(name=f"digit_{side}{digit}_{k}", type=BOX, pos=on_panel(left + su * w, TIME_V - h / 2 + sv * h, 0.0017), quat=quat, size=size, rgba=LCD_OFF, **seen)  # fmt: skip
        colon_u = u0 - DIGITS / 2 * DIGIT_PITCH + DIGIT_PITCH
        for k, v in enumerate((-0.003, 0.003)):
            body.add_geom(name=f"colon_{side}{k}", type=BOX, pos=on_panel(colon_u, TIME_V + v, 0.0017), quat=quat, size=[stroke / 2, stroke / 2, 0.0002], rgba=LCD_ON, **seen)  # fmt: skip


def _buttons(spec, body, name: str, live: bool) -> None:
    quat = _panel_quat()
    for side in L.SIDES:
        u = side_u(side) * L.BUTTON_Y
        shapes.sticker(spec, body, f"{name}_legend_{side}", prints.plate(side.upper(), 34, 10, (236, 236, 230)), (0.017, 0.005), on_panel(u, -0.030, 0.0004), quat)  # fmt: skip
        body.add_geom(name=f"{name}_collar_{side}", type=CYLINDER, pos=on_panel(u, 0.0, 0.001), quat=quat, size=[L.BUTTON_RADIUS + 0.004, 0.001, 0], rgba=[0.75, 0.76, 0.77, 1], contype=0, conaffinity=0)  # fmt: skip
        cap = {"type": CYLINDER, "pos": [L.BUTTON_PROUD / 2, 0, 0], "euler": [0, math.pi / 2, 0], "size": [L.BUTTON_RADIUS, L.BUTTON_PROUD / 2, 0], "rgba": [0.92, 0.72, 0.10, 1.0]}  # fmt: skip
        if not live:
            body.add_geom(name=f"{name}_{BUTTON[side]}", pos=on_panel(u, 0.0, L.BUTTON_PROUD / 2), quat=quat, type=CYLINDER, size=[L.BUTTON_RADIUS, L.BUTTON_PROUD / 2, 0], rgba=cap["rgba"])  # fmt: skip
            continue
        button = body.add_body(name=BUTTON[side], pos=on_panel(u, 0.0, L.BUTTON_PROUD), euler=[0, TILT, 0])
        button.add_joint(
            name=BUTTON[side], type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, L.BUTTON_TRAVEL], limited=True,
            stiffness=L.BUTTON_SPRING, springref=-L.BUTTON_PRELOAD, damping=8.0, armature=0.02,
        )  # fmt: skip
        button.add_geom(name=BUTTON[side], mass=0.05, contype=model.ROBOT_BIT, conaffinity=0, **cap)


def build(spec, world, name: str = "fryer", origin=L.FRYER, live: bool = True) -> None:
    body = world.add_body(name=name, pos=[origin[0], origin[1], 0.0])
    _cabinet(body, name)
    if live:
        _vat(body)
    else:
        _cover(body, name)
    _display(spec, body, name, live)
    _buttons(spec, body, name, live)
    shapes.sticker(spec, body, f"{name}_maker", prints.plate("FRYLINE 45\n350 F", 90, 30, (228, 230, 232), border=False), (0.045, 0.015), [0.0195, 0.0, TANK_LOW - 0.07], [0.5, 0.5, -0.5, -0.5])  # fmt: skip
