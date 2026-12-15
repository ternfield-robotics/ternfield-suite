"""shop: the MuJoCo model. The machine shop of cnc_tend as the setting, with the general interface's robot
(ternfield/general), a door that is slid by hand, a button station, trays a seed has shifted, and the three
cameras."""

import math

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ternfield.cells import mill_layout as C
from ternfield.cells import mill_scene as cnc
from ternfield.cells.stacking_scene import _box
from ternfield.general import cameras, model

from . import belt_scene
from . import layout as L

BOX, CYLINDER = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
LEGEND_PX = (288, 192)
FACING_ROBOT = [0.5, 0.5, -0.5, -0.5]  # a plate whose face looks along -x, its own x along -y and its y up


def _robot_only(geom) -> None:
    """The part meets the robot and nothing else, so it cannot jam on the machine's sheet metal."""
    geom.contype, geom.conaffinity = model.ROBOT_BIT, 0


def _door(world, place) -> None:
    (d0, d1), (z0, z1) = C.DOOR_Y, C.DOOR_Z
    half_y, half_z, mid_z = (d1 - d0) / 2 + 0.01, (z1 - z0) / 2 + 0.01, (z0 + z1) / 2
    door = world.add_body(name="door", pos=[L.DOOR_X, (d0 + d1) / 2, mid_z])
    door.add_joint(
        name="door_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, C.DOOR_TRAVEL],
        frictionloss=L.DOOR_FRICTION_N, damping=L.DOOR_DAMPING,
    )  # fmt: skip
    bar, t = 0.06, L.DOOR_HALF
    frame_kg = (L.DOOR_KG - 2.0) / 4
    for part, pos, half in (
        ("low", [0, 0, -half_z + 0.16], [t, half_y, 0.16]),
        ("high", [0, 0, half_z - bar], [t, half_y, bar]),
        ("lead", [0, -half_y + bar, 0], [t, bar, half_z]),
        ("trail", [0, half_y - bar, 0], [t, bar, half_z]),
    ):
        _robot_only(_box(door, f"door_{part}", pos, half, "machine", collide=True, mass=frame_kg))
    _robot_only(_box(door, "door_glass", [0, 0, 0.10], [0.004, half_y - 2 * bar, half_z - bar - 0.10], "glass", collide=True, mass=2.0))
    hx, hy, hz = L.HANDLE_BAR
    x, y, z = -t - L.HANDLE_STANDOFF, -half_y + place.handle_from_edge, place.handle_z - mid_z
    handle = _box(door, "door_handle", [x, y, z], [hx, hy, hz], "steel_dark", collide=True, mass=0)
    _robot_only(handle)
    handle.friction = [0.6, 0.005, 0.0001]
    for k, side in enumerate((-1, 1)):
        _box(door, f"door_handle_post{k}", [-t - L.HANDLE_STANDOFF / 2, y, z + side * (hz - 0.012)], [L.HANDLE_STANDOFF / 2, 0.008, 0.008], "steel_dark", mass=0)


def _legend(spec, name: str, text: str) -> None:
    """A legend plate's face as a texture: black capitals on engraved-laminate white."""
    width, height = LEGEND_PX
    picture = Image.new("RGB", LEGEND_PX, (236, 236, 230))
    draw = ImageDraw.Draw(picture)
    lines = text.split("\n")
    font = ImageFont.load_default(size=84 if len(lines) == 1 else 72)
    for k, line in enumerate(lines):
        draw.text((width / 2, height * (k + 0.5) / len(lines)), line, font=font, fill=(10, 10, 10), anchor="mm")
    draw.rectangle([2, 2, width - 3, height - 3], outline=(10, 10, 10), width=4)
    data = np.asarray(picture)
    texture = spec.add_texture(name=f"legend_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, width=width, height=height, nchannel=3)
    texture.data = data.tobytes()
    material = spec.add_material(name=f"legend_{name}", specular=0.1)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"legend_{name}"


def _station(spec, world, place) -> None:
    """The button station: a steel box with three plungers on springs and a legend plate over each."""
    sx, sy, sz = L.STATION_HALF
    y0, z0 = place.station_y, place.station_z
    _box(world, "station", [L.STATION_X, y0, z0], [sx, sy, sz], "machine_dark", collide=True)
    face = L.STATION_X - sx
    for slot, name in enumerate(place.buttons):
        y = y0 + (1 - slot) * L.BUTTON_PITCH  # the first is the leftmost as the robot sees it
        _legend(spec, name, L.LEGEND[name])
        world.add_geom(
            name=f"legend_{name}", type=BOX, pos=[face - 0.001, y, z0 + sz - L.LEGEND_HALF[1] - 0.012], quat=FACING_ROBOT,
            size=[*L.LEGEND_HALF, 0.001], material=f"legend_{name}", contype=0, conaffinity=0,
        )  # fmt: skip
        radius = L.BUTTON_RADIUS[name]
        button = world.add_body(name=f"button_{name}", pos=[face - L.BUTTON_PROUD, y, z0 - L.BUTTON_DROP])
        button.add_joint(
            name=f"button_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[0, L.BUTTON_TRAVEL],
            stiffness=L.BUTTON_SPRING, springref=-L.BUTTON_PRELOAD, damping=8.0, armature=0.02,
        )  # fmt: skip
        cap = button.add_geom(
            name=f"button_{name}", type=CYLINDER, pos=[0.006, 0, 0], euler=[0, math.pi / 2, 0], size=[radius, 0.006, 0],
            rgba=[*L.BUTTON_COLOUR[name], 1.0], mass=0.05,
        )  # fmt: skip
        _robot_only(cap)
        world.add_geom(
            name=f"button_{name}_collar", type=CYLINDER, pos=[face - 0.002, y, z0 - L.BUTTON_DROP], euler=[0, math.pi / 2, 0],
            size=[radius + 0.005, 0.002, 0], rgba=[0.75, 0.76, 0.77, 1] if name != "estop" else [0.95, 0.80, 0.10, 1],
            contype=0, conaffinity=0,
        )  # fmt: skip


def _rib(spec, body, name: str, along: int, at: float, base: float, length: float) -> None:
    """A rib between pockets: straight walls, then the lead-ins up to a flat land. `along` is the axis it runs in."""
    (run, rise), wall = L.LEAD_IN, L.POCKET_WALL
    profile = [(base / 2, 0.0), (base / 2, wall), (base / 2 - run, wall + rise)]
    section = profile + [(-across, z) for across, z in profile]
    corners = [(end, across, z) if along == 0 else (across, end, z) for end in (-length / 2, length / 2) for across, z in section]
    spec.add_mesh(name=name, uservert=np.ravel(corners))
    pos = [0, at, C.TRAY_PLATE] if along == 0 else [at, 0, C.TRAY_PLATE]
    rib = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=pos, material="steel_dark")
    rib.friction, rib.priority = cnc.BILLET_FRICTION, 2


def _tray(spec, world, name: str, tray, material: str) -> None:
    """A tray of part nests on a body, so that a seed can shift and turn it."""
    nx, ny = C.ROWS[L.POCKETS]
    (px, py), top = C.PITCH, C.BENCH_TOP
    hx, hy = nx * px / 2 + 0.012, ny * py / 2 + 0.012
    body = world.add_body(name=name, pos=[tray.x, tray.y, top], euler=[0, 0, tray.yaw])
    plate = _box(body, name, [0, 0, C.TRAY_PLATE / 2], [hx, hy, C.TRAY_PLATE / 2], material, collide=True)
    plate.friction, plate.priority = cnc.BILLET_FRICTION, 2
    for i in range(nx + 1):
        _rib(spec, body, f"{name}_rib_x{i}", 1, (i - nx / 2) * px, px - C.BILLET[0] - 2 * L.POCKET_CLEAR, 2 * hy)
    for j in range(ny + 1):
        _rib(spec, body, f"{name}_rib_y{j}", 0, (j - ny / 2) * py, py - C.BILLET[1] - 2 * L.POCKET_CLEAR, 2 * hx)


def _billets(world, billets) -> None:
    hx, hy, hz = np.divide(C.BILLET, 2)
    for billet in billets:
        body = world.add_body(name=billet.name, pos=[billet.x, billet.y, billet.z + hz + 0.0005], euler=[0, 0, billet.yaw])
        body.add_freejoint(name=f"{billet.name}_joint")
        body.add_geom(
            name=billet.name, type=BOX, size=[hx, hy, hz], material="aluminium", mass=C.BILLET_KG,
            friction=cnc.BILLET_FRICTION, condim=4,
        )  # fmt: skip
        if billet.finished:  # the milled pocket in its top
            body.add_geom(
                name=f"{billet.name}_pocket", type=BOX, pos=[0, 0, hz], size=[hx * 0.62, hy * 0.62, 0.0006], material="cut",
                contype=0, conaffinity=0, mass=0,
            )  # fmt: skip


def build_model(scene, perturbation) -> mujoco.MjModel:
    place = scene.extra
    spec = model.robot_spec()
    spec.option.timestep = cnc.TIMESTEP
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
    cnc._cnc_materials(spec)
    spec.body(model.BASE).pos = list(L.BASE)
    world = spec.worldbody
    world.add_light(pos=[-1.5, 1.0, 6.0], dir=[0.25, -0.15, -1], diffuse=[0.60, 0.60, 0.58], specular=[0.2, 0.2, 0.2], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_light(pos=[C.VISE_X - 0.2, 0.0, 1.95], dir=[0.1, 0, -1], diffuse=[0.35, 0.35, 0.35], specular=[0, 0, 0], castshadow=False, cutoff=70, type=mujoco.mjtLightType.mjLIGHT_SPOT)
    cnc._room(world)
    cnc._pedestal(world)
    cnc._machine(spec, world, "vmc", C.MACHINE_FRONT, 0.0, live=True)
    cnc._machine(spec, world, "vmc2", C.MACHINE_FRONT, -3.5, live=False)
    spec.delete(next(a for a in spec.actuators if a.name == "door"))  # cnc_tend's door is driven; this one is slid by hand
    for key in list(spec.keys):  # the arm's keyframe does not fit the scene and stops the removal of a body
        spec.delete(key)
    spec.delete(spec.body("door"))
    _door(world, place)
    _station(spec, world, place)
    cnc._bench(world, "raw_table", C.RAW_TABLE)
    cnc._bench(world, "out_table", C.OUT_TABLE)
    _tray(spec, world, "raw_tray", place.raw_tray, "steel")
    _tray(spec, world, "finished_tray", place.finished_tray, "rack_blue")
    cnc._scenery(world)
    _billets(world, place.billets)
    if place.belt is not None:
        belt_scene.build(spec, world)
    for camera in L.CAMERAS:
        cameras.add_fixed(spec, camera, L.BASE)
    return spec.compile()
