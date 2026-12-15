"""Compose the MuJoCo model for a sampled scene around the vendored YAM arm."""

from pathlib import Path

import mujoco
import numpy as np

from ternfield import families
from ternfield.perturb import Perturbation
from ternfield.tasks import (
    COLOURS,
    NEUTRAL_COLOURS,
    TARGET_RADIUS,
    TRAY_FLOOR,
    TRAY_RIM_HEIGHT,
    TRAY_RIM_THICKNESS,
    Belt,
    Block,
    Scene,
    Zone,
)
from ternfield.tasks_stream import CARRIERS, pool

YAM_XML = Path(__file__).parent / "assets" / "yam" / "yam.xml"

TIMESTEP = 0.002
BLOCK_DENSITY = 400.0
BLOCK_FRICTION = (1.5, 0.01, 0.0001)
TABLE_FRICTION = (0.6, 0.005, 0.0001)
SPAWN_GAP = 0.001
OVERHEAD_POS = (0.66, 0.0, 0.72)

# The carrier is heavy and stiffly driven so that the arm cannot slow it down noticeably.
CARRIER_THICKNESS = 0.006
CARRIER_MASS = 50.0
CARRIER_KP = 20000.0
CARRIER_KV = 20000.0
CARRIER_JOINT = "carrier_slide"
CARRIER_ACTUATOR = "carrier_drive"

# The suite's TCP: the pinch point between the fingertip pads, in the link_6 frame.
# It sits 36 mm off the wrist axis because the YAM finger pads are offset plates.
PINCH_POS = (0.0, -0.036, 0.1317)
PINCH_QUAT = (1.0, 0.0, 0.0, -1.0)

CAMERA_FOVY = {"overhead": 42.0, "wrist": 75.0, "presentation": 42.0}


def _rgba(colour: str, alpha: float = 1.0) -> list[float]:
    return [*(COLOURS.get(colour) or NEUTRAL_COLOURS[colour]), alpha]


def _scaled_friction(friction, scale: float) -> list[float]:
    """Sliding friction multiplied by `scale`; torsional and rolling friction unchanged."""
    return [friction[0] * scale, *friction[1:]]


def _add_static_box(world, name, pos, half, rgba, friction=None):
    """A fixed box that collides when it is given a friction, and is only drawn otherwise."""
    geom = world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half, rgba=rgba)
    if friction is not None:
        geom.friction = friction
        geom.priority = 1
    else:
        geom.contype = 0
        geom.conaffinity = 0
    return geom


def _add_block(world, block: Block, friction):
    half = [s / 2 for s in block.size]
    body = world.add_body(
        name=block.name,
        pos=[*block.xy, block.base_z + half[2] + SPAWN_GAP],
        quat=[np.cos(block.yaw / 2), 0.0, 0.0, np.sin(block.yaw / 2)],
    )
    body.add_freejoint(name=f"{block.name}_joint")
    body.add_geom(
        name=block.name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half,
        rgba=_rgba(block.colour),
        density=BLOCK_DENSITY,
        friction=friction,
        condim=4,
    )


def _add_zone(world, zone: Zone, friction, name: str = "zone"):
    x, y = zone.xy
    rgba = _rgba(zone.colour)
    if zone.kind == "square":
        _add_static_box(world, name, [x, y, 0.0005], [zone.half, zone.half, 0.0005], rgba)
    elif zone.kind == "platform":
        h = zone.surface_z / 2
        _add_static_box(world, name, [x, y, h], [zone.half, zone.half, h], rgba, friction)
    else:
        outer = zone.half + TRAY_RIM_THICKNESS
        rim_half_z = (TRAY_FLOOR + TRAY_RIM_HEIGHT) / 2
        mid = zone.half + TRAY_RIM_THICKNESS / 2
        _add_static_box(world, name, [x, y, TRAY_FLOOR / 2], [zone.half, zone.half, TRAY_FLOOR / 2], rgba, friction)
        for i, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
            half = [TRAY_RIM_THICKNESS / 2, outer, rim_half_z] if dx else [outer, TRAY_RIM_THICKNESS / 2, rim_half_z]
            _add_static_box(world, f"{name}_rim{i}", [x + dx * mid, y + dy * mid, rim_half_z], half, rgba, friction)


def carrier_names(index: int) -> tuple[str, str]:
    """Joint and actuator of a carrier; only belt_stream has more than the first."""
    suffix = "" if index == 0 else f"_{index}"
    return CARRIER_JOINT + suffix, CARRIER_ACTUATOR + suffix


def _add_carrier(spec, belt: Belt, friction, index: int = 0):
    """A plate on a slide joint along y, driven to follow start_y + direction * speed * t (see Sim.step)."""
    half_z = CARRIER_THICKNESS / 2
    joint, drive = carrier_names(index)
    name = "carrier" if index == 0 else f"carrier_{index}"
    body = spec.worldbody.add_body(name=name, pos=[belt.x, belt.start_y, belt.top_z - half_z])
    body.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[*belt.half, half_z],
        rgba=_rgba("black"),
        mass=CARRIER_MASS,
        friction=friction,
        priority=1,
    )
    actuator = spec.add_actuator(name=drive, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    actuator.gainprm[0] = CARRIER_KP
    actuator.biasprm[:3] = [0.0, -CARRIER_KP, -CARRIER_KV]


def _add_overhead_camera(world, name: str, pos):
    world.add_camera(
        name=name,
        pos=pos,
        fovy=CAMERA_FOVY["overhead"],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="overhead_target",
    )


def _add_cameras(spec, overhead_offset):
    """`overhead` is the calibrated pose that is reported; `overhead_actual` is where the images come from."""
    world = spec.worldbody
    _add_overhead_camera(world, "overhead", OVERHEAD_POS)
    _add_overhead_camera(world, "overhead_actual", np.add(OVERHEAD_POS, overhead_offset))
    world.add_camera(
        name="presentation",
        pos=[0.92, -0.42, 0.62],
        fovy=CAMERA_FOVY["presentation"],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="camera_target",
    )
    spec.body("link_6").add_camera(
        name="wrist", pos=[0.0, 0.07, 0.08], xyaxes=[1, 0, 0, 0, -0.819, -0.574], fovy=CAMERA_FOVY["wrist"]
    )


def build_model(scene: Scene, perturbation: Perturbation = Perturbation()) -> mujoco.MjModel:
    cell = families.cell_of(scene.family)
    if cell is not None:
        return cell.build_model(scene, perturbation)
    block_friction = _scaled_friction(BLOCK_FRICTION, perturbation.friction_scale)
    table_friction = _scaled_friction(TABLE_FRICTION, perturbation.friction_scale)
    spec = mujoco.MjSpec.from_file(str(YAM_XML))
    spec.option.timestep = TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]

    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.75, 0.80, 0.86],
        rgb2=[0.45, 0.50, 0.56],
        width=256,
        height=1536,
    )
    world = spec.worldbody
    world.add_light(pos=[0.3, 0.0, 1.5], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
    world.add_body(name="camera_target", pos=[0.20, 0.0, 0.17])
    world.add_body(name="overhead_target", pos=[0.25, 0.0, 0.0])
    _add_static_box(world, "table", [0.25, 0.0, -0.02], [0.35, 0.42, 0.02], [0.78, 0.70, 0.58, 1.0], table_friction)
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0, 0, -0.04],
        size=[3, 3, 0.1],
        rgba=[0.35, 0.37, 0.40, 1.0],
        contype=0,
        conaffinity=0,
    )
    spec.body("link_6").add_site(name="pinch_site", pos=PINCH_POS, quat=PINCH_QUAT, size=[0.004, 0, 0], group=4)

    for block in scene.blocks if scene.stream is None else pool(scene):
        _add_block(world, block, block_friction)
    for i, zone in enumerate(scene.zones):
        _add_zone(world, zone, table_friction, "zone" if i == 0 else f"zone{i}")
    if scene.belt is not None:
        for index in range(1 if scene.stream is None else CARRIERS):
            _add_carrier(spec, scene.belt, table_friction, index)
    for marker in scene.markers:
        world.add_geom(
            name=f"{marker.colour}_marker",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=marker.xyz,
            size=[TARGET_RADIUS, 0, 0],
            rgba=_rgba(marker.colour, 0.6),
            contype=0,
            conaffinity=0,
        )
    family = families.get(scene.family)
    if family is not None:
        family.build(spec, scene, perturbation)
    _add_cameras(spec, perturbation.camera_offset(scene.seed))
    return spec.compile()
