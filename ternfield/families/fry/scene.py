"""fry: the MuJoCo model of the fry station: the robot on its pedestal, the kitchen, the fryer with the baskets
hanging on its rail and the pieces lying in them, the holding counter with the pans, the cameras."""

import mujoco

from ternfield.cells import mill_scene as cnc
from ternfield.general import cameras, model

from . import fryer, scenery, wares
from . import layout as L

SETTLE_ABOVE = 0.002  # m above where it will hang that a basket is put into the model


def basket_start(basket) -> tuple[float, float, float]:
    """World position of the middle of a basket's floor where it hangs at the start."""
    return (L.FRYER[0] + L.HANG_X - 0.001, L.FRYER[1] + basket.sign * L.SEAT_Y + basket.shift, L.HANG_Z + SETTLE_ABOVE)


def build_model(scene, perturbation) -> mujoco.MjModel:
    station = scene.extra
    spec = model.robot_spec()
    spec.option.timestep = cnc.TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 4
    spec.option.enableflags |= int(
        mujoco.mjtEnableBit.mjENBL_SLEEP
    )  # what lies still costs nothing: a job is minutes of waiting
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 2
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.28, 0.28, 0.28]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 30
    spec.stat.extent = 3.0
    spec.stat.center = [0.5, 0, 1.0]
    cnc._cnc_materials(spec)
    fryer.materials(spec)
    wares.materials(spec)
    scenery.materials(spec)
    spec.body(model.BASE).pos = list(L.BASE)
    world = spec.worldbody
    world.add_light(
        pos=[-0.6, 0.5, 2.6],
        dir=[0.35, -0.12, -1],
        diffuse=[0.60, 0.60, 0.58],
        specular=[0.45, 0.45, 0.45],
        castshadow=True,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
        pos=[0.5, -0.3, 2.0],
        dir=[0.1, 0, -1],
        diffuse=[0.30, 0.30, 0.30],
        specular=[0, 0, 0],
        castshadow=False,
        cutoff=75,
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
    )
    scenery.room(spec, world)
    cnc._pedestal(world)
    for key in list(spec.keys):  # the arm's keyframe does not fit the scene
        spec.delete(key)
    scenery.station(spec, world)
    scenery.things(spec, world)
    fryer.build(spec, world)
    for pan in station.pans:
        wares.add_pan(spec, world, pan)
    for basket in station.baskets:
        at = basket_start(basket)
        wares.add_basket(spec, world, basket, at)
        for k, piece in enumerate(basket.pieces):
            x, y, z = piece.position
            wares.add_piece(
                spec, world, piece, basket.product, (at[0] + x, at[1] + y, at[2] + z), piece.yaw, 1 - 2 * (k % 2)
            )
    for camera in L.CAMERAS:
        cameras.add_fixed(spec, camera, L.BASE)
    return spec.compile()
