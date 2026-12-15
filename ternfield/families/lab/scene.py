"""lab: the MuJoCo model of the bench: the robot on its pedestal, the room, the centrifuge, the two racks and the
tubes standing in them, the cameras."""

import mujoco

from ternfield.cells import mill_scene as cnc
from ternfield.general import cameras, model

from . import layout as L
from . import machine, scenery, wares

ARRIVAL, BALANCE = "arrival", "balance"


def racks(bench) -> dict:
    """name -> (the rack, the middles of its places in its own frame)."""
    return {ARRIVAL: (bench.arrival, L.rack_places()), BALANCE: (bench.balance, L.balance_places())}


def tube_start(bench, tube) -> tuple[float, float, float]:
    """World position of the tip of a tube's rounded end where it stands at the start."""
    rack, places = racks(bench)[tube.rack]
    x, y = places[tube.place]
    return (*rack.to_world((x + tube.shift[0], y + tube.shift[1])), L.BENCH_TOP + L.RACK_BASE + 0.001)


def build_model(scene, perturbation) -> mujoco.MjModel:
    bench = scene.extra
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
    spec.visual.map.zfar = 30
    spec.stat.extent = 3.0
    spec.stat.center = [0.5, 0, 1.0]
    cnc._cnc_materials(spec)
    scenery.materials(spec)
    spec.body(model.BASE).pos = list(L.BASE)
    world = spec.worldbody
    world.add_light(
        pos=[-0.6, 0.5, 2.6],
        dir=[0.35, -0.12, -1],
        diffuse=[0.60, 0.60, 0.58],
        specular=[0.2, 0.2, 0.2],
        castshadow=True,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
        pos=[0.5, -0.3, 2.3],
        dir=[0.1, 0, -1],
        diffuse=[0.30, 0.30, 0.30],
        specular=[0, 0, 0],
        castshadow=False,
        cutoff=75,
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
    )
    scenery.room(world)
    cnc._pedestal(world)
    for key in list(spec.keys):  # the arm's keyframe does not fit the scene
        spec.delete(key)
    scenery.bench(world)
    scenery.things(spec, world)
    machine.build(spec, world, bench)
    wares.add_rack(spec, world, ARRIVAL, bench.arrival, L.RACK_HALF, L.rack_places(), wares.RACK_BLUE, L.RACK_KG)
    wares.add_rack(
        spec,
        world,
        BALANCE,
        bench.balance,
        L.BALANCE_HALF,
        L.balance_places(),
        wares.RACK_GREY,
        L.BALANCE_KG,
        title="BALANCE",
    )
    for tube in bench.tubes:
        wares.add_tube(spec, world, tube, tube_start(bench, tube))
    for camera in L.CAMERAS:
        cameras.add_fixed(spec, camera, L.BASE)
    return spec.compile()
