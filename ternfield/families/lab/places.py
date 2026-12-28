"""lab: where a tube is, from the simulation's state: seated in a holder of the rotor, standing in a place of a
rack, in the gripper, or none of these. Used by the centrifuge's control (what is in the rotor when START is
pressed) and by the judge."""

import math

import numpy as np

from ternfield.sim import Sim

from . import layout as L
from .scene import racks

UPRIGHT = math.radians(12.0)  # a tube in a holder or a rack place cannot lean further than about 5 degrees
SEATED_ABOVE = 0.008  # m: the rounded end is at most this far above a holder's floor, or a rack's base
MACHINE_AT = np.array([L.MACHINE[0], L.MACHINE[1], L.BENCH_TOP])


def pose(sim: Sim, name: str) -> tuple[np.ndarray, np.ndarray]:
    body = sim.data.body(name)
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def tilt(rotation: np.ndarray) -> float:
    return math.acos(max(-1.0, min(1.0, float(rotation[2, 2]))))


def upright(sim: Sim, name: str) -> bool:
    return tilt(pose(sim, name)[1]) < UPRIGHT


def rotor_angle(sim: Sim) -> float:
    return sim.scene.extra.rotor_angle + float(sim.data.qpos[sim.model.joint("rotor").qposadr[0]])


def holder_of(sim: Sim, name: str) -> int | None:
    """The rotor place (from 0) the tube is seated in: upright, its rounded end at the holder's floor."""
    position, rotation = pose(sim, name)
    if tilt(rotation) >= UPRIGHT:
        return None
    at = position - MACHINE_AT
    if not L.HOLDER_FLOOR - 0.003 < at[2] < L.HOLDER_FLOOR + SEATED_ABOVE:
        return None
    angle = rotor_angle(sim)
    for place in range(L.PLACES):
        x, y = L.holder(place, angle)
        if math.hypot(at[0] - x, at[1] - y) < L.HOLDER_BORE:
            return place
    return None


def in_bowl(sim: Sim, name: str) -> bool:
    """Any of the tube is inside the centrifuge's bowl."""
    position, rotation = pose(sim, name)
    for along in (0.0, L.TUBE_TOP):
        at = position + along * rotation[:, 2] - MACHINE_AT
        if math.hypot(at[0] - L.BOWL[0], at[1] - L.BOWL[1]) < L.BOWL_RADIUS and at[2] < L.DECK:
            return True
    return False


def rack_place(sim: Sim, name: str) -> tuple[str, int] | None:
    """The rack and the place (from 0) the tube stands in: upright, its rounded end on the rack's base."""
    position, rotation = pose(sim, name)
    if tilt(rotation) >= UPRIGHT:
        return None
    for rack, (_, places) in racks(sim.scene.extra).items():
        origin, frame = pose(sim, rack)
        at = frame.T @ (position - origin)
        if not L.RACK_BASE - 0.003 < at[2] < L.RACK_BASE + SEATED_ABOVE:
            continue
        for place, (x, y) in enumerate(places):
            if max(abs(at[0] - x), abs(at[1] - y)) < L.OPENING / 2:
                return rack, place
    return None


def held(sim: Sim, name: str) -> bool:
    """The gripper touches the tube."""
    m, data, on_hand = sim.model, sim.data, sim.state.robot._on_hand
    body = m.body(name).id
    for contact in data.contact[: data.ncon]:
        first, second = contact.geom1, contact.geom2
        if (m.geom_bodyid[first] == body and on_hand[second]) or (m.geom_bodyid[second] == body and on_hand[first]):
            return True
    return False


def gripped(sim: Sim, name: str) -> bool:
    """The tube is in the gripper: both finger pads are on it."""
    body, pads, on = sim.model.body(name).id, sim.state.robot._pads, set()
    for contact in sim.data.contact[: sim.data.ncon]:
        for hand, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
            if hand in pads and sim.model.geom_bodyid[other] == body:
                on.add(int(hand))
    return len(on) == len(pads)


def rotor_load(sim: Sim) -> tuple[dict[int, float], int]:
    """What is in the centrifuge: place -> the mass seated in it, and how many tubes lie loose in the bowl."""
    seated, loose = {}, 0
    for tube in sim.scene.extra.tubes:
        place = holder_of(sim, tube.name)
        if place is not None:
            seated[place] = seated.get(place, 0.0) + float(sim.model.body(tube.name).subtreemass[0])
        elif in_bowl(sim, tube.name):
            loose += 1
    return seated, loose
