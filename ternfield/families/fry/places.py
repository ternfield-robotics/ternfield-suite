"""fry: where a piece and a basket are, from the simulation's state: under the oil, in a basket, in a pan, on the
floor; in the vat, on the rail, on top of the fryer. Used by the cooking model (cell.py) and by the judge."""

import numpy as np

from ternfield.sim import Sim

from . import layout as L

VAT_LOW = np.array([L.FRYER[0] + L.VAT_X[0], L.FRYER[1] - L.VAT_HALF_Y])  # the frying area's footprint, world
VAT_HIGH = np.array([L.FRYER[0] + L.VAT_X[1], L.FRYER[1] + L.VAT_HALF_Y])
TOP_LOW = np.array([L.FRYER[0], L.FRYER[1] - L.CABINET[1] / 2])  # the cabinet's
TOP_HIGH = np.array([L.FRYER[0] + L.CABINET[0], L.FRYER[1] + L.CABINET[1] / 2])
FLOOR_BELOW = 0.10  # m: a piece whose middle is lower than this lies on the floor
PILED = 0.06  # m above a pan's rim that a piece lying on others in it may be
STILL = 0.05  # m/s: at rest
BASKET_ROOM = 0.03  # m above a basket's upper edge that a piece lying on others in it may be
IN_VAT, ON_RAIL, ON_FRYER, ELSEWHERE = "vat", "rail", "fryer top", "elsewhere"


def pose(sim: Sim, name: str) -> tuple[np.ndarray, np.ndarray]:
    body = sim.data.body(name)
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def over_vat(points: np.ndarray) -> np.ndarray:
    """Which of the points (n x 3, or one) are within the frying area's footprint."""
    xy = np.asarray(points)[..., :2]
    return np.all((xy > VAT_LOW) & (xy < VAT_HIGH), axis=-1)


def under_oil(points: np.ndarray) -> np.ndarray:
    return over_vat(points) & (np.asarray(points)[..., 2] < L.OIL_Z)


def speed(sim: Sim, name: str) -> float:
    return float(np.linalg.norm(sim.data.cvel[sim.model.body(name).id][3:]))


def in_basket(sim: Sim, basket: str, point: np.ndarray) -> bool:
    origin, frame = pose(sim, basket)
    x, y, z = frame.T @ (point - origin)
    return abs(x) < L.BASKET[0] / 2 and abs(y) < L.BASKET[1] / 2 and 0.0 < z < L.BASKET[2] + BASKET_ROOM


def in_pan(pan, point: np.ndarray) -> bool:
    x, y, z = point - (pan.x, pan.y, L.COUNTER_TOP)
    return abs(x) < L.PAN[0] / 2 and abs(y) < L.PAN[1] / 2 and 0.0 < z < L.PAN[2] + PILED


def held(sim: Sim, name: str) -> bool:
    """The gripper touches the basket."""
    m, data, on_hand = sim.model, sim.data, sim.state.robot._on_hand
    body = m.body(name).id
    for contact in data.contact[: data.ncon]:
        first, second = contact.geom1, contact.geom2
        if (m.geom_bodyid[first] == body and on_hand[second]) or (m.geom_bodyid[second] == body and on_hand[first]):
            return True
    return False


def basket_low(sim: Sim, name: str) -> np.ndarray:
    """The lowest corner of a basket's floor."""
    origin, frame = pose(sim, name)
    a, b = L.BASKET[0] / 2, L.BASKET[1] / 2
    corners = [origin + frame @ (sx * a, sy * b, 0.0) for sx in (1, -1) for sy in (1, -1)]
    return min(corners, key=lambda corner: corner[2])


def in_oil(sim: Sim, name: str) -> bool:
    """The basket is in the oil: the middle of its floor is under the surface, in the vat."""
    return bool(under_oil(pose(sim, name)[0]))


def hook(sim: Sim, name: str) -> np.ndarray:
    """The middle of the slot of the basket's hook, under the strip that lies on the rail."""
    origin, frame = pose(sim, name)
    return origin + frame @ (L.BASKET[0] / 2 + L.HOOK_SLOT / 2, 0.0, L.BASKET[2] + L.HOOK_RISE - L.HOOK_THICK)


def basket_place(sim: Sim, name: str) -> str:
    """Where a basket has been left. In the vat: the middle of its floor over the frying area and the lowest corner
    of its floor under the oil's surface, so a basket that stands against a wall of the vat counts. On the rail: its
    hook over the hanger's upper edge and the basket hanging from it. On the fryer's top: at rest within the
    cabinet's outline, above the oil. A basket in the gripper, or one that still moves, is elsewhere."""
    low = basket_low(sim, name)
    if held(sim, name) or speed(sim, name) > STILL:
        return ELSEWHERE
    origin = pose(sim, name)[0]
    if bool(over_vat(origin)) and low[2] < L.OIL_Z:
        return IN_VAT
    at = hook(sim, name) - (L.FRYER[0], L.FRYER[1], 0.0)
    over_rail = L.HANGER_X - 0.004 < at[0] < L.HANGER_X + L.HANGER_THICK + L.HOOK_SLOT and abs(at[1]) < L.VAT_HALF_Y
    if over_rail and abs(at[2] - L.RAIL_Z) < 0.008:
        return ON_RAIL
    if np.all((origin[:2] > TOP_LOW) & (origin[:2] < TOP_HIGH)) and low[2] > L.OIL_Z:
        return ON_FRYER
    return ELSEWHERE
