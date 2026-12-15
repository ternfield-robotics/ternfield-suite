"""fry: what the workplace does on its own. The oil cooks: a piece gathers cook time for every control period its
middle is under the oil's surface inside the vat, and its colour goes with it, from frozen pale to golden within
its window and on to dark brown. The oil is not a fluid in the simulation: it lifts nothing and slows nothing.
Any part of the robot under the surface is counted. The fryer's controller runs its two timers: a press on LEFT or
RIGHT starts that side's countdown, a second press cancels it, at zero the display shows DONE until the button is
pressed; the timers tell the time and cook nothing. For each basket the cell notes when it went into the oil,
when it came out, and how long it then stayed over the vat. The robot's own safety system is the general
interface's (`G1Env.watch`)."""

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from ternfield.families.lab.cell import LIT
from ternfield.families.lab.machine import LCD_OFF, LCD_ON
from ternfield.general.env import G1Env
from ternfield.sim import CONTROL_DT, Sim

from . import fryer, places, wares
from . import layout as L

SETTLE_STEPS = 600  # simulation steps for the baskets to hang and the pieces to lie before time 0
IDLE, RUNNING, DONE = "idle", "running", "done"
TIMER_STATES = (IDLE, RUNNING, DONE)
COLOUR_EVERY = 50  # control periods of cooking between two steps of a piece's colour: 1 s


@dataclass
class Timer:
    button_q: int
    message: int  # geom
    segments: list  # per digit, the geom ids of its seven segments
    state: str = IDLE
    since: float = 0.0
    presses: int = 0
    down: bool = False
    shown: tuple = ()


@dataclass
class BasketLog:
    """What happened to one basket, in control periods and cell seconds."""

    in_oil: bool = False
    dropped_at: float | None = None  # first went into the oil
    lifted_at: float | None = None  # last came out of it
    drain_steps: int = 0  # control periods over the vat, out of the oil, with food in it, since the food came out


@dataclass
class FryState:
    """Kept as `sim.state`."""

    robot: G1Env
    piece_bodies: np.ndarray
    piece_geoms: np.ndarray
    windows: np.ndarray  # per piece: start and end of its window, s
    cook_steps: np.ndarray  # per piece: control periods under the oil
    robot_geoms: np.ndarray
    robot_reach: np.ndarray  # per robot geom, the radius of its bounding sphere
    oil_geom: int
    messages: dict
    timers: dict  # side -> Timer
    baskets: dict  # name -> BasketLog
    robot_oil_steps: int = 0
    pieces: dict = field(default_factory=dict)  # name -> index


def cook_s(state: FryState) -> np.ndarray:
    return state.cook_steps * CONTROL_DT


def colour(seconds: float, window) -> tuple[float, float, float]:
    """A piece's colour after `seconds` under the oil."""
    start, end = window
    if seconds <= start:
        a, b, share = L.FROZEN, L.GOLDEN, seconds / start
    else:
        a, b, share = L.GOLDEN, L.DARK, min(1.0, max(0.0, (seconds - end) / ((L.DARK_AFTER - 1.0) * end)))
    return tuple(x + (y - x) * share for x, y in zip(a, b))


def start(sim: Sim) -> FryState:
    m, data, station = sim.model, sim.data, sim.scene.extra
    robot = G1Env(sim, sim.scene.seed)
    pieces = [(piece.name, basket.product) for basket in station.baskets for piece in basket.pieces]
    robot_geoms = np.flatnonzero(robot._on_hand | robot._on_arm)
    state = FryState(
        robot=robot,
        piece_bodies=np.array([m.body(name).id for name, _ in pieces]),
        piece_geoms=np.array([[m.geom(lump).id for lump in wares.lumps(name)] for name, _ in pieces]),
        windows=np.array([L.WINDOW_S[product] for _, product in pieces]),
        cook_steps=np.zeros(len(pieces), dtype=np.int64),
        robot_geoms=robot_geoms,
        robot_reach=m.geom_rbound[robot_geoms].copy(),
        oil_geom=m.geom(fryer.OIL_VOLUME).id,
        messages={text: m.material(f"fry_message_{text.lower()}").id for text in (fryer.DONE, fryer.BLANK)},
        timers={
            side: Timer(
                button_q=int(m.joint(fryer.BUTTON[side]).qposadr[0]),
                message=m.geom(f"message_{side}").id,
                segments=[[m.geom(f"digit_{side}{digit}_{k}").id for k in range(7)] for digit in range(fryer.DIGITS)],
            )
            for side in L.SIDES
        },
        baskets={basket.name: BasketLog() for basket in station.baskets},
        pieces={name: index for index, (name, _) in enumerate(pieces)},
    )
    sim.state = state
    mujoco.mj_step(m, data, SETTLE_STEPS)
    data.time = 0.0
    for side in L.SIDES:
        _show(sim, side, state.timers[side])
    return state


def _cook(sim: Sim, state: FryState) -> None:
    under = places.under_oil(sim.data.xpos[state.piece_bodies])
    state.cook_steps[under] += 1
    for index in np.flatnonzero(under & (state.cook_steps % COLOUR_EVERY == 0)):
        rgb = colour(state.cook_steps[index] * CONTROL_DT, state.windows[index])
        sim.model.geom_rgba[state.piece_geoms[index], :3] = rgb  # all its lumps


def _robot_in_oil(sim: Sim, state: FryState) -> bool:
    """Any part of the robot under the oil's surface. Only the robot's geoms whose bounding spheres reach the oil
    are measured against it."""
    at, reach = sim.data.geom_xpos[state.robot_geoms], state.robot_reach
    near = (
        (reach > 0)
        & (at[:, 2] - reach < L.OIL_Z)
        & np.all(at[:, :2] + reach[:, None] > places.VAT_LOW, axis=1)
        & np.all(at[:, :2] - reach[:, None] < places.VAT_HIGH, axis=1)
    )
    for geom in state.robot_geoms[near]:
        if mujoco.mj_geomDistance(sim.model, sim.data, int(geom), state.oil_geom, 0.0, None) < 0.0:
            return True
    return False


def _holds_food(sim: Sim, state: FryState, basket) -> bool:
    bodies = (state.piece_bodies[state.pieces[piece.name]] for piece in basket.pieces)
    return any(places.in_basket(sim, basket.name, sim.data.xpos[body]) for body in bodies)


def _baskets(sim: Sim, state: FryState) -> None:
    for basket in sim.scene.extra.baskets:
        log = state.baskets[basket.name]
        at = places.pose(sim, basket.name)[0]
        in_oil = bool(places.under_oil(at))
        if in_oil and log.dropped_at is None:
            log.dropped_at = sim.time
        came_out, log.in_oil = log.in_oil and not in_oil, in_oil
        if came_out:
            log.lifted_at = sim.time
        if in_oil or log.lifted_at is None or not _holds_food(sim, state, basket):
            continue
        if came_out:
            log.drain_steps = 0
        log.drain_steps += bool(places.over_vat(at))


def _timer(sim: Sim, side: str, timer: Timer) -> None:
    down = float(sim.data.qpos[timer.button_q]) >= L.BUTTON_PRESSED
    pressed = down and not timer.down
    timer.down = down
    if pressed:
        timer.presses += 1
        timer.state = RUNNING if timer.state == IDLE else IDLE
        timer.since = sim.time
    elif timer.state == RUNNING and sim.time - timer.since >= L.TIMER_S[side]:
        timer.state, timer.since = DONE, sim.time


def _show(sim: Sim, side: str, timer: Timer) -> None:
    left = {IDLE: L.TIMER_S[side], RUNNING: max(0.0, L.TIMER_S[side] - (sim.time - timer.since)), DONE: 0.0}
    seconds = math.ceil(left[timer.state] - 1e-9)
    shown = (timer.state == DONE, seconds)
    if shown == timer.shown:
        return
    timer.shown = shown
    m = sim.model
    m.geom_matid[timer.message] = sim.state.messages[fryer.DONE if shown[0] else fryer.BLANK]
    for segments, digit in zip(timer.segments, (seconds // 60 % 10, seconds % 60 // 10, seconds % 10)):
        for k, geom in enumerate(segments):
            lit = k < len(LIT[digit]) and LIT[digit][k] == "1"
            m.geom_rgba[geom] = LCD_ON if lit else LCD_OFF


def on_step(sim: Sim) -> bytes:
    state = sim.state
    state.robot.watch()
    _cook(sim, state)
    state.robot_oil_steps += _robot_in_oil(sim, state)
    _baskets(sim, state)
    noted = [state.cook_steps.tobytes(), state.robot_oil_steps.to_bytes(4, "little")]
    for side in L.SIDES:
        timer = state.timers[side]
        _timer(sim, side, timer)
        _show(sim, side, timer)
        noted.append(bytes([TIMER_STATES.index(timer.state), timer.presses % 256]))
    return b"".join(noted)
