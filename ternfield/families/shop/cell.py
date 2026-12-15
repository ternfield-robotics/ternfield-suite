"""shop: what the workplace does on its own. The machine reads its buttons and its door switch as a real control
does: CYCLE START is ignored unless the door is shut and the emergency stop is out, VISE toggles the pneumatic
vise when no cycle runs, E-STOP latches and stops everything, and opening the door ends a running cycle. The cut is
not simulated. The robot's own safety system is the general interface's (`G1Env.watch`)."""

from dataclasses import dataclass, field

import mujoco

from ternfield.cells import mill_layout as C
from ternfield.cells.mill_constants import LIGHT_OFF, LIGHT_ON
from ternfield.general.env import G1Env
from ternfield.sim import Sim

from . import belt as B
from . import layout as L

SETTLE_STEPS = 400  # simulation steps for the vise to close on the part before time 0
JAW_CLOSED = C.JAW_OPEN - C.JAW_MIN


@dataclass
class ShopState:
    """Kept as `sim.state`."""

    robot: G1Env
    door_q: int
    jaw_q: int
    jaw_act: int
    buttons: dict  # name -> qpos address
    button_joint: dict  # name -> joint id
    lights: dict  # colour -> geom id
    vise_closed: bool
    cycle: str = "idle"  # idle, running, done (ran to its end), stopped (door opened or emergency stop)
    cycle_end: float = 0.0
    estop: bool = False
    down: dict = field(default_factory=dict)  # name -> the button was pressed at the last step
    presses: dict = field(default_factory=dict)  # name -> how often it was pressed
    belt: B.Drive | None = None  # the shop_belt jobs: the outfeed belt's drive


def door_travel(sim: Sim) -> float:
    return float(sim.data.qpos[sim.state.door_q])


def jaw_gap(sim: Sim) -> float:
    return C.JAW_OPEN - float(sim.data.qpos[sim.state.jaw_q])


def start(sim: Sim) -> ShopState:
    m, data, place = sim.model, sim.data, sim.scene.extra
    state = ShopState(
        robot=G1Env(sim, sim.scene.seed),
        door_q=int(m.joint("door_slide").qposadr[0]),
        jaw_q=int(m.joint("jaw_slide").qposadr[0]),
        jaw_act=m.actuator("jaw").id,
        buttons={name: int(m.joint(f"button_{name}").qposadr[0]) for name in L.BUTTONS},
        button_joint={name: m.joint(f"button_{name}").id for name in L.BUTTONS},
        lights={colour: m.geom(f"light_{colour}").id for colour in LIGHT_ON},
        vise_closed=place.vise_closed,
        down={name: False for name in L.BUTTONS},
        presses={name: 0 for name in L.BUTTONS},
    )
    data.qpos[state.door_q] = place.door
    data.ctrl[state.jaw_act] = JAW_CLOSED if place.vise_closed else 0.0
    data.ctrl[m.actuator("spindle").id] = 0.0
    mujoco.mj_forward(m, data)
    mujoco.mj_step(m, data, SETTLE_STEPS)
    data.time = 0.0
    sim.state = state
    if place.belt is not None:
        state.belt = B.start(sim, place.belt)
    _show(sim, state)
    return state


def _show(sim: Sim, state: ShopState) -> None:
    lit = "red" if state.estop else "green" if state.cycle == "running" else "yellow"
    for colour, geom in state.lights.items():
        sim.model.geom_rgba[geom, :3] = (LIGHT_ON if colour == lit else LIGHT_OFF)[colour]


def _pressed(sim: Sim, state: ShopState, name: str) -> bool:
    """The button went down at this step."""
    down = float(sim.data.qpos[state.buttons[name]]) >= L.BUTTON_PRESSED
    edge = down and not state.down[name]
    state.down[name] = down
    state.presses[name] += edge
    return edge


def on_step(sim: Sim) -> bytes:
    state = sim.state
    state.robot.watch()
    if state.belt is not None:
        B.run(sim, sim.scene.extra.belt, state.belt)
    if _pressed(sim, state, "estop") and not state.estop:
        state.estop = True
        state.cycle = "stopped" if state.cycle == "running" else state.cycle
        sim.model.qpos_spring[state.buttons["estop"]] = L.BUTTON_TRAVEL  # the mushroom stays in
    start_edge, vise_edge = _pressed(sim, state, "start"), _pressed(sim, state, "vise")
    shut = door_travel(sim) <= L.DOOR_SHUT
    if state.cycle == "running":
        if not shut:
            state.cycle = "stopped"
        elif sim.time >= state.cycle_end:
            state.cycle = "done"
    elif not state.estop:
        if start_edge and shut:
            state.cycle, state.cycle_end = "running", sim.time + L.CYCLE_S
        elif vise_edge:
            state.vise_closed = not state.vise_closed
            sim.data.ctrl[state.jaw_act] = JAW_CLOSED if state.vise_closed else 0.0
    _show(sim, state)
    return bytes([("idle", "running", "done", "stopped").index(state.cycle), state.estop, state.vise_closed])
