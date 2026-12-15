"""lab: what the workplace does on its own. The lid: a stay holds it when it is opened wide, below that it comes
down onto the latch's spring, and pressed down against the spring it latches; a latched lid takes a pull to open
and cannot be opened while the centrifuge runs. The control: START is refused with the lid unlatched (LID) or the
rotor empty (EMPTY); with an unbalanced load, or a tube loose in the bowl, the centrifuge starts, stops within
seconds and shows IMBALANCE, the lid staying locked for a while; with a balanced load it runs its programmed
time, counting down. The rotor is not spun in the simulation: a run is a state of the control. The robot's own
safety system is the general interface's (`G1Env.watch`)."""

import math
from dataclasses import dataclass, field

import mujoco

from ternfield.general.env import G1Env
from ternfield.sim import Sim

from . import layout as L
from . import machine, places

SETTLE_STEPS = 400  # simulation steps for the tubes to stand in their racks before time 0
READY, REFUSED_LID, REFUSED_EMPTY, UNBALANCED, STOPPED, RUNNING, DONE = "ready", "lid", "empty", "unbalanced", "imbalance", "running", "done"  # fmt: skip
STATES = (READY, REFUSED_LID, REFUSED_EMPTY, UNBALANCED, STOPPED, RUNNING, DONE)
MESSAGE = {READY: "ready", REFUSED_LID: "lid", REFUSED_EMPTY: "empty", UNBALANCED: "run", STOPPED: "imbalance", RUNNING: "run", DONE: "end"}  # fmt: skip
# Which of a digit's seven segments are lit: top, upper right, lower right, bottom, lower left, upper left, middle.
LIT = ("111111", "011", "11011 1", "1111  1", " 11  11", "1 11 11", "1 11111", "111", "1111111", "1111 11")


@dataclass
class LabState:
    """Kept as `sim.state`."""

    robot: G1Env
    lid_q: int
    lid_dof: int
    lid_joint: int
    button_q: int
    message_geom: int
    messages: dict  # what the display says -> material id
    segments: list  # per digit, the geom ids of its seven segments
    colons: list
    lamp: int
    control: str = READY
    latched: bool = False
    locked: bool = False
    since: float = 0.0  # when the control came into its state
    run_started: float | None = None  # when the run with a balanced load began
    run_load: frozenset = frozenset()  # the tubes seated in the rotor when it began
    run_done: bool = False  # that run went to its end; opening the lid afterwards does not undo it
    aborts: int = 0  # starts stopped for imbalance
    presses: int = 0
    down: bool = False
    shown: tuple = field(default=())


def lid_angle(sim: Sim) -> float:
    return float(sim.data.qpos[sim.state.lid_q])


def start(sim: Sim) -> LabState:
    m, data, bench = sim.model, sim.data, sim.scene.extra
    state = LabState(
        robot=G1Env(sim, sim.scene.seed),
        lid_q=int(m.joint(machine.LID).qposadr[0]),
        lid_dof=int(m.joint(machine.LID).dofadr[0]),
        lid_joint=m.joint(machine.LID).id,
        button_q=int(m.joint(machine.BUTTON).qposadr[0]),
        message_geom=m.geom("display_message").id,
        messages={text: m.material(f"message_{text}").id for text in set(MESSAGE.values())},
        segments=[[m.geom(f"digit{digit}_{k}").id for k in range(7)] for digit in range(machine.DIGITS)],
        colons=[m.geom(f"colon{k}").id for k in range(2)],
        lamp=m.geom("run_lamp").id,
        latched=not bench.lid_open,
    )
    data.qpos[state.lid_q] = math.radians(L.LID_MAX_DEG) if bench.lid_open else 0.0
    sim.state = state
    mujoco.mj_forward(m, data)
    _lid(sim, state)
    mujoco.mj_step(m, data, SETTLE_STEPS)
    data.time = 0.0
    _show(sim, state)
    return state


def _lid(sim: Sim, state: LabState) -> None:
    """The stay, the latch and its spring, as a torque on the hinge; the lock, as the hinge's range."""
    angle = math.degrees(lid_angle(sim))
    if state.latched and angle > L.LID_RELEASE_DEG and not state.locked:
        state.latched = False
    elif not state.latched and angle <= L.LID_LATCH_DEG:
        state.latched = True
    torque = 0.0
    if angle < L.LID_STAY_DEG:
        torque -= L.LID_FALL
    if state.latched:
        torque -= L.LID_HOLD
    elif angle < L.LID_SPRING_DEG:
        torque += L.LID_SPRING * min(1.0, (L.LID_SPRING_DEG - angle) / (L.LID_SPRING_DEG - L.LID_LATCH_DEG))
    sim.data.qfrc_applied[state.lid_dof] = torque
    most = L.LID_LATCH_DEG if state.locked else L.LID_MAX_DEG
    sim.model.jnt_range[state.lid_joint, 1] = math.radians(most)


def _control(sim: Sim, state: LabState, pressed: bool) -> None:
    now = sim.time
    before = state.control
    if state.control == UNBALANCED:
        if now - state.since >= L.ABORT_S:
            state.control = STOPPED
    elif state.control == STOPPED:
        if state.locked and now - state.since >= L.UNLOCK_S:
            state.locked = False
        if not state.locked and not state.latched:
            state.control = READY
    elif state.control == RUNNING:
        if now - state.since >= L.RUN_S:
            state.control, state.locked, state.run_done = DONE, False, True
    elif state.control == DONE:
        if not state.latched:
            state.control = READY
    if state.control in (READY, REFUSED_LID, REFUSED_EMPTY) and pressed:
        seated, loose = places.rotor_load(sim)
        if not state.latched:
            state.control = REFUSED_LID
        elif not seated and not loose:
            state.control = REFUSED_EMPTY
        elif loose or L.imbalance(seated) >= L.BALANCE_LIMIT:
            state.control, state.locked, state.run_done = UNBALANCED, True, False
            state.aborts += 1
        else:
            state.control, state.locked, state.run_done = RUNNING, True, False
            state.run_started = now
            state.run_load = frozenset(
                t.name for t in sim.scene.extra.tubes if places.holder_of(sim, t.name) is not None
            )
        state.since = now
    elif state.control != before:
        state.since = now


def _show(sim: Sim, state: LabState) -> None:
    left = max(0.0, L.RUN_S - (sim.time - state.since)) if state.control in (RUNNING, UNBALANCED) else 0.0 if state.control in (DONE, STOPPED) else L.RUN_S  # fmt: skip
    seconds = math.ceil(left)
    shown = (MESSAGE[state.control], seconds)
    if shown == state.shown:
        return
    state.shown = shown
    m = sim.model
    m.geom_matid[state.message_geom] = state.messages[shown[0]]
    digits = (seconds // 600, seconds // 60 % 10, seconds % 60 // 10, seconds % 10)
    for segments, digit in zip(state.segments, digits):
        for k, geom in enumerate(segments):
            lit = k < len(LIT[digit]) and LIT[digit][k] == "1"
            m.geom_rgba[geom] = machine.LCD_ON if lit else machine.LCD_OFF
    for geom in state.colons:
        m.geom_rgba[geom] = machine.LCD_ON
    m.geom_rgba[state.lamp] = machine.LAMP_ON if state.control in (RUNNING, UNBALANCED) else machine.LAMP_OFF


def on_step(sim: Sim) -> bytes:
    state = sim.state
    state.robot.watch()
    down = float(sim.data.qpos[state.button_q]) >= L.BUTTON_PRESSED
    pressed = down and not state.down
    state.down = down
    state.presses += pressed
    _lid(sim, state)
    _control(sim, state, pressed)
    _lid(sim, state)  # a lock set or lifted at this step holds from this step
    _show(sim, state)
    return bytes([STATES.index(state.control), state.latched, state.locked, state.aborts % 256])
