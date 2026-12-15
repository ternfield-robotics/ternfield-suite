"""pick: the right-angle transfer under the stock tote, which only the `pick_dwell_*` jobs have. The tote is
clamped at the pick position until its time at the station is up; then the clamp opens and the transfer's belts
carry the tote sideways, to the robot's left, onto the take-away conveyor and on to the next station, out of the
arm's reach. Nothing the robot reports or does starts, delays or stops this.

The tote is a body on a slide joint along the conveyor. A speed-controlled drive pulls it, and the drive can push
no harder than belts and rollers grip a tote of this weight: what is in the tote rides along by friction on its
floor, and a tote that runs into the arm is held back by it like any other thing the arm touches."""

import math
from dataclasses import dataclass

from ternfield.sim import CONTROL_DT, Sim

from . import places as P
from .catalogue import PRODUCTS

SPEED = 0.30  # m/s: a tote conveyor's usual speed
RAMP = 0.5  # m/s2 up to speed and down again: a standing can tips over only above 2.7 m/s2
TRAVEL = 2.0  # m to where the tote stops at the next station: its near corner is then 1.7 m from the robot's base
LEFT = 0.30  # m of travel from which the tote counts as gone: no package in it is under the place it stood at
TOTE_KG = 2.0  # an empty 600 x 400 x 220 mm container
GRIP = 0.4  # friction of the transfer's belts and the rollers on the tote's underside
DRIVE_KV = 400.0  # N per m/s that the drive is off its speed
GRAVITY = 9.81


@dataclass
class Drive:
    """Kept in the station's state."""

    slide_q: int
    motor: int
    clamp: int
    released_at: float | None = None  # station time at which the clamp opened
    command: float = 0.0  # m/s the drive is asked for


def start(sim: Sim) -> Drive:
    m = sim.model
    return Drive(slide_q=int(m.joint("tote_slide").qposadr[0]), motor=m.actuator("tote_drive").id, clamp=m.equality("tote_clamp").id)


def _release(sim: Sim, drive: Drive) -> None:
    """Open the clamp. The drive's force is what belts and rollers can put on the tote with what it holds now."""
    station = sim.scene.extra
    load = sum(PRODUCTS[package.code].kg for package in station.packages if P.where(sim, station, package) == P.TOTE)
    grip = GRIP * GRAVITY * (TOTE_KG + load)
    sim.model.actuator_forcerange[drive.motor] = [-grip, grip]
    sim.data.eq_active[drive.clamp] = 0
    drive.released_at = sim.time


def run(sim: Sim, drive: Drive) -> None:
    """After every control period: once the tote's time is up, ask the drive for the speed of a run that ramps
    up, cruises and ramps down to a stop at the next station, from wherever the tote is."""
    if drive.released_at is None:
        if sim.time < sim.scene.extra.dwell_s:
            return
        _release(sim, drive)
    left = max(TRAVEL - float(sim.data.qpos[drive.slide_q]), 0.0)
    drive.command = min(SPEED, math.sqrt(2.0 * RAMP * left), drive.command + RAMP * CONTROL_DT)
    sim.data.ctrl[drive.motor] = drive.command
