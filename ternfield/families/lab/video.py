"""lab: how a replay is filmed. The picture is from above the robot's left shoulder: the centrifuge, the racks and
the bench behind them. The reading under it is how far the lid is open and what the centrifuge's control does."""

import math

from ternfield.families.station_video import Film as StationFilm
from ternfield.families.station_video import View

from .cell import lid_angle


def reading(lid_rad: float, control: str) -> str:
    """The lid's angle, a hair past shut reads 0 and never -0, and the control's state in the cell's own word."""
    return f"lid {abs(round(math.degrees(lid_rad))):3d} deg   centrifuge {control}"


class Film(StationFilm):
    VIEW = View(look_at=(0.72, 0.10, 0.95), distance=1.9, azimuth=-32.0, elevation=-42.0)
    WIDEST_READING = "lid 100 deg   centrifuge unbalanced"

    def reading(self, sim) -> str:
        return reading(lid_angle(sim), sim.state.control)
