"""fry: how a replay is filmed. The picture is from behind the robot's right shoulder: the fryer with its baskets,
both pans and the wall chart. The reading under it is how long the pieces of each kind have been under the oil."""

from ternfield.families.station_video import Film as StationFilm
from ternfield.families.station_video import View

from .cell import cook_s


def under_oil(seconds_by_kind: dict[str, float]) -> str:
    """'under oil: nuggets 183 s, tenders 0 s': per kind, the piece that has been under the longest."""
    return "under oil: " + ", ".join(f"{kind} {seconds:3.0f} s" for kind, seconds in sorted(seconds_by_kind.items()))


class Film(StationFilm):
    VIEW = View(look_at=(0.80, -0.35, 1.00), distance=2.4, azimuth=35.0, elevation=-30.0)
    WIDEST_READING = "under oil: nuggets 000 s, tenders 000 s"

    def reading(self, sim) -> str:
        seconds, longest = cook_s(sim.state), {}
        for name, index in sim.state.pieces.items():
            kind = name.split("_")[1]  # a piece is named after its basket: basket_nuggets_piece3
            longest[kind] = max(longest.get(kind, 0.0), float(seconds[index]))
        return under_oil(longest)
