"""fry: MTM-1 estimates of the hands-on time a practised cook standing at the fryer needs for each job. Elements:
drop a basket (R50B, G1A, M30B off the rail, M40C into the vat, RL1); lift, drain, tip and hang it back (R50B, G1A,
M40B up, the 5 s it is held to drain, M80B to the pan, T180 with a load, two shakes M10B, M80C back, P2SE onto the
rail, RL1). The minutes the food cooks are the fryer's time, not the cook's, and are not in it; nor is reading the
chart and the labels."""

from ternfield.families import HumanTime

from . import layout as L
from .tasks import DROP, ONE, TWO

TMU_S = 0.036
DROP_TMU = 18.4 + 2.0 + 13.3 + 18.7 + 2.0
SERVE_TMU = 18.4 + 2.0 + 15.6 + L.DRAIN_S[0] / TMU_S + 27.0 + 16.2 + 2 * 6.0 + 30.0 + 16.2 + 2.0
DROP_ELEMENTS = {"reaches": 1, "grasps": 1, "moves_approximate": 1, "moves_exact": 1, "releases": 1}
BATCH_ELEMENTS = {"reaches": 2, "grasps": 2, "moves_approximate": 6, "moves_exact": 2, "precise_positions": 1, "releases": 2}  # fmt: skip
TMU = {DROP: DROP_TMU, ONE: DROP_TMU + SERVE_TMU, TWO: 2 * (DROP_TMU + SERVE_TMU)}
ELEMENTS = {DROP: DROP_ELEMENTS, ONE: BATCH_ELEMENTS, TWO: {element: 2 * n for element, n in BATCH_ELEMENTS.items()}}
HUMAN_TIME = {
    task: HumanTime(
        elements=ELEMENTS[task], seconds=round(tmu * TMU_S, 1), low=round(0.8 * tmu * TMU_S, 1), high=round(1.5 * tmu * TMU_S, 1),
        basis="MTM-1 element times for a practised cook at the fryer, with the 5 s a basket is held to drain; the minutes the food cooks and reading the chart are not in it",
    )
    for task, tmu in TMU.items()
}  # fmt: skip
