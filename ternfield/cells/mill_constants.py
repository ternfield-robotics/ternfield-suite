"""Constants of the mill that the shop family reads: the wall tolerance, the vise's clamp window, the stack light."""

WALL_TOLERANCE = 0.50
CLAMP_WINDOW = (0.074, 0.076)  # jaw gap in m with a billet clamped the right way
LIGHT_ON = {"green": (0.1, 0.9, 0.25), "yellow": (1.0, 0.8, 0.05), "red": (1.0, 0.1, 0.08)}
LIGHT_OFF = {"green": (0.05, 0.28, 0.1), "yellow": (0.42, 0.34, 0.05), "red": (0.38, 0.06, 0.05)}
