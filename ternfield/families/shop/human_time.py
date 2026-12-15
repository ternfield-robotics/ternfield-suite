"""shop: MTM-1 estimates of the hands-on time a practised operator standing at the machine needs for each job.
Elements: press a button (R40A, AP1), slide the door (R50B, G1A, M90B), take the part out (R60B, G1A, M60B) and put
it in a pocket (M80B, P1SE, RL1), load a billet against the stop (R80B, G1B, M80C with 1 kg, P2SE, AP2). Taking the
blank off the belt is counted as a reach to a part that lies still (R60B, G1A) and a move to the tray (M60B, P1SE,
RL1) at every belt speed: MTM-1 has no element for a part moving at 10 to 80 mm/s, and the wait for the blank to
come within reach is not hands-on time."""

from ternfield.families import HumanTime

from .tasks import BELT_TASKS

TMU_S = 0.036
PRESS = 13.9 + 16.2
DOOR = 18.4 + 2.0 + 27.0
UNLOAD = 21.2 + 2.0 + 20.1 + 23.7 + 5.6 + 2.0
LOAD = 26.0 + 3.5 + 1.03 * 33.0 + 16.2 + 10.6
OFF_BELT = 21.2 + 2.0 + 20.1 + 5.6 + 2.0
TMU = {
    "shop_press_start": PRESS,
    "shop_open_door": DOOR,
    "shop_unload": UNLOAD,
    "shop_change_part": DOOR + PRESS + UNLOAD + LOAD + PRESS + DOOR + PRESS,
    **{task: OFF_BELT for task in BELT_TASKS},
}
ELEMENTS = {
    "shop_press_start": {"reaches": 1, "presses": 1},
    "shop_open_door": {"reaches": 1, "grasps": 1, "moves": 1},
    "shop_unload": {"reaches": 1, "grasps": 1, "moves": 2, "positions": 1, "releases": 1},
    "shop_change_part": {"reaches": 7, "grasps": 4, "moves": 6, "positions": 2, "presses": 3, "releases": 2},
    **{task: {"reaches": 1, "grasps": 1, "moves": 1, "positions": 1, "releases": 1} for task in BELT_TASKS},
}
HUMAN_TIME = {
    task: HumanTime(
        elements=ELEMENTS[task], seconds=round(tmu * TMU_S, 1), low=round(0.8 * tmu * TMU_S, 1), high=round(1.5 * tmu * TMU_S, 1),
        basis="MTM-1 element times for a practised operator at the machine; walking and looking are not in it",
    )
    for task, tmu in TMU.items()
}  # fmt: skip
