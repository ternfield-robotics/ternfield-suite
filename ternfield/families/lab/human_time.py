"""lab: MTM-1 estimates of the hands-on time a practised technician standing at the bench needs for each job.
Elements: move a tube from a rack into a holder (R30B, G1B, M40C, P2SE, RL1), open the lid by its handle (R40A,
G1A, M40B, RL1), shut it and press it onto the latch (R40A, G1A, M40B, AP1), press START (R40A, AP1). The batch
job is counted for the mean load of the public episodes: three gold tops and, in two scenes of five, one balance
tube. Reading the labels and working out the load are not hands-on time."""

from ternfield.families import HumanTime

from .tasks import LOAD_ONE, SPIN_BATCH, TASKS

TMU_S = 0.036
TUBE = 12.8 + 3.5 + 18.7 + 16.2 + 2.0
OPEN = 11.3 + 2.0 + 15.6 + 2.0
SHUT = 11.3 + 2.0 + 15.6 + 16.2
PRESS = 13.9 + 16.2
MEAN_TUBES = 3.4
BATCH_TMU = OPEN + MEAN_TUBES * TUBE + SHUT + PRESS
BATCH_ELEMENTS = {"reaches": 6, "grasps": 5, "moves": 5, "positions": 3, "presses": 2, "releases": 4}
TMU = {task: TUBE if task == LOAD_ONE else BATCH_TMU for task in TASKS}
ELEMENTS = {
    task: {"reaches": 1, "grasps": 1, "moves": 1, "positions": 1, "releases": 1} if task == LOAD_ONE else BATCH_ELEMENTS
    for task in TASKS
}
assert SPIN_BATCH in TMU
HUMAN_TIME = {
    task: HumanTime(
        elements=ELEMENTS[task], seconds=round(tmu * TMU_S, 1), low=round(0.8 * tmu * TMU_S, 1), high=round(1.5 * tmu * TMU_S, 1),
        basis="MTM-1 element times for a practised technician at the bench; reading labels and deciding the load are not in it",
    )
    for task, tmu in TMU.items()
}  # fmt: skip
