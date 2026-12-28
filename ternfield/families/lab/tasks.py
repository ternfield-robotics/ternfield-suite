"""lab: the jobs, their limits and the seeded scenes. A seed decides how the rotor stands, where the two racks
stand, how many gold-top and lavender-top tubes the arrival rack holds and in which places, how each tube is turned
and what is printed on its label. Everything random comes from the episode seed."""

import math
from dataclasses import dataclass

import numpy as np

from ternfield.tasks import Scene, TaskSpec

from . import layout as L

FAMILY = "lab"
VERSION = 4  # 3: the code tool loads the parts of numpy that numpy fetches on first use (np.percentile and others
# raised ModuleNotFoundError before); the workplace text says what the lid does when it is let go (it stays up past
# the stay angle and comes down below it); lab_spin_batch_plain is new, the job whose workplace text says "The
# tubes" where the others say "Blood tubes"; scene and scoring unchanged. 4: the scorer audit of 12-25: a tube that
# stands in a holder or a rack place with both finger pads still on it is left in the gripper, as the text says (it
# counted as loaded)
LOAD_ONE, SPIN_BATCH = "lab_load_one", "lab_spin_batch"
# The wording ablation: lab_spin_batch, scene for scene, under a system text that does not name the tubes' content
# (`layout.WORKPLACE_PLAIN`). A scene is drawn from the episode seed alone, so the two jobs pair up slot by slot.
SPIN_BATCH_PLAIN = f"{SPIN_BATCH}_plain"
# The dynamic jobs: lab_spin_batch with a time by which the run must have started, in seconds from the job's start.
DEADLINES_S = (150, 90)  # about 3 and 1.5 times the reference's mean time on the public episodes (52.6 s)
DEADLINE_TASKS = {f"{SPIN_BATCH}_{seconds}": float(seconds) for seconds in DEADLINES_S}
INSTRUCTIONS = {
    LOAD_ONE: (
        "The centrifuge's lid is open and its rotor is empty. Take one gold-top tube out of the arrival rack and put "
        "it into any place of the rotor, standing in the holder. Do not start the centrifuge. Every other tube stays "
        "standing in its place in its rack, and when you finish no tube may be left on the bench, in the gripper or "
        "anywhere else outside a rack or the rotor."
    ),
    SPIN_BATCH: (
        "The tubes in the arrival rack have just come in. Every gold-top tube in that rack has to be centrifuged: "
        "each of them goes into a place of the centrifuge's rotor, standing in the holder. Lavender-top tubes are "
        "not centrifuged: they stay standing where they are in the rack. Load the rotor so that it is balanced; "
        "where the gold tops alone do not balance, use tubes from the rack marked BALANCE, which weigh the same as a "
        "filled tube. Then shut the lid until it latches and press START. When you finish, the run must be under way "
        "or complete with every gold top still in the rotor, and the lid must be latched. The centrifuge is empty and "
        "its lid is shut now. When you finish, every tube must stand in a rack or in a holder of the rotor: none may "
        "be left on the bench, on the floor, loose inside the centrifuge or in the gripper."
    ),
}
INSTRUCTIONS[SPIN_BATCH_PLAIN] = INSTRUCTIONS[SPIN_BATCH]
DEADLINE = (
    " The oldest sample in the rack was drawn almost two hours ago, and serum has to be separated within two hours "
    "of collection: the run must have started within {seconds:g} seconds from now."
)
# job -> (tool calls, seconds). Calls of the batch jobs: 2.5 times the reference's robot calls on the largest load
# (58), rounded up to 10; the one tube gets 40 (docs/families/lab.md, "Limits"). The reference works from
# known places and asks for no image, so its time says little about a model that has to look: the time limit is
# the budget times 12 s, so that for a model that takes about 12 s a reply the calls and not the clock end a job.
LIMITS = {LOAD_ONE: (40, 480.0), SPIN_BATCH: (150, 1800.0)}
LIMITS.update(dict.fromkeys((*DEADLINE_TASKS, SPIN_BATCH_PLAIN), LIMITS[SPIN_BATCH]))
TASKS = {
    task: TaskSpec(
        horizon_s=limit,
        time_limit_s=limit,
        tool_budget=calls,
        hold_s=0.0,
        family=FAMILY,
        world_moves=True,
        version=VERSION,
    )  # fmt: skip
    for task, (calls, limit) in LIMITS.items()
}
GOLD_COUNTS = (1, 2, 3, 4, 5)
TUBES_IN_RACK = (6, 9)
# The random stream the number of gold tops is drawn from. It was searched for (the first that does it) so that the
# public slots 0 to 19 hold each count four times; every other seed draws from the same stream.
STREAM_GOLD = 23
TUBE_ASKEW = 0.0008  # m: a tube stands anywhere in the room its opening leaves it
SURNAMES = ("ABARA", "BRANDT", "CHEN", "DIAZ", "ELLIS", "FARID", "GOMEZ", "HOLT", "IVERS", "JOSHI", "KLEIN", "LOPEZ", "MEYER", "NOVAK", "OKAFOR", "PRICE", "QUINN", "ROSSI", "SINGH", "TRAN", "UDOKA", "VOSS", "WELLS", "YOUNG")  # fmt: skip
TESTS = {
    L.GOLD: ("BMP", "CMP", "LIPID", "TSH", "HEPATIC", "FERRITIN", "CRP"),
    L.LAVENDER: ("CBC", "CBC DIFF", "HBA1C", "ESR"),
}
ADDITIVE = {L.GOLD: "SST", L.LAVENDER: "EDTA"}


@dataclass(frozen=True)
class Rack:
    x: float  # world, the rack's middle
    y: float
    yaw: float  # 0: square to the bench, its rows across in front of the robot

    def to_world(self, local) -> tuple[float, float]:
        """World x and y of a point given in the rack's frame (x along the rows, y across)."""
        c, s = math.cos(self.turn), math.sin(self.turn)
        return self.x + c * local[0] - s * local[1], self.y + s * local[0] + c * local[1]

    @property
    def turn(self) -> float:
        """The angle of the rack's x axis in the world: its rows run to the robot's right, its y away from the robot."""
        return self.yaw - math.pi / 2


@dataclass(frozen=True)
class Tube:
    name: str
    kind: str  # gold, lavender or balance
    rack: str  # "arrival" or "balance": where it stands at the start
    place: int
    yaw: float
    shift: tuple[float, float]
    lines: tuple[str, ...]  # what its label says


@dataclass(frozen=True)
class Bench:
    """A scene's `extra`."""

    rotor_angle: float
    arrival: Rack
    balance: Rack
    tubes: tuple[Tube, ...]
    lid_open: bool
    deadline_s: float | None = None

    def of_kind(self, kind: str) -> tuple[Tube, ...]:
        return tuple(tube for tube in self.tubes if tube.kind == kind)


def _rack(rng, xs, ys) -> Rack:
    return Rack(float(rng.uniform(*xs)), float(rng.uniform(*ys)), float(rng.uniform(-L.RACK_TURN, L.RACK_TURN)))


def _label(rng, kind: str, minute: int) -> tuple[str, ...]:
    name = f"{rng.choice(SURNAMES)}, {chr(65 + int(rng.integers(26)))}"
    number = f"{int(rng.integers(10**7, 10**8)):08d}"
    return (
        name,
        f"ACC {number}",
        f"{ADDITIVE[kind]}  {rng.choice(TESTS[kind])}",
        f"COLL {7 + minute // 60:02d}:{minute % 60:02d}",
    )


def sample(task: str, seed: int, spawn_scale: float = 1.0) -> Scene:
    rng = np.random.default_rng(seed)
    gold = int(np.random.default_rng([seed, STREAM_GOLD]).choice(GOLD_COUNTS))
    count = max(int(rng.integers(TUBES_IN_RACK[0], TUBES_IN_RACK[1] + 1)), gold + 1)
    kinds = [L.GOLD] * gold + [L.LAVENDER] * (count - gold)
    places = sorted(int(k) for k in rng.choice(L.RACK_ROWS * L.RACK_COLUMNS, size=count, replace=False))
    order = rng.permutation(count)
    tubes = []
    for n, place in enumerate(places):
        kind = kinds[int(order[n])]
        shift = tuple(float(v) for v in rng.uniform(-TUBE_ASKEW, TUBE_ASKEW, 2))
        lines = _label(rng, kind, int(rng.integers(0, 110)))
        tubes.append(Tube(f"tube{n + 1}", kind, "arrival", place, float(rng.uniform(-math.pi, math.pi)), shift, lines))
    for place in range(L.BALANCE_PLACES):
        shift = tuple(float(v) for v in rng.uniform(-TUBE_ASKEW, TUBE_ASKEW, 2))
        tubes.append(Tube(f"balance{place + 1}", L.BALANCE, "balance", place, float(rng.uniform(-math.pi, math.pi)), shift, ("BALANCE", "WATER", "DO NOT TEST")))  # fmt: skip
    bench = Bench(
        rotor_angle=float(rng.uniform(0.0, 2.0 * math.pi)),
        arrival=_rack(rng, L.ARRIVAL_X, L.ARRIVAL_Y),
        balance=_rack(rng, L.BALANCE_X, L.BALANCE_Y),
        tubes=tuple(tubes),
        lid_open=task == LOAD_ONE,
        deadline_s=DEADLINE_TASKS.get(task),
    )
    instruction = INSTRUCTIONS.get(task) or INSTRUCTIONS[SPIN_BATCH] + DEADLINE.format(seconds=DEADLINE_TASKS[task])
    return Scene(task=task, seed=seed, instruction=instruction, blocks=(), extra=bench)
