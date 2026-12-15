"""Baselines that drive an AgentSession through its tools only.

`think_s` is the time a scripted controller pretends to need for each decision
(`--think-time`). A decision is every point where the controller commits to
what it does next: for the reference, once per observe-plan-act group, after
the observation and before the first action of the plan, which is where a
model's latency falls; for idle and random, before every call.
"""

import numpy as np

from ternfield.agent import WORKSPACE_HIGH, WORKSPACE_LOW, YAW_LIMIT, AgentSession
from ternfield.controllers import reference_belt
from ternfield.controllers.reference import plan, roles
from ternfield.judge import LADDER_FAMILIES
from ternfield.sim import MAX_OPENING


def _misread(view: dict, role: int) -> None:
    """Rewrite the instruction so that one of the objects it names becomes a distractor of the same kind."""
    named = roles(view)
    distractor = next(t["colour"] for t in view["blocks"] + view.get("markers", []) if t["colour"] not in named)
    view["instruction"] = view["instruction"].replace(named[role], distractor)


def _misread_ladder(view: dict, family: str) -> None:
    """The same kind of mistake for a ladder task: swapped trays, reversed tower, one wrong cube in the kit."""
    if family == "sort":
        first, second = view["zones"]
        first["colour"], second["colour"] = second["colour"], first["colour"]
    elif family == "tower":
        head, order = view["instruction"].rstrip(".").split(": ")
        view["instruction"] = f"{head}: {', '.join(reversed(order.split(', ')))}."
    else:
        _misread(view, 0)


def run_reference(session: AgentSession, wrong_object: bool = False, think_s: float = 0.0) -> None:
    """Observe, think, plan one attempt, execute, repeat until the episode ends.

    With wrong_object the planner acts on a distractor instead of an object the
    instruction names: the object to move, or for stack in half of the episodes
    the cube to stack on. In the ladder tasks it sorts into the swapped trays,
    builds the tower in reverse order, or kits a cube that was not asked for.
    """
    family = session.scene.family
    wrong_role = session.seed % 2 if family == "stack" else 0
    while not session.done:
        view = session.observe()
        session.think(think_s)
        if session.done:
            return
        if wrong_object and family in LADDER_FAMILIES:
            _misread_ladder(view, family)
        elif wrong_object:
            _misread(view, wrong_role)
        steps = plan(view, session.task)
        if not steps:
            session.finish()  # nothing left to do that this planner knows of
        for step in steps:
            result = session.call(step["tool"], step["args"])
            closed_on_nothing = step["args"].get("opening_m") == 0.0 and result.get("holding") is None
            if session.done or closed_on_nothing:
                break


def run_idle(session: AgentSession, think_s: float = 0.0) -> None:
    session.think(think_s)
    session.finish()


def run_random(session: AgentSession, think_s: float = 0.0) -> None:
    """Uniformly random valid move_tcp / set_gripper calls until the budget runs out.

    A registered family that offers no set_gripper gets moves only, one that offers no move_tcp invalid calls."""
    rng = np.random.default_rng([session.seed, 2])
    while not session.done:
        session.think(think_s)
        if session.done:
            return
        if rng.random() < 0.5 or "set_gripper" not in session.tools:
            x, y, z = rng.uniform(WORKSPACE_LOW, WORKSPACE_HIGH)
            session.move_tcp(float(x), float(y), float(z), float(rng.uniform(-YAW_LIMIT, YAW_LIMIT)))
        else:
            session.set_gripper(float(rng.uniform(0.0, MAX_OPENING)))


def run_controller(session: AgentSession, controller: str, think_s: float = 0.0) -> None:
    if session.family is not None and controller in session.family.controllers:
        session.family.controllers[controller](session, think_s)
    elif session.family is not None and controller not in ("idle", "random"):
        raise ValueError(f"the {session.family.name} tasks have no controller {controller!r}")
    elif controller == "idle":
        run_idle(session, think_s)
    elif controller == "random":
        run_random(session, think_s)
    elif controller not in ("reference", "reference_naive", "wrong_object", "take_everything"):
        raise ValueError(f"unknown controller {controller!r}")
    elif session.scene.stream is not None and controller != "reference_naive":
        takes = {"reference": "wanted", "wrong_object": "unwanted", "take_everything": "all"}[controller]
        reference_belt.run_stream(session, think_s, takes)
    elif controller == "take_everything":
        raise ValueError("take_everything is a controller for the belt_stream tasks only")
    elif session.scene.belt is not None:
        reference_belt.run(session, think_s, controller != "reference_naive", controller == "wrong_object")
    elif controller == "reference_naive":
        raise ValueError("reference_naive is a controller for the belt_pick tasks only")
    else:
        run_reference(session, controller == "wrong_object", think_s)
