"""Success predicates, hold timing and failure diagnosis for every task."""

import numpy as np

from ternfield import families
from ternfield.sim import CONTROL_DT, Sim
from ternfield.tasks import TASKS, Block, Scene, Zone, stream_length_s

REACH_TOLERANCE = 0.015
REST_SPEED = 0.015
STACK_TOLERANCE = 0.015
HEIGHT_TOLERANCE = 0.006
LIFT_HEIGHT = 0.01
MOVED_DISTANCE = 0.01
LADDER_FAMILIES = ("sort", "tower", "kit")


def _inside(sim: Sim, name: str, zone: Zone) -> bool:
    """The block's centre is over the zone's footprint."""
    return bool(np.all(np.abs(sim.block_pos(name)[:2] - zone.xy) <= zone.half))


def _resting_in(sim: Sim, block: Block, zone: Zone) -> bool:
    """Inside the zone and at the height of a block sitting flat on its surface."""
    height_error = abs(sim.block_pos(block.name)[2] - zone.surface_z - block.size[2] / 2)
    return _inside(sim, block.name, zone) and height_error <= HEIGHT_TOLERANCE


class Judge:
    """Judge for reach, push, pick_place, stack and belt_pick.

    Call `update` after every control step; it tracks how long the task's
    instantaneous condition has held and the events needed to explain a failure."""

    def __init__(self, scene: Scene, sim: Sim):
        self.scene = scene
        self.hold_steps = round(TASKS[scene.task].hold_s / CONTROL_DT)
        self.satisfied_steps = 0
        self.lifted = False
        self.dropped = False
        self.moved = False
        self._was_held = False
        self._start_tcp = sim.tcp_pos()
        target = scene.target_block
        self._start_block = sim.block_pos(target) if target else None
        self._held_since = 0.0
        # belt_pick: when the grip that lifted the named cube closed, how much of the window was left when it
        # came off the carrier, and whether the window closed first.
        self.missed_window = False
        self.time_to_grasp_s: float | None = None
        self.margin_s: float | None = None
        self._time_limit_s = TASKS[scene.task].time_limit_s

    def _marker_distance(self, sim: Sim, colour: str) -> float:
        return float(np.linalg.norm(sim.tcp_pos() - self.scene.marker(colour).xyz))

    def _in_zone(self, sim: Sim) -> bool:
        zone = self.scene.zone
        offset = sim.block_pos(self.scene.target_block)[:2] - zone.xy
        return bool(np.all(np.abs(offset) <= zone.half))

    def _height_error(self, sim: Sim) -> float:
        """How far the target block's centre is from resting on its goal surface."""
        scene = self.scene
        block = scene.block(scene.target_block)
        z = sim.block_pos(block.name)[2]
        if scene.family == "stack":
            base = scene.block(scene.base_block)
            return abs(z - sim.block_pos(base.name)[2] - (block.size[2] + base.size[2]) / 2)
        return abs(z - scene.zone.surface_z - block.size[2] / 2)

    def _placed(self, sim: Sim) -> bool:
        """Position part of the condition, ignoring rest and gripper contact."""
        scene = self.scene
        if scene.family == "reach":
            return self.metrics(sim)["distance"] <= REACH_TOLERANCE
        if self._height_error(sim) > HEIGHT_TOLERANCE:
            return False
        if scene.family == "stack":
            base = scene.block(scene.base_block)
            base_on_table = abs(sim.block_pos(base.name)[2] - base.size[2] / 2) <= HEIGHT_TOLERANCE
            return base_on_table and self.metrics(sim)["distance"] <= STACK_TOLERANCE
        return self._in_zone(sim)

    def _window_left_s(self, sim: Sim) -> float:
        """Seconds until the named cube passes exit_y at the belt speed; negative once it has."""
        belt = self.scene.belt
        y = sim.block_pos(self.scene.target_block)[1]
        return float(belt.direction * (belt.exit_y - y) / belt.speed)

    def _other_cube_in_tray(self, sim: Sim) -> bool:
        zone = self.scene.zone
        others = [b.name for b in self.scene.blocks if b.name != self.scene.target_block]
        return any(_inside(sim, name, zone) for name in others)

    def satisfied(self, sim: Sim) -> bool:
        scene = self.scene
        if self.missed_window or not self._placed(sim):
            return False
        if scene.family == "reach":
            return True
        involved = [scene.target_block] + ([scene.base_block] if scene.family == "stack" else [])
        if any(sim.block_speed(name) >= REST_SPEED for name in involved):
            return False
        if scene.family == "push":
            return True
        return not any(sim.gripper_contacts(name) for name in involved)

    def update(self, sim: Sim) -> None:
        self.satisfied_steps = self.satisfied_steps + 1 if self.satisfied(sim) else 0
        target = self.scene.target_block
        if target is None:
            self.moved |= float(np.linalg.norm(sim.tcp_pos() - self._start_tcp)) > MOVED_DISTANCE
            return
        pos = sim.block_pos(target)
        self.moved |= float(np.linalg.norm(pos - self._start_block)) > MOVED_DISTANCE
        held = {"left", "right"} <= sim.gripper_contacts(target)
        if held and not self._was_held:
            self._held_since = sim.time
        if held and pos[2] > self._start_block[2] + LIFT_HEIGHT:
            if self.scene.belt is not None and not self.lifted and not self.missed_window:
                self.time_to_grasp_s = self._held_since
                self.margin_s = self._window_left_s(sim)
            self.lifted = True
            self.dropped = False
        if self.scene.belt is not None and not self.lifted and self._window_left_s(sim) < 0:
            self.missed_window = True
        if self.lifted and self._was_held and not held:
            commanded_open = sim.target[-1] > sim.gripper_opening() + 0.002
            self.dropped = not commanded_open
        self._was_held = held

    @property
    def succeeded(self) -> bool:
        return self.satisfied_steps >= self.hold_steps

    def metrics(self, sim: Sim) -> dict:
        scene = self.scene
        if scene.family == "reach":
            return {"distance": self._marker_distance(sim, scene.target_marker)}
        pos = sim.block_pos(scene.target_block)
        if scene.family == "stack":
            goal_xy = sim.block_pos(scene.base_block)[:2]
        else:
            goal_xy = np.array(scene.zone.xy)
        metrics = {
            "distance": float(np.linalg.norm(pos[:2] - goal_xy)),
            "height_error": self._height_error(sim),
            "speed": sim.block_speed(scene.target_block),
        }
        if scene.belt is not None:
            metrics["time_to_grasp_s"] = self.time_to_grasp_s
            metrics["margin_s"] = self.margin_s
        return metrics

    def diagnosis(self, sim: Sim) -> str | None:
        """Why the episode failed, judged on the final state; None on success."""
        if self.succeeded:
            return None
        task = self.scene.family
        if task == "reach":
            if not self.moved:
                return "no_motion"
            at_marker = any(self._marker_distance(sim, m.colour) <= REACH_TOLERANCE for m in self.scene.markers)
            return "wrong_target" if at_marker else "target_not_reached"
        if task == "push":
            if not self.moved:
                return "block_not_moved"
            return "unstable" if self._in_zone(sim) else "block_outside_zone"
        if task == "belt_pick":
            if not self.lifted and self._other_cube_in_tray(sim):
                return "wrong_object"
            if self.missed_window or (not self.lifted and sim.time >= self._time_limit_s):
                return "missed_window"
        if not self.lifted:
            return "never_grasped"
        if sim.gripper_contacts(self.scene.target_block):
            return "still_held"
        if self._placed(sim):
            return "unstable"
        if self.dropped:
            return "dropped"
        return "misaligned" if task == "stack" else "placed_outside_zone"


class LadderJudge:
    """Judge for sort_K, tower_K and kit_K: every item has to be right, and partial progress is counted.

    An item is right when its cube is where the task wants it, at rest and not
    touched by the gripper. For sort and kit that is resting on the floor of the
    right tray; for tower it is resting centred on the cube below it, counted
    from the bottom up to the first cube that is not.
    """

    def __init__(self, scene: Scene, sim: Sim):
        self.scene = scene
        self.hold_steps = round(TASKS[scene.task].hold_s / CONTROL_DT)
        self.satisfied_steps = 0
        self.lifted = False
        self._start = {name: sim.block_pos(name) for name in scene.targets}
        self._start_distractors = {b.name: sim.block_pos(b.name) for b in scene.blocks if b.name not in scene.targets}

    def _tray_for(self, name: str) -> Zone:
        if self.scene.family == "kit":
            return self.scene.zone
        colour = self.scene.block(name).colour
        return next(zone for zone in self.scene.zones if zone.colour == colour)

    def _rests_on(self, sim: Sim, upper: str, lower: str) -> bool:
        """`upper` sits on `lower`, at the height two stacked cubes have; alignment is not checked."""
        scene = self.scene
        offset = sim.block_pos(upper) - sim.block_pos(lower)
        height = (scene.block(upper).size[2] + scene.block(lower).size[2]) / 2
        return abs(offset[2] - height) <= HEIGHT_TOLERANCE and float(np.linalg.norm(offset[:2])) <= height

    def _placed_items(self, sim: Sim) -> list[str]:
        """Cubes that are where the task wants them, ignoring rest and gripper contact."""
        scene = self.scene
        if scene.family != "tower":
            return [name for name in scene.targets if _resting_in(sim, scene.block(name), self._tray_for(name))]
        base = scene.block(scene.targets[0])
        if abs(sim.block_pos(base.name)[2] - base.size[2] / 2) > HEIGHT_TOLERANCE:
            return []
        placed = []
        for lower, upper in zip(scene.targets, scene.targets[1:]):
            offset = sim.block_pos(upper)[:2] - sim.block_pos(lower)[:2]
            if not self._rests_on(sim, upper, lower) or float(np.linalg.norm(offset)) > STACK_TOLERANCE:
                break
            placed.append(upper)
        return placed

    def _settled(self, sim: Sim, name: str) -> bool:
        return sim.block_speed(name) < REST_SPEED and not sim.gripper_contacts(name)

    def _items_total(self) -> int:
        """Placements the task asks for; the bottom cube of a tower stays where it is."""
        return len(self.scene.targets) - (self.scene.family == "tower")

    def _distractors_in_tray(self, sim: Sim) -> int:
        if self.scene.family != "kit":
            return 0
        return sum(_inside(sim, name, self.scene.zone) for name in self._start_distractors)

    def _items_correct(self, sim: Sim) -> int:
        placed = self._placed_items(sim)
        if self.scene.family != "tower":
            return sum(self._settled(sim, name) for name in placed)
        # A tower counts up to the first cube that is still moving or held, base included.
        if not self._settled(sim, self.scene.targets[0]):
            return 0
        settled = [self._settled(sim, name) for name in placed]
        return settled.index(False) if False in settled else len(settled)

    def satisfied(self, sim: Sim) -> bool:
        return self._items_correct(sim) == self._items_total() and self._distractors_in_tray(sim) == 0

    def update(self, sim: Sim) -> None:
        self.satisfied_steps = self.satisfied_steps + 1 if self.satisfied(sim) else 0
        if not self.lifted:
            self.lifted = any(
                {"left", "right"} <= sim.gripper_contacts(name) and sim.block_pos(name)[2] > start[2] + LIFT_HEIGHT
                for name, start in self._start.items()
            )

    @property
    def succeeded(self) -> bool:
        return self.satisfied_steps >= self.hold_steps

    def metrics(self, sim: Sim) -> dict:
        metrics = {"items_correct": self._items_correct(sim), "items_total": self._items_total()}
        if self.scene.family == "kit":
            metrics["distractors_in_tray"] = self._distractors_in_tray(sim)
            metrics["distractors_moved"] = sum(
                float(np.linalg.norm(sim.block_pos(name) - start)) > MOVED_DISTANCE
                for name, start in self._start_distractors.items()
            )
        return metrics

    def _misplaced(self, sim: Sim) -> str | None:
        """The label for a cube that was put in a wrong place, if there is one."""
        scene = self.scene
        if scene.family == "kit":
            return "wrong_object" if self._distractors_in_tray(sim) else None
        if scene.family == "sort":
            wrong = any(_inside(sim, n, z) for n in scene.targets for z in scene.zones if z is not self._tray_for(n))
            return "wrong_zone" if wrong else None
        order = scene.targets
        out_of_order = any(
            self._rests_on(sim, upper, lower)
            for upper in order
            for lower in order
            if upper != lower and order.index(upper) != order.index(lower) + 1
        )
        return "wrong_order" if out_of_order else None

    def diagnosis(self, sim: Sim) -> str | None:
        """Why the episode failed, judged on the final state; None on success."""
        if self.succeeded:
            return None
        if not self.lifted:
            return "never_grasped"
        if any(sim.gripper_contacts(name) for name in self.scene.targets):
            return "still_held"
        misplaced = self._misplaced(sim)
        if misplaced:
            return misplaced
        if len(self._placed_items(sim)) == self._items_total():
            return "unstable"
        return "incomplete"


class OrdersJudge:
    """Judge for orders_N: every order has to ship, and the orders shipped are the partial credit.

    The open order is complete when its three cubes rest on the floor of the
    tray, at rest and not touched by the gripper, and the centre of no other
    cube is over the tray. Once that has held for the hold time the judge has
    the simulator ship it, and the count starts again for the next order.
    """

    def __init__(self, scene: Scene, sim: Sim):
        self.scene = scene
        self.hold_steps = round(TASKS[scene.task].hold_s / CONTROL_DT)
        self.satisfied_steps = 0
        self.lifted = False
        self.succeeded = False

    def _open_items(self, sim: Sim) -> tuple[str, ...]:
        orders = self.scene.orders
        return orders[sim.orders_shipped].items if sim.orders_shipped < len(orders) else ()

    def _placed_items(self, sim: Sim) -> list[str]:
        scene = self.scene
        return [name for name in self._open_items(sim) if _resting_in(sim, scene.block(name), scene.zone)]

    def _settled_items(self, sim: Sim) -> int:
        return sum(
            sim.block_speed(name) < REST_SPEED and not sim.gripper_contacts(name) for name in self._placed_items(sim)
        )

    def _distractors_in_tray(self, sim: Sim) -> int:
        wanted = self._open_items(sim)
        others = [block.name for block in sim.present_blocks() if block.name not in wanted]
        return sum(_inside(sim, name, self.scene.zone) for name in others)

    def satisfied(self, sim: Sim) -> bool:
        wanted = self._open_items(sim)
        return bool(wanted) and self._settled_items(sim) == len(wanted) and self._distractors_in_tray(sim) == 0

    def update(self, sim: Sim) -> None:
        self.satisfied_steps = self.satisfied_steps + 1 if self.satisfied(sim) else 0
        if self.satisfied_steps >= self.hold_steps:
            sim.ship_order()
            self.satisfied_steps = 0
            self.succeeded = sim.orders_shipped == len(self.scene.orders)
        if not self.lifted:
            self.lifted = any(
                {"left", "right"} <= sim.gripper_contacts(block.name)
                and sim.block_pos(block.name)[2] > block.size[2] / 2 + LIFT_HEIGHT
                for block in sim.present_blocks()
            )

    def metrics(self, sim: Sim) -> dict:
        per_order = len(self.scene.orders[0].items)
        return {
            "orders_shipped": sim.orders_shipped,
            "orders_total": len(self.scene.orders),
            "items_correct": sim.orders_shipped * per_order + self._settled_items(sim),
            "items_total": len(self.scene.orders) * per_order,
            "distractors_in_tray": self._distractors_in_tray(sim),
        }

    def diagnosis(self, sim: Sim) -> str | None:
        """Why the episode failed, judged on the final state and the open order; None on success."""
        if self.succeeded:
            return None
        if not self.lifted:
            return "never_grasped"
        if any(sim.gripper_contacts(block.name) for block in sim.present_blocks()):
            return "still_held"
        if self._distractors_in_tray(sim):
            return "wrong_object"
        if len(self._placed_items(sim)) == len(self._open_items(sim)):
            return "unstable"
        return "incomplete"


class StreamJudge:
    """Judge for belt_stream_N: every wanted cube in the tray and no other, with the yield as partial credit.

    A cube that rests on the floor of the tray, at rest and not touched by the
    gripper, for the hold time is counted and taken away. A cube that is past
    exit_y, neither held nor over the tray, has left reach and is taken away
    uncounted. The stream is over when every cube has arrived and none is left
    in the world, or at the time limit; only then can the episode succeed.
    """

    def __init__(self, scene: Scene, sim: Sim):
        self.scene = scene
        self.hold_steps = round(TASKS[scene.task].hold_s / CONTROL_DT)
        self.wanted_total = TASKS[scene.task].count
        self.wanted_taken = 0
        self.unwanted_in_tray = 0
        self.lifted = False
        self.over = False
        self._resting_steps: dict[str, int] = {}
        self._time_limit_s = TASKS[scene.task].time_limit_s

    def _wanted(self, block: Block) -> bool:
        return block.colour in self.scene.stream.wanted

    def _settled_in_tray(self, sim: Sim, block: Block) -> bool:
        at_rest = sim.block_speed(block.name) < REST_SPEED and not sim.gripper_contacts(block.name)
        return at_rest and _resting_in(sim, block, self.scene.zone)

    def _left_reach(self, sim: Sim, name: str) -> bool:
        belt = self.scene.belt
        past_exit = belt.direction * (sim.block_pos(name)[1] - belt.exit_y) > 0
        held = {"left", "right"} <= sim.gripper_contacts(name)
        return past_exit and not held and not _inside(sim, name, self.scene.zone)

    def _count(self, block: Block) -> None:
        if self._wanted(block):
            self.wanted_taken += 1
        else:
            self.unwanted_in_tray += 1

    def update(self, sim: Sim) -> None:
        for block in sim.present_blocks():
            name = block.name
            self.lifted |= {"left", "right"} <= sim.gripper_contacts(name) and (
                sim.block_pos(name)[2] > block.base_z + block.size[2] / 2 + LIFT_HEIGHT
            )
            resting = self._resting_steps.get(name, 0) + 1 if self._settled_in_tray(sim, block) else 0
            self._resting_steps[name] = resting
            if resting >= self.hold_steps:
                self._count(block)
            if resting >= self.hold_steps or self._left_reach(sim, name):
                del self._resting_steps[name]
                sim.take_away(name)
        all_gone = sim.arrived == len(self.scene.blocks) and not sim.present_blocks()
        self.over = self.over or all_gone or sim.time >= self._time_limit_s

    def satisfied(self, sim: Sim) -> bool:
        return self.succeeded

    @property
    def succeeded(self) -> bool:
        return self.over and self.wanted_taken == self.wanted_total and self.unwanted_in_tray == 0

    def counts(self, sim: Sim) -> dict:
        """What a worker on the line could have counted so far. A wanted cube is missed once it is gone
        from the world without having been in the tray."""
        arrived = [block for block in self.scene.blocks[: sim.arrived] if self._wanted(block)]
        here = [block for block in sim.present_blocks() if self._wanted(block)]
        return {
            "wanted_taken": self.wanted_taken,
            "wanted_missed": len(arrived) - self.wanted_taken - len(here),
            "unwanted_in_tray": self.unwanted_in_tray,
        }

    def metrics(self, sim: Sim) -> dict:
        return {
            **self.counts(sim),
            "wanted_total": self.wanted_total,
            "yield": self.wanted_taken / self.wanted_total,
            "taken_per_minute": self.wanted_taken / (stream_length_s(self.wanted_total) / 60),
        }

    def diagnosis(self, sim: Sim) -> str | None:
        """Why the episode failed; None on success. A wanted cube that is not in the tray at the end is missed."""
        if self.succeeded:
            return None
        missed = self.wanted_taken < self.wanted_total
        if self.unwanted_in_tray:
            return "both" if missed else "wrong_cube_in_tray"
        if not missed:
            return "incomplete"  # the episode was ended before the stream was over
        if not self.lifted:
            return "never_grasped"
        if any(sim.gripper_contacts(block.name) for block in sim.present_blocks()):
            return "still_held"
        return "missed_wanted"


def make_judge(scene: Scene, sim: Sim):
    """The judge of the scene's task; a registered family (ternfield/families) makes its own."""
    family = families.get(scene.family)
    if family is not None:
        return family.make_judge(scene, sim)
    if scene.family == "orders":
        return OrdersJudge(scene, sim)
    if scene.family == "belt_stream":
        return StreamJudge(scene, sim)
    return LadderJudge(scene, sim) if scene.family in LADDER_FAMILIES else Judge(scene, sim)
