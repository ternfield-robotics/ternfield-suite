"""Agent tool interface: a handful of high-level tool calls per episode."""

import hashlib
import io
import math

import mujoco
import numpy as np
from PIL import Image

from ternfield import families
from ternfield.families import BASE_TOOLS, ToolError, notes
from ternfield.ik import N_ARM
from ternfield.judge import REACH_TOLERANCE, make_judge
from ternfield.motion import cartesian_path, reachable
from ternfield.perturb import Perturbation, noise_rng
from ternfield.sim import CONTROL_DT, MAX_OPENING, Sim
from ternfield.tasks import TASKS, sample_scene

WORKSPACE_LOW = np.array([0.10, -0.26, 0.012])
WORKSPACE_HIGH = np.array([0.40, 0.26, 0.13])
MAX_TRAVEL = 0.20
YAW_LIMIT = math.pi / 2
YAW_REPORT_STEP = 1e-4  # yaw is reported to four decimals, so a reported yaw at the limit can exceed it by this much
SETTLE_TIMEOUT = 1.0
GRIPPER_TIMEOUT = 1.5
POSITION_TOLERANCE = 0.005
STILL_JOINT_SPEED = 0.02
STILL_GRIPPER_SPEED = 0.001
STILL_STEPS = 5
MAX_WAIT_S = 5.0
THINK_ENTRY = "_think"  # name under which think time is recorded among the calls; not a tool
IMAGE_SIZE = (320, 240)
CAMERAS = ("overhead", "wrist")


def _round(values, digits=4) -> list[float]:
    return [round(float(v), digits) for v in values]


def _png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class AgentSession:
    """One episode driven through observe / move_tcp / set_gripper / wait / finish.

    Simulated time is the only clock. Tools advance it by as long as they take.
    `think(seconds)` stands for the time the controller spent deciding: in a
    dynamic task the world moves on for `seconds * think_time_scale` with the
    arm's targets held, in a static task the seconds are only recorded.
    """

    def __init__(
        self,
        task: str,
        seed: int,
        observation_mode: str = "state",
        perturbation: Perturbation = Perturbation(),
        think_time_scale: float = 1.0,
        mode=None,
    ):
        if observation_mode not in ("state", "vision"):
            raise ValueError("observation_mode must be 'state' or 'vision'")
        if not _finite_number(think_time_scale) or think_time_scale < 0:
            raise ValueError("think_time_scale must be a finite number, 0 or greater")
        if perturbation.action_delay_steps:
            raise ValueError("action_delay_steps applies to the policy interface only")
        self.task = task
        self.seed = seed
        self.observation_mode = observation_mode
        self.perturbation = perturbation
        self.scene = sample_scene(task, seed, perturbation.spawn_scale)
        self.sim = Sim(self.scene, perturbation)
        self._noise = noise_rng(seed)
        self.judge = make_judge(self.scene, self.sim)
        self.family = families.get(self.scene.family)  # None for the tasks built into the shared files
        self.mode = mode  # a general family: the run's `general.modes.Mode`; None for a scripted run without one
        self.tools = BASE_TOOLS if self.family is None else self.family.offered_tools(mode)  # this run's tools
        self.reply_images = 0  # images handed out since the last think entry, for a tool that limits them per reply
        self.note = ""  # what write_note last stored, for a family with the scratchpad switched on
        self.code = None  # general interface, a run that has run code: the interpreter and its counts (general/code.py)
        self.budget = TASKS[task].tool_budget
        self.dynamic = TASKS[task].dynamic
        self.time_limit_s = TASKS[task].time_limit_s
        self.think_time_scale = think_time_scale
        self.calls: list[dict] = []  # tool calls and think entries in the order they happened
        self.tool_calls = 0
        self.think_time_s = 0.0
        self.invalid_calls = 0
        self.actuation_calls = 0
        self.end_reason: str | None = None
        self._scratch = mujoco.MjData(self.sim.model)
        self._yaw = 0.0

    # -- tools ---------------------------------------------------------------

    def observe(self) -> dict:
        return self._run("observe", {}, self._observe)

    def move_tcp(self, x: float, y: float, z: float, yaw: float | None = None) -> dict:
        args = {"x": x, "y": y, "z": z, "yaw": yaw}
        valid = all(_finite_number(v) for v in (x, y, z)) and (yaw is None or _finite_number(yaw))
        if not valid:
            return self._invalid("move_tcp", args, "x, y, z must be finite numbers; yaw a finite number or null")
        return self._run("move_tcp", args, lambda: self._move_tcp(np.array([x, y, z], dtype=float), yaw))

    def set_gripper(self, opening_m: float) -> dict:
        args = {"opening_m": opening_m}
        if not _finite_number(opening_m):
            return self._invalid("set_gripper", args, "opening_m must be a finite number")
        return self._run("set_gripper", args, lambda: self._set_gripper(float(opening_m)))

    def wait(self, seconds: float) -> dict:
        args = {"seconds": seconds}
        if not _finite_number(seconds) or not 0 < seconds <= MAX_WAIT_S:
            return self._invalid("wait", args, f"seconds must be a number above 0 and at most {MAX_WAIT_S:g}")
        return self._run("wait", args, lambda: self._wait(float(seconds)))

    def finish(self) -> dict:
        return self._run("finish", {}, lambda: {"status": "ok"})

    def call(self, name: str | None, arguments: dict) -> dict:
        """Dispatch a tool call by name, as an LLM tool-use loop would.

        `name=None` stands for a model turn without any tool call; it counts as an invalid call.
        """
        if name is None:
            return self._invalid(None, arguments, "no tool was called")
        tools = {
            "observe": self.observe,
            "move_tcp": self.move_tcp,
            "set_gripper": self.set_gripper,
            "wait": self.wait,
            "finish": self.finish,
        }
        if self.family is not None and name in self.family.extra_tools and name in self.tools:
            return self._family_tool(name, arguments)
        if name not in tools:
            return self._invalid(name, arguments, f"unknown tool {name!r}")
        try:
            return tools[name](**arguments)
        except TypeError as error:
            return self._invalid(name, arguments, str(error))

    def step(self, action: np.ndarray | None = None) -> None:
        """One control step toward `action`, or with the targets held; for the tool handlers of a family."""
        self._step(self.sim.target if action is None else action)

    def think(self, seconds: float, reply: dict | None = None) -> None:
        """Account for `seconds` the controller spent deciding; not a tool and not counted against the budget.

        `reply` is what a controller that charges something other than measured time notes about the reply
        (its output tokens, its measured seconds); it is recorded with the entry and changes nothing."""
        if not _finite_number(seconds) or seconds < 0:
            raise ValueError("think seconds must be a finite number, 0 or greater")
        if self.done:
            return
        self.reply_images = 0
        steps = round(seconds * self.think_time_scale / CONTROL_DT) if self.dynamic else 0
        if self.time_limit_s is not None:
            steps = min(steps, max(0, math.ceil((self.time_limit_s - self.sim.time) / CONTROL_DT)))
        for _ in range(steps):
            self._step(self.sim.target)
        self.think_time_s += seconds
        entry = {"tool": THINK_ENTRY, "args": {"seconds": seconds}, "result": {"steps": steps}}
        self.calls.append(entry if reply is None else {**entry, "reply": reply})
        self._check_outcome()

    def close(self) -> None:
        """Free the renderers and, in a run that ran code, stop the interpreter."""
        if self.code is not None:
            self.code.close()
        self.sim.close()

    # -- episode bookkeeping ---------------------------------------------------

    @property
    def done(self) -> bool:
        return self.end_reason is not None

    @property
    def clock_running(self) -> bool:
        """Whether think time moves the world: a dynamic task with a think time scale above 0."""
        return self.dynamic and self.think_time_scale > 0

    def _invalid(self, name: str, args, message: str) -> dict:
        if self.done:
            return {"status": "episode_over"}
        self.invalid_calls += 1
        result = {"status": "invalid", "error": message, "time_s": round(self.sim.time, 3)}
        return self._record(name, args, result)

    def _run(self, name: str, args: dict, tool) -> dict:
        if self.done:
            return {"status": "episode_over"}
        if name not in self.tools:
            return self._invalid(name, args, f"unknown tool {name!r}")
        if name in ("move_tcp", "set_gripper"):
            self.actuation_calls += 1
        return self._record(name, args, {**tool(), "time_s": round(self.sim.time, 3)})

    def _family_tool(self, name: str, arguments) -> dict:
        """An extra tool of the task's family: counted, recorded and replayed like a base tool."""
        if self.done:
            return {"status": "episode_over"}
        if not isinstance(arguments, dict):
            return self._invalid(name, arguments, "the arguments must be a JSON object")
        try:
            if name == notes.TOOL:
                result = notes.write(self, arguments)
            else:
                result = self.family.call_tool(self, name, arguments)
        except ToolError as error:
            return self._invalid(name, arguments, str(error))
        if name in self.family.actuation_tools:
            self.actuation_calls += 1
        return self._record(name, arguments, {**result, "time_s": round(self.sim.time, 3)})

    def _record(self, name: str, args, result: dict) -> dict:
        logged = dict(result)
        if "images" in logged:
            logged["images"] = {cam: hashlib.sha256(png).hexdigest() for cam, png in logged["images"].items()}
        entry = {"tool": name, "args": args, "result": logged}
        if self.code is not None:
            entry.update(self.code.take_record())
        self.calls.append(entry)
        self.tool_calls += 1
        if name == "finish":
            self._end("finish")
        else:
            self._check_outcome()
        if not self.done and self.tool_calls >= self.budget:
            self._end("budget")
        if self.done:
            result = {**result, "episode_over": True}
        return result

    def _check_outcome(self) -> None:
        """End the episode if the task is complete, or if a dynamic task has run out of time."""
        if self.judge.satisfied(self.sim):
            self._hold()
            if self.judge.succeeded:
                self.end_reason = "success_predicate"
        if not self.done and self.time_limit_s is not None and self.sim.time >= self.time_limit_s:
            self._end("time_limit")
        if not self.done and self.scene.stream is not None and self.judge.over:
            self._end("stream_over")
        if not self.done and self.family is not None and getattr(self.judge, "over", False):
            self._end("task_over")

    def _hold(self) -> None:
        """Run the hold window with the commands frozen."""
        for _ in range(self.judge.hold_steps):
            self._step(self.sim.target)

    def _end(self, reason: str) -> None:
        # The judge of a registered family may run a test of its own in the hold window.
        if self.family is not None and hasattr(self.judge, "closing"):
            self.judge.closing(self.sim)
        self._hold()
        self.end_reason = reason

    def _step(self, action: np.ndarray) -> None:
        self.sim.step(action)
        self.judge.update(self.sim)

    def result(self) -> dict:
        if not self.done:
            raise RuntimeError("episode still running")
        diagnosis = self.judge.diagnosis(self.sim)
        category = diagnosis
        if diagnosis is not None:
            if self.invalid_calls * 2 >= self.tool_calls and self.invalid_calls > 0:
                category = "invalid_calls"
            elif self.end_reason == "budget":
                category = "budget_exhausted"
            elif self.end_reason == "time_limit":
                category = "time_limit"
            elif self.actuation_calls == 0 and self.end_reason != "task_over":
                category = "finished_early"
        return {
            "success": self.judge.succeeded,
            "failure_category": category,
            "diagnosis": diagnosis,
            "end_reason": self.end_reason,
            "tool_calls": self.tool_calls,
            "invalid_calls": self.invalid_calls,
            "sim_time": self.sim.time,
            "think_time_s": round(self.think_time_s, 3),
            "metrics": self.judge.metrics(self.sim),
            "trajectory_sha256": self.sim.trajectory_hash(),
        }

    # -- tool implementations --------------------------------------------------

    def _tcp(self) -> dict:
        return {"xyz": _round(self.sim.tcp_pos()), "yaw": round(self.sim.tcp_heading(), 4)}

    def _observe(self) -> dict:
        obs = self._base_observe()
        if self.family is not None and self.family.observe is not None:
            obs.update(self.family.observe(self))
        if self.family is not None and self.family.notes:
            obs["note"] = self.note
        return obs

    def _instruction(self) -> str:
        """The instruction as it reads now; the judge of a registered family may change it during the episode."""
        if self.family is not None and hasattr(self.judge, "instruction"):
            return self.judge.instruction(self.sim)
        return self.sim.instruction

    def _base_observe(self) -> dict:
        sim, scene = self.sim, self.scene
        observed = self.perturbation.noisy
        if sim.cell is not None:
            return self._cell_observe()
        obs = {
            "instruction": self._instruction(),
            "tcp": self._tcp(),
            "gripper_opening": round(sim.gripper_opening(), 4),
            "tool_calls_used": self.tool_calls + 1,
            "tool_call_budget": self.budget,
        }
        if self.time_limit_s is not None:
            obs["time_limit_s"] = round(self.time_limit_s, 3)
        if scene.orders:
            obs["orders"] = {"shipped": sim.orders_shipped, "total": len(scene.orders)}
        if scene.stream is not None:
            obs["stream"] = {"wanted_colours": list(scene.stream.wanted), **self.judge.counts(sim)}
        if scene.belt is not None:
            belt = scene.belt
            obs["belt"] = {"direction": belt.direction, "speed_m_s": belt.speed, "exit_y": round(belt.exit_y, 4)}
        if self.observation_mode == "vision":
            width, height = IMAGE_SIZE
            obs["images"] = {cam: _png(sim.render(cam, width, height)) for cam in CAMERAS}
            obs["cameras"] = {
                cam: {"intrinsics": sim.camera_intrinsics(cam, width, height), "extrinsics": sim.camera_extrinsics(cam)}
                for cam in CAMERAS
            }
            return obs
        obs["holding"] = sim.held_block()
        obs["blocks"] = [
            {
                "name": block.name,
                "colour": block.colour,
                "size": _round(block.size),
                "xyz": _round(observed(self._noise, sim.block_pos(block.name))),
                "yaw": round(sim.block_yaw(block.name), 4),
            }
            for block in sim.present_blocks()
        ]
        if self.dynamic:
            for entry in obs["blocks"]:
                entry["velocity"] = _round(sim.block_velocity(entry["name"]))
        zones = [
            {
                "kind": zone.kind,
                "colour": zone.colour,
                "centre_xy": _round(zone.xy),
                "half_width": zone.half,
                "surface_z": zone.surface_z,
            }
            for zone in scene.zones
        ]
        if len(zones) == 1:
            obs["zone"] = zones[0]
        elif zones:
            obs["zones"] = zones
        if scene.markers:
            obs["markers"] = [{"colour": m.colour, "xyz": _round(observed(self._noise, m.xyz))} for m in scene.markers]
            obs["reach_tolerance"] = REACH_TOLERANCE
        return obs

    def _cell_observe(self) -> dict:
        """What the shared code observes in a family's own cell; the family's `observe` adds the rest."""
        obs = {
            "instruction": self._instruction(),
            "tool_calls_used": self.tool_calls + 1,
            "tool_call_budget": self.budget,
        }
        if self.time_limit_s is not None:
            obs["time_limit_s"] = round(self.time_limit_s, 3)
        if self.observation_mode == "vision":
            obs.update(self.camera_images(self.sim.cell.cameras))
        return obs

    def camera_images(self, cameras) -> dict:
        """`images` (PNG bytes per camera) and `cameras` (intrinsics and pose) of a family's own cell."""
        sim, (width, height) = self.sim, self.sim.cell.image_size
        return {
            "images": {cam: _png(sim.render(cam, width, height)) for cam in cameras},
            "cameras": {
                cam: {"intrinsics": sim.camera_intrinsics(cam, width, height), "extrinsics": sim.camera_extrinsics(cam)}
                for cam in cameras
            },
        }

    def _move_tcp(self, goal: np.ndarray, yaw: float | None) -> dict:
        sim = self.sim
        clamped = False
        inside = np.clip(goal, WORKSPACE_LOW, WORKSPACE_HIGH)
        clamped |= not np.array_equal(inside, goal)
        start = sim.tcp_pos()
        distance = float(np.linalg.norm(inside - start))
        if distance > MAX_TRAVEL:
            inside = start + (inside - start) * (MAX_TRAVEL / distance)
            clamped = True
        yaw_goal = self._yaw if yaw is None else float(np.clip(yaw, -YAW_LIMIT, YAW_LIMIT))
        clamped |= yaw is not None and abs(yaw_goal - yaw) > YAW_REPORT_STEP
        # The heading, not the yaw folded to half a turn: a fold at the limit would make the path turn the wrist round.
        yaw_start = sim.tcp_heading()

        q = sim.target[:N_ARM].copy()
        if not reachable(sim.model, self._scratch, sim.tcp_site, inside, yaw_goal, q):
            return {"status": "unreachable", "tcp": self._tcp()}
        self._yaw = yaw_goal

        gripper = sim.target[N_ARM]
        for q in cartesian_path(sim.model, self._scratch, sim.tcp_site, start, yaw_start, inside, yaw_goal, q):
            self._step(np.append(q, gripper))

        still = 0
        for _ in range(round(SETTLE_TIMEOUT / CONTROL_DT)):
            still = still + 1 if np.max(np.abs(sim.joint_vel())) < STILL_JOINT_SPEED else 0
            if still >= STILL_STEPS:
                break
            self._step(np.append(q, gripper))
        error = float(np.linalg.norm(sim.tcp_pos() - inside))
        if error <= POSITION_TOLERANCE:
            status = "clamped" if clamped else "ok"
        elif still >= STILL_STEPS:
            status = "blocked"
            self._step(np.append(sim.joint_pos(), gripper))
        else:
            status = "timeout"
        return {"status": status, "tcp": self._tcp()}

    def _wait(self, seconds: float) -> dict:
        for _ in range(max(1, round(seconds / CONTROL_DT))):
            self._step(self.sim.target)
        return {"status": "ok"}

    def _set_gripper(self, opening: float) -> dict:
        sim = self.sim
        wanted = float(np.clip(opening, 0.0, MAX_OPENING))
        action = np.append(sim.target[:N_ARM], wanted)
        still = 0
        for _ in range(round(GRIPPER_TIMEOUT / CONTROL_DT)):
            self._step(action)
            ramp_done = sim.target[N_ARM] == wanted
            still = still + 1 if ramp_done and sim.gripper_speed() < STILL_GRIPPER_SPEED else 0
            if still >= STILL_STEPS:
                break
        return {
            "status": "clamped" if wanted != opening else "ok",
            "gripper_opening": round(sim.gripper_opening(), 4),
            "holding": sim.held_block(),
        }
