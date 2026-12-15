"""Task families as plug-ins: one package under `ternfield/families/<name>/` and one line in `REGISTERED` below.

A family module builds a `Family` and binds it to the name `FAMILY`. The shared code (sampler, model, simulator,
judge, agent session, controllers, CLIs) asks this registry and holds no family-specific code. The hooks and their
signatures are the fields of `Family` below; `shop`, `pick`, `fridge`, `lab` and `fry` are the families in this release.
"""

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field

from ternfield.tasks import TASKS

BASE_TOOLS = ("observe", "move_tcp", "set_gripper", "wait", "finish")
REQUIRED_TOOLS = ("observe", "finish")  # the controllers shared by all families rely on these two
RESERVED_CONTROLLERS = ("llm", "program", "policy")
OBSERVATION_MODES = ("state", "vision")

# The one line a new family adds: the name of its package under ternfield/families/.
REGISTERED = ("shop", "pick", "fridge", "lab", "fry")


class ToolError(ValueError):
    """Raised by a family's tool handler for a call it refuses; the session records an invalid call with the text."""


from ternfield.families import notes  # noqa: E402  (it raises ToolError)


# A family's jobs are long. Without this paragraph a model may hand the turn back after a few steps, as it would
# to a person in a chat, and then end the episode when the harness asks it to call a tool or finish.
UNATTENDED = (
    "You work unattended. Nobody reads or answers your replies during the episode, and a reply without a tool call "
    "changes nothing. Keep working until the job in the instruction is done. Call finish only then, or when there "
    "is nothing more you can do for it."
)


@dataclass(frozen=True)
class HumanTime:
    """A task's human time: counts per element of the family's `human_time.ELEMENTS` and MTM-1 seconds."""

    elements: dict[str, float]
    seconds: float
    low: float
    high: float
    basis: str  # starts with "MTM-1"


@dataclass(frozen=True)
class CellProfile:
    """A family's own robot cell in place of the desk arm: the whole model, how the arm is driven, what the model
    is told about it, and how a replay is filmed. The shared simulator, session, run loop and records stay as they
    are; a family with a cell offers no base `move_tcp` or `set_gripper` and brings its own motion tools."""

    build_model: Callable  # (scene: Scene, perturbation: Perturbation) -> mujoco.MjModel
    tcp_site: str  # the site that is the TCP; the arm's six joints and position actuators come first in the model
    home_arm: tuple[float, ...]  # joint angles at time 0
    max_joint_speed: tuple[float, ...]  # rad/s per joint: how fast `Sim.step` lets the joint targets move
    system_prompt: dict  # observation mode -> the system prompt before the family's paragraph
    policy_prompt: dict = field(default_factory=dict)  # name of the run's mode -> the system prompt of that mode
    # job -> {name of the run's mode -> system prompt}, for a job whose text differs from the family's
    task_prompt: dict = field(default_factory=dict)
    cameras: tuple[str, ...] = ()  # the cameras whose images a vision-mode observe carries
    image_size: tuple[int, int] = (640, 480)
    tool_descriptions: dict = field(default_factory=dict)  # base tool -> description that replaces the desk arm's
    # (contract: dict, speed: int, label: str | None) -> filming object: `frame(sim)`, `closing(sim, result)`, and,
    # if it shows the controller's actions, `begin(tool, args, now)` and `end(result, now)`. `label` names the controller
    video: Callable | None = None
    settle_steps: int = 0  # control steps before time 0
    # The position actuators `Sim.step` drives, in the order of `home_arm` and `max_joint_speed`, for a robot whose
    # driven joints are not the model's first six; empty for those.
    drives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Family:
    name: str  # the `family` of every TaskSpec in `tasks`
    tasks: dict  # task name -> TaskSpec
    sample: Callable  # (task: str, seed: int, spawn_scale: float) -> Scene
    build: Callable | None  # (spec: mujoco.MjSpec, scene: Scene, perturbation: Perturbation) -> None; None with `cell`
    make_judge: Callable  # (scene: Scene, sim: Sim) -> judge
    controllers: dict  # name -> run(session: AgentSession, think_s: float) -> None; must hold "reference"
    human_time: dict  # task name -> HumanTime
    start: Callable | None = None  # (sim: Sim) -> the family's mutable episode state, kept as sim.state
    on_step: Callable | None = None  # (sim: Sim) -> bytes | None, after every control step; bytes go into the hash
    base_tools: tuple[str, ...] = BASE_TOOLS  # the base tools the family offers
    tool_specs: tuple[dict, ...] = ()  # the extra tools, as OpenAI function specs
    call_tool: Callable | None = None  # (session: AgentSession, name: str, args: dict) -> result dict
    actuation_tools: tuple[str, ...] = ()  # extra tools that count as acting, for the `finished_early` category
    observe: Callable | None = None  # (session: AgentSession) -> dict merged into every observe result
    prompt: dict = field(default_factory=dict)  # observation mode -> paragraph appended to the system prompt
    notes: bool = False  # switch on the shared scratchpad: write_note, `note` in observe, window_8 history
    cell: CellProfile | None = None  # the family's own robot cell; None for the desk arm
    # The family's tools are the general robot interface (ternfield/general): no base tools, the whole system
    # prompt is the cell's, and the run's mode (general/modes.py) says which of the tools are offered.
    general: bool = False

    @property
    def extra_specs(self) -> tuple[dict, ...]:
        """The specs of the tools beyond the base tools: the family's own and, with `notes`, write_note."""
        return (*self.tool_specs, notes.TOOL_SPEC) if self.notes else self.tool_specs

    @property
    def extra_tools(self) -> tuple[str, ...]:
        return tuple(spec["name"] for spec in self.extra_specs)

    def prompt_text(self, observation_mode: str) -> str:
        """What the family adds to the system prompt: its paragraph, the one on working unattended and, with
        `notes`, the sentence on the note."""
        return self.prompt[observation_mode] + f"\n\n{UNATTENDED}" + (f"\n\n{notes.PROMPT}" if self.notes else "")

    @property
    def tool_names(self) -> tuple[str, ...]:
        return (*self.base_tools, *self.extra_tools)

    def offered_tools(self, mode=None) -> tuple[str, ...]:
        """The tools of a run: all of them, or for a general family in a `mode` those the mode offers. A scripted
        controller's run has no mode unless it is given one."""
        if not self.general or mode is None:
            return self.tool_names
        return tuple(name for name in self.tool_names if mode.offers(name))


FAMILIES: dict[str, Family] = {}


def _check(family: Family, known_tasks: dict) -> None:
    def refuse(problem: str):
        raise ValueError(f"task family {family.name!r}: {problem}")

    if family.name in FAMILIES or any(spec.family == family.name for spec in known_tasks.values()):
        refuse("the name is taken")
    for task, spec in family.tasks.items():
        if task in known_tasks:
            refuse(f"the task name {task!r} is taken")
        if spec.family != family.name:
            refuse(f"the spec of {task!r} names the family {spec.family!r}")
    if set(family.human_time) != set(family.tasks):
        refuse("human_time needs exactly one entry per task")
    if "reference" not in family.controllers or set(family.controllers) & set(RESERVED_CONTROLLERS):
        refuse(f"controllers must hold 'reference' and none of {RESERVED_CONTROLLERS}")
    if family.general and (family.base_tools or family.notes or family.cell is None):
        refuse("a general family has a cell of its own, no base tools and no note")
    if not family.general and not set(REQUIRED_TOOLS) <= set(family.base_tools) <= set(BASE_TOOLS):
        refuse(f"base_tools must be among {BASE_TOOLS} and hold {REQUIRED_TOOLS}")
    extra = family.extra_tools
    taken = set(family.base_tools) if family.cell is not None else set(BASE_TOOLS)
    if len(set(extra)) != len(extra) or set(extra) & taken:
        refuse("extra tools need names of their own")
    if family.cell is not None and set(family.base_tools) & {"move_tcp", "set_gripper"}:
        refuse("a family with a cell of its own brings its own motion tools")
    if family.cell is not None and set(family.cell.system_prompt) != set(OBSERVATION_MODES):
        refuse(f"the cell needs a system prompt for each of {OBSERVATION_MODES}")
    if family.tool_specs and family.call_tool is None:
        refuse("extra tools need call_tool")
    if not set(family.actuation_tools) <= {spec["name"] for spec in family.tool_specs}:
        refuse("actuation_tools must be extra tools")
    if set(family.prompt) != set(OBSERVATION_MODES):
        refuse(f"prompt needs a paragraph for each of {OBSERVATION_MODES}")


def register(family: Family) -> None:
    """Add the family to the registry and its tasks to `TASKS`."""
    _check(family, TASKS)
    FAMILIES[family.name] = family
    TASKS.update(family.tasks)


def get(name: str) -> Family | None:
    """The registered family of that name; None for the families built into the shared files."""
    return FAMILIES.get(name)


def of_task(task: str) -> Family | None:
    return FAMILIES.get(TASKS[task].family)


def cell_of(family_name: str) -> CellProfile | None:
    """The cell profile of a family; None for the desk arm."""
    family = FAMILIES.get(family_name)
    return None if family is None else family.cell


# Runs when `ternfield` itself is imported (see ternfield/__init__.py), after ternfield.tasks and before any other
# module of the suite, so a family module may import any of them except the ones that read TASKS when they are
# imported (the CLIs run and validate).
for _name in REGISTERED:
    register(importlib.import_module(f"{__name__}.{_name}").FAMILY)

# This release offers the jobs of the registered families only.
for _name in [task for task in TASKS if of_task(task) is None]:
    del TASKS[_name]
