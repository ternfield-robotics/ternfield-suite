"""shop: what the controller does, as a replay film tells it. `ActionLog` keeps every tool call and every think
period with the cell time at which it began and ended, and under a `run_code` call the robot calls its code made;
`entry` gives the text of one of them. Nothing is drawn here."""

from dataclasses import dataclass, field

import numpy as np

from ternfield.agent import THINK_ENTRY
from ternfield.general import code, robot

MESSAGE_LIMIT = 300  # characters of the closing message a film shows
CODE_LIMIT = 60  # characters of a run_code call's first line
CUT_MARK = " [...]"
REACHED_M, REACHED_RAD, REACHED_JOINT_RAD = 0.003, 0.02, 0.01  # how near a waypoint counts as passed


@dataclass
class Action:
    tool: str
    args: dict
    start: float
    end: float | None = None  # cell time at which it returned; None while it runs
    result: dict = field(default_factory=dict)
    waypoint: int = 0  # in a move through waypoints: the one the arm is driving to
    from_code: bool = False  # a robot call made by the code of the run_code call in progress

    @property
    def thinking(self) -> bool:
        return self.tool == THINK_ENTRY


@dataclass(frozen=True)
class Line:
    text: str
    kind: str = "mono"  # the font: mono for names and numbers, text and bold for words
    failure: bool = False
    number: str = ""  # what follows the text in mono, when the text is words


@dataclass(frozen=True)
class Entry:
    """One action as text: the cell time it began, what it is, how it ended, and the lines under that."""

    time: str
    head: Line
    status: Line
    details: tuple[Line, ...]
    current: bool


NO_TOOL = "reply without a tool call"  # the controller answered in words only


class ActionLog:
    """Told by the replay when an action begins and when it has returned."""

    def __init__(self):
        self.actions: list[Action] = []

    def _running(self) -> Action | None:
        """The action begun last that has not returned: a robot call before the run_code call it is made from."""
        return next((action for action in reversed(self.actions) if action.end is None), None)

    def begin(self, tool: str, args, now: float) -> None:
        from_code = self._running() is not None
        self.actions.append(Action(tool or NO_TOOL, args if isinstance(args, dict) else {}, now, from_code=from_code))

    def end(self, result: dict, now: float) -> None:
        action = self._running()
        action.end, action.result = now, result

    @property
    def calls(self) -> int:
        """Tool calls made so far, the one in progress included; the robot calls of code are not tool calls."""
        return sum(not action.thinking and not action.from_code for action in self.actions)

    @property
    def thinking(self) -> Action | None:
        """The think period in progress, if the controller is thinking now."""
        last = self.actions[-1] if self.actions else None
        return last if last is not None and last.thinking and last.end is None else None

    def follow(self, arm) -> None:
        """Move on to the next waypoint of the move in progress once the arm (a `G1Env`) has come to the present one."""
        last = self._running()
        if last is None:
            return
        points = last.args.get("waypoints") or []
        while last.waypoint < len(points) - 1 and _reached(points[last.waypoint], arm):
            last.waypoint += 1


def _reached(point: dict, arm) -> bool:
    if "joints" in point:
        return float(np.abs(arm.joints() - np.asarray(point["joints"])).max()) < REACHED_JOINT_RAD
    position, rotation_vector = arm.tcp()
    turn = robot.rotation_matrix(point["rotation_vector"]).T @ robot.rotation_matrix(rotation_vector)
    angle = float(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(position - np.asarray(point["position"]))) < REACHED_M and angle < REACHED_RAD


def _numbers(values, digits: int) -> str:
    """A vector with `digits` decimals; whatever else an invalid call gave is shown as it came."""
    if isinstance(values, list) and all(isinstance(value, (int, float)) for value in values):
        return " ".join(f"{value:.{digits}f}" for value in values)
    return str(values)


def _target(point: dict) -> list[str]:
    if "joints" in point:
        return [f"joints {_numbers(point['joints'], 2)}"]
    given = (("to", "position", 3), ("rot", "rotation_vector", 2))
    return [f"{word} {_numbers(point[key], digits)}" for word, key, digits in given if key in point]


def _move(action: Action) -> list[str]:
    args, lines = action.args, []
    points = args.get("waypoints")
    if isinstance(points, list) and points and all(isinstance(point, dict) for point in points):
        if action.end is None:
            lines.append(f"driving to waypoint {action.waypoint + 1} of {len(points)}")
            point = points[action.waypoint]
        else:
            completed = action.result.get("waypoints_completed", 0)
            lines.append(f"reached {completed} of {len(points)} waypoints")
            point = points[min(completed, len(points) - 1)]
        lines += _target(point)
    else:
        lines += _target(args)
    how = [str(args["path"])] if "path" in args else []
    return lines + [", ".join(how + ([f"speed {args['speed']}"] if "speed" in args else []))]


def _gripper(action: Action) -> list[str]:
    force = [f"force {action.args['force_n']} N"] if "force_n" in action.args else []
    return [", ".join([f"opening {action.args.get('opening_mm')} mm"] + force)]


def _code(action: Action) -> list[str]:
    """The first line of the code and, once it has returned, what it came to."""
    source = [line.strip() for line in str(action.args.get("code", "")).splitlines() if line.strip()]
    first = source[0] if source else ""
    lines = [first if len(first) <= CODE_LIMIT else first[:CODE_LIMIT].rstrip() + CUT_MARK]
    if action.end is not None and "robot_calls" in action.result:
        lines.append(f"{action.result['robot_calls']} robot calls, computed {action.result.get('compute_s', 0):g} s")
    return lines


def message(text: str) -> str:
    """The closing message as a film shows it: whole, or cut at the limit with a mark that says so."""
    return text if len(text) <= MESSAGE_LIMIT else text[:MESSAGE_LIMIT].rstrip() + CUT_MARK


def _details(action: Action, who: str) -> list[Line]:
    args = action.args
    if action.tool in ("move_pose", "move_joints"):
        lines = [Line(text) for text in _move(action) if text]
    elif action.tool == "set_gripper":
        lines = [Line(text) for text in _gripper(action)]
    elif action.tool == code.TOOL:
        lines = [Line(text) for text in _code(action) if text]
    elif action.tool == "wait":
        lines = [Line(f"{args.get('seconds')} s")]
    elif action.tool == "finish":
        lines = [Line(f"{who[:1].upper()}{who[1:]} wrote:", "bold"), Line(message(str(args.get("message", ""))), "text")]
    else:
        lines = []
    why = action.result.get("reason") or action.result.get("error")
    if why and action.tool == code.TOOL:
        why = str(why).strip().splitlines()[-1]  # of a traceback, the line that names the exception
    return lines + ([Line(str(why), "text", action.result.get("status") == "protective_stop")] if why else [])


def _head(action: Action, now: float) -> Line:
    if action.thinking:
        if action.end is None:
            return Line("thinking", "text", number=f"{now - action.start:.1f} s")
        return Line("thought", "text", number=f"{action.end - action.start:.1f} s")
    name = f"get_image {action.args.get('camera')}" if action.tool == "get_image" else action.tool
    return Line(f"robot.{name}" if action.from_code else name)


def entry(action: Action, now: float, who: str) -> Entry:
    """`now` is the cell time of the frame; `who` is the name the film gives the controller."""
    status = str(action.result.get("status", ""))
    return Entry(
        time=f"{action.start:.1f} s",
        head=_head(action, now),
        status=Line(status, failure=status == "protective_stop"),
        details=tuple(_details(action, who)),
        current=action.end is None,
    )
