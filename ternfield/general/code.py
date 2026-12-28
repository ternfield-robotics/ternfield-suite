"""G1 in a mode with code (`modes.py`): the model writes Python, and the Python drives the same robot. `run_code` runs it in a
child interpreter that lives for the episode (interpreter.py, code_child.py); every `robot.` call in the code comes
back here and is carried out by the handler of the tool of that name, so a call does and returns in code what it
does and returns as a tool. The clock is charged the time the code computes between its robot calls. Each of those
times and each robot call is recorded with the run_code call, and a replay carries the record out again without
running any Python."""

import hashlib
from dataclasses import dataclass

import numpy as np

from ternfield.families import ToolError
from ternfield.sim import CONTROL_DT

from . import modes, tools
from .cameras import IMAGE_SIZE
from .interpreter import Interpreter

TOOL = modes.RUN_CODE
RECORD = "robot_log"  # key of a recorded run_code call: its robot calls and the computing between them, in order
ROBOT_CALLS = tools.ROBOT_CALLS
COMPUTE_LIMIT_S = 120.0  # computing per run_code call; simulated motion does not count
ROBOT_CALLS_PER_CALL = 10  # robot calls an episode may make from code, per call of the task's budget
STDOUT_LIMIT = 4000
ERROR_LIMIT = 1500
SHOW_LIMIT = 4
CAPTION_LIMIT = 200
IMAGE_SHAPE = (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
TIME_LIMIT, BUDGET_EXHAUSTED = "time_limit", "budget_exhausted"  # statuses of a robot call the robot does not carry out
RETURN_GRACE_S = 2.0  # a program has this long to return once the robot does nothing more for it
RESTARTED = "The interpreter was stopped and starts afresh with the next call: its variables are lost."
STOPPED = {
    TIME_LIMIT: "the job's time limit passed while the program ran; the program was stopped",
    BUDGET_EXHAUSTED: "the program's robot calls are used up; the program was stopped",
}


@dataclass(frozen=True)
class Terms:
    """What a run_code call is held to. The defaults are those of a model's call; PROGRAM_TERMS are those of the
    one call that is the whole run of a program written beforehand (`program.py`)."""

    stdout: int = STDOUT_LIMIT  # characters of what was printed that the result keeps, the last ones
    error: int = ERROR_LIMIT  # characters of the traceback, the last ones
    shown: int = SHOW_LIMIT  # images `show` attaches, the first ones
    # A model's call has COMPUTE_LIMIT_S in all and goes on when the robot does nothing more for it. A program has
    # that long between any two robot calls, and is stopped when the job's time is up or its robot calls are used up.
    alone: bool = False


PROGRAM_TERMS = Terms(stdout=20000, error=20000, shown=6, alone=True)


class CodeState:
    """What a session whose model runs code keeps between run_code calls, as `session.code`."""

    def __init__(self, terms: Terms = Terms()):
        self.terms = terms
        self.stopped_by: str | None = None  # a program: what is ending it, when not its own computing time
        self.refused = False  # a program: the robot has refused it a call, and does nothing more
        self.interpreter: Interpreter | None = None
        self.robot_calls = 0
        self.owed_s = 0.0  # computing charged to the clock but shorter than a control step so far
        self.record: list | None = None  # of the run_code call just made, until the session has recorded it
        self.recorded: dict | None = None  # the recorded run_code call that a replay makes next
        self.listener = None  # a replay's film: its `begin` and `end` are called around every robot call

    def take_record(self) -> dict:
        """What the session adds to the run_code call it is recording; empty for any other call."""
        record, self.record = self.record, None
        return {} if record is None else {RECORD: record}

    def close(self) -> None:
        if self.interpreter is not None:
            self.interpreter.stop()
            self.interpreter = None


class _Recorded:
    """Stands in for the interpreter in a replay: hands out the recorded robot calls and computing times."""

    def __init__(self, entry: dict):
        self.steps = iter(entry[RECORD])
        self.result = entry["result"]

    def send(self, message: dict, payload: bytes = b"") -> None:
        pass

    def receive_timed(self) -> tuple[float, dict]:
        step = next(self.steps)
        return step["compute_s"], step if "call" in step else {"recorded": self.result}


def specs(cameras, layer=tools) -> tuple[dict, ...]:
    """Every G1 tool for a scene with these cameras: the robot's calls, run_code and finish; a run is offered those
    of its mode. `layer` is the module of the robot's tools: `tools` for the single-arm robot, `dual_tools` for the
    two-arm one."""
    described = (
        "Run Python code that drives the robot. The code runs in an interpreter that lives as long as the job: "
        "variables, functions and imports of one call are still there in the next, so define a helper once and use "
        "it again. In the code, `robot` is the robot (see the system text for its calls), `show(image, caption)` "
        f"attaches an image to this result for you to look at (at most {SHOW_LIMIT} per call) and `print` writes to "
        f"`stdout`. Returns `status`: `ok`; `error` with the end of the traceback in `error`; `timeout` when the code "
        f"computed for more than {COMPUTE_LIMIT_S:g} s, after which the interpreter starts afresh and its variables "
        f"are lost. Also `stdout` (the last {STDOUT_LIMIT} characters; `stdout_cut` is then true), `robot_calls` "
        "(how many the code made), `compute_s` (how long the code computed, which the cell clock was charged), "
        "`shown` (the captions of the attached images) and `time_s`. A protective stop does not end the code: the "
        "robot call returns that status to the code, and the code goes on."
    )
    parameters = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
    *calls, finish = layer.specs(cameras)
    return (*calls, {"name": TOOL, "description": described, "parameters": parameters}, finish)


def call(session, name: str, args: dict, cameras, layer=tools) -> dict:
    """Carry out one tool call of a run in any mode."""
    if name != TOOL:
        return layer.call(session, name, args, cameras)
    env = session.sim.state.robot
    env.advance = lambda targets: session.step(targets) or False
    return _run_code(session, env, args, cameras, layer)


def replay(session, entry: dict, listener=None) -> dict:
    """Make a recorded run_code call again: its robot calls and computing times, without the Python. `listener`
    is told when each robot call begins and what it returned, as `begin(name, args, time)` and `end(result, time)`."""
    state = _state(session)
    state.listener = listener
    if RECORD in entry:  # without it the call was refused for its arguments, and is refused again
        state.recorded = entry
    return session.call(TOOL, entry["args"])


def totals(calls: list[dict]) -> dict:
    """An episode's counts for the report, from its recorded calls."""
    records = [entry[RECORD] for entry in calls if RECORD in entry]
    return {
        "run_code_calls": len(records),
        "robot_calls": sum("call" in step for record in records for step in record),
        "code_compute_time_s": round(sum(step["compute_s"] for record in records for step in record), 3),
    }


def _state(session) -> CodeState:
    if session.code is None:
        session.code = CodeState(PROGRAM_TERMS if session.mode is modes.PROGRAM else Terms())
    return session.code


def _interpreter(session, cameras, layer) -> Interpreter:
    state = _state(session)
    if state.interpreter is None:
        described = {spec["name"]: list(spec["parameters"]["properties"]) for spec in layer.specs(cameras)}
        terms = state.terms
        job = {
            "robot_calls": [{"name": name, "parameters": described[name]} for name in layer.ROBOT_CALLS],
            "image_shape": IMAGE_SHAPE,
            "limits": {"stdout": terms.stdout, "show_count": terms.shown, "show_shape": IMAGE_SHAPE[:2], "caption": CAPTION_LIMIT},
        }  # fmt: skip
        state.interpreter = Interpreter(job, cpu_seconds=COMPUTE_LIMIT_S * session.budget)
    return state.interpreter


def _time_is_up(session) -> bool:
    return session.time_limit_s is not None and session.sim.time >= session.time_limit_s


def _charge(session, state: CodeState, seconds: float) -> None:
    """Let the cell's clock run for the time the code computed, as it runs while a model thinks."""
    if session.dynamic:
        state.owed_s += seconds * session.think_time_scale
    steps = int(state.owed_s / CONTROL_DT)
    state.owed_s -= steps * CONTROL_DT
    for _ in range(steps):
        if _time_is_up(session):
            break
        session.step()


def _allow(session, state: CodeState, interpreter, result: dict | None = None) -> None:
    """Set how long a program may compute before its next robot call, `result` being what its last one returned:
    COMPUTE_LIMIT_S, or what the job's time has left and RETURN_GRACE_S when that is less. Once the robot has
    refused a call because the time is up or the calls are used up, the program has RETURN_GRACE_S to return, and
    is stopped at its next robot call. A model's call is left what it has."""
    if not state.terms.alone:
        return
    if result is not None and result["status"] in (TIME_LIMIT, BUDGET_EXHAUSTED):
        interpreter.remaining = 0.0 if state.refused else RETURN_GRACE_S
        state.stopped_by, state.refused = result["status"], True
        return
    state.stopped_by, interpreter.remaining = None, COMPUTE_LIMIT_S
    if session.clock_running and session.time_limit_s is not None:
        left = max(session.time_limit_s - session.sim.time, 0.0) / session.think_time_scale + RETURN_GRACE_S
        if left < COMPUTE_LIMIT_S:
            state.stopped_by, interpreter.remaining = TIME_LIMIT, left


def _image(env, args: dict, cameras) -> tuple[dict, bytes]:
    if set(args) != {"camera"} or args["camera"] not in cameras:
        raise ToolError(f"get_image takes camera, one of {', '.join(cameras)}")
    pixels = env.sim.render(args["camera"], *IMAGE_SIZE).tobytes()
    return {"status": "ok", "camera": args["camera"], "bytes": len(pixels)}, pixels


def _robot_call(session, env, state: CodeState, name, args, cameras, layer) -> tuple[dict, bytes]:
    """What one `robot.` call of the code does: the result for the code and, for an image, its pixels."""
    payload = b""
    if not isinstance(name, str) or name not in layer.ROBOT_CALLS or not isinstance(args, dict):
        result = {"status": "invalid", "error": "no such robot call"}
    elif _time_is_up(session):
        result = {"status": TIME_LIMIT, "error": "the job's time is up; the robot does nothing more"}
    elif state.robot_calls >= ROBOT_CALLS_PER_CALL * session.budget:
        result = {"status": BUDGET_EXHAUSTED, "error": "the job's robot calls are used up; the robot does nothing more"}
    else:
        state.robot_calls += 1
        session.actuation_calls += name in layer.ACTUATION_TOOLS
        try:
            if name == "get_image":
                result, payload = _image(env, args, cameras)
            else:
                result = layer.HANDLERS[name](session, env, args)
        except ToolError as error:
            result = {"status": "invalid", "error": str(error)}
    return {**result, "time_s": round(session.sim.time, 3)}, payload


def _logged(result: dict, payload: bytes) -> dict:
    if not payload:
        return result
    kept = {key: value for key, value in result.items() if key != "bytes"}
    return {**kept, "image_sha256": hashlib.sha256(payload).hexdigest()}


def _seen(result: dict, payload: bytes) -> dict:
    """A robot call's result as a tool would have returned it: an image as PNG under its camera's name."""
    if not payload:
        return result
    return {**result, "images": {result["camera"]: tools.png(np.frombuffer(payload, np.uint8).reshape(IMAGE_SHAPE))}}


def _shown(interpreter: Interpreter, message: dict, limit: int) -> dict | None:
    """The images the code attached, as PNG under `image 1`, `image 2`, ...; None if the child sent anything else."""
    shown = message.get("shown")
    if not isinstance(shown, list) or len(shown) > limit:
        return None
    images = {}
    for number, item in enumerate(shown, start=1):
        shape = item.get("shape") if isinstance(item, dict) else None
        sized = isinstance(shape, list) and len(shape) in (2, 3) and all(type(n) is int and n > 0 for n in shape)
        if not sized or shape[0] > IMAGE_SHAPE[0] or shape[1] > IMAGE_SHAPE[1] or shape[2:] not in ([], [3]):
            return None
        count = shape[0] * shape[1] * (3 if len(shape) == 3 else 1)
        pixels = interpreter.receive_bytes(count)
        if pixels is None:
            return None
        images[f"image {number}"] = tools.png(np.frombuffer(pixels, np.uint8).reshape(shape))
        item["image"] = f"image {number}"
    return images


def _outcome(state: CodeState, interpreter, message: dict) -> dict:
    """The run_code result from the child's last message, or from the way the child ended."""
    if isinstance(interpreter, _Recorded):
        return {key: value for key, value in message["recorded"].items() if key not in ("images", "time_s")}
    terms = state.terms
    images = _shown(interpreter, message, terms.shown) if message.get("done") is True else None
    if images is None:
        state.close()
        if message.get("error") == "timed out" and state.stopped_by is not None:
            return {"status": state.stopped_by, "error": STOPPED[state.stopped_by]}
        if message.get("error") == "timed out":
            return {"status": "timeout", "error": f"the code computed for more than {COMPUTE_LIMIT_S:g} s. {RESTARTED}"}
        return {"status": "error", "error": f"{message.get('error', 'the interpreter sent a malformed message')}. {RESTARTED}"}
    error = message.get("error")
    result = {"status": "ok"} if error is None else {"status": "error", "error": str(error)[-terms.error :]}
    result["stdout"] = str(message.get("stdout", ""))[-terms.stdout :]
    if message.get("stdout_cut"):
        result["stdout_cut"] = True
    if images:
        result["shown"] = [{"image": item["image"], "caption": str(item.get("caption", ""))[:CAPTION_LIMIT]} for item in message["shown"]]  # fmt: skip
        result["images"] = images
    if message.get("not_shown"):
        result["not_shown"] = f"{message['not_shown']} more: show attaches at most {terms.shown} images per call"
    return result


def _run_code(session, env, args: dict, cameras, layer) -> dict:
    if set(args) != {"code"} or not isinstance(args["code"], str):
        raise ToolError("run_code takes one argument, code, a string")
    state = _state(session)
    if state.recorded is None:
        interpreter = _interpreter(session, cameras, layer)
        interpreter.remaining = COMPUTE_LIMIT_S
    else:
        interpreter, state.recorded = _Recorded(state.recorded), None
    _allow(session, state, interpreter)
    interpreter.send({"code": args["code"]})
    record, computed = [], 0.0
    while True:
        compute_s, message = interpreter.receive_timed()
        computed += compute_s
        _charge(session, state, compute_s)
        if "call" not in message:
            break
        if state.listener is not None:
            state.listener.begin(message["call"], message.get("args"), session.sim.time)
        result, payload = _robot_call(session, env, state, message["call"], message.get("args"), cameras, layer)
        if state.listener is not None:
            state.listener.end(_seen(result, payload), session.sim.time)
        record.append({"compute_s": compute_s, "call": message["call"], "args": message.get("args"), "result": _logged(result, payload)})  # fmt: skip
        _allow(session, state, interpreter, result)
        interpreter.send(result, payload)
    record.append({"compute_s": compute_s})
    state.record = record
    outcome = _outcome(state, interpreter, message)
    return {**outcome, "robot_calls": len(record) - 1, "compute_s": round(computed, 3)}
