"""One trial of a program in the making (`ternfield.develop_general`): the file alone on one practice layout, under
the rules of a scored run (`general/program.py`), and what its author gets back: the verdict, the counts, the end of
the output and the error, and pictures. Nothing of the judge beyond the verdict and the failure category."""

from ternfield.agent import AgentSession
from ternfield.develop_general_spec import ERROR_LENGTH, STDOUT_LENGTH, fixed_cameras, robot_calls_allowed
from ternfield.general import code, modes, program
from ternfield.general.cameras import IMAGE_SIZE
from ternfield.general.tools import png
from ternfield.perturb import Perturbation

STOP = "protective_stop"
RESET = "reset_protective_stop"


def protective_stops(robot_log: list[dict]) -> int:
    """How many times the robot's calls met a protective stop: a call that returns the status counts once, and
    again only after the stop was reset."""
    stops, stopped = 0, False
    for step in robot_log:
        if "call" not in step:
            continue
        status = step["result"].get("status")
        if status == STOP and not stopped:
            stops += 1
        stopped = status == STOP or stopped and step["call"] != RESET
    return stops


def run_trial(task: str, seed: int, source: str) -> tuple[dict, dict, dict]:
    """Run a checked program on the layout of `seed`. Returns the trial's record for the model, without the
    layout's number and the trials left; what the session files keep besides (the whole output and error, the
    episode's result); and the pictures as PNG by name: `picture N` for what the program showed, then the fixed
    cameras at the end."""
    session = AgentSession(task, seed, "state", Perturbation(), mode=modes.PROGRAM)
    ran = program.run(session, source)
    result = session.result()
    cameras = fixed_cameras(task)
    pictures = {f"picture {number}": image for number, image in enumerate(ran["images"].values(), start=1)}
    pictures |= {camera: png(session.sim.render(camera, *IMAGE_SIZE)) for camera in cameras}
    session.close()
    totals = code.totals(session.calls)
    robot_log = session.calls[0].get(code.RECORD, [])
    error = ran["program_error"]
    record = {
        "passed": bool(result["success"]),
        "failure": result["failure_category"],
        "cell_time_s": round(result["sim_time"], 1),
        "cell_time_allowed_s": session.time_limit_s,
        "robot_calls": totals["robot_calls"],
        "robot_calls_allowed": robot_calls_allowed(task),
        "protective_stops": protective_stops(robot_log),
        "error": None if error is None else error[-ERROR_LENGTH:],
        "stdout": ran["program_stdout"][-STDOUT_LENGTH:],
        "report": ran["program_report"],
        "pictures": [
            {"picture": number, "caption": item["caption"]} for number, item in enumerate(ran["shown"], start=1)
        ],
        "pictures_dropped": ran["not_shown"],
        "cameras_at_end": list(cameras),
    }
    kept = {
        "error_full": error,
        "stdout_full": ran["program_stdout"],
        "end_reason": result["end_reason"],
        "diagnosis": result["diagnosis"],
        "compute_time_s": totals["code_compute_time_s"],
        "trajectory_sha256": result["trajectory_sha256"],
    }
    return record, kept, pictures
