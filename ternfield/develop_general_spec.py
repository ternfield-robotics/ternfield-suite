"""Programs written once, on the general robot interface: what the model that writes the program is told, and its
tools (`python -m ternfield.develop_general`, docs/general-interface.md). What is said of the robot, its calls, its
cameras and the workplace is the text of the mode `code`, taken as it stands; nothing here says how a job is done."""

from ternfield import families
from ternfield.agent_spec import base_prompt
from ternfield.general import code, mode_text, model, modes, program, text
from ternfield.general.cameras import IMAGE_SIZE
from ternfield.tasks import TASKS

SUBMIT = "submit"
RUN_TRIAL = "run_trial"
SHOWN_TO_MODEL = program.SHOW_LIMIT  # pictures of a trial that the program passed to `show`: the first ones
ERROR_LENGTH = 2000
STDOUT_LENGTH = 6000
TOOL_SPECS = [
    {
        "name": "write_program",
        "description": "Replace the whole program file with `source`. Returns the number of lines and `check`: "
        "'ok', or what the static check refuses in it.",
        "parameters": {
            "type": "object",
            "properties": {"source": {"type": "string", "description": "The complete Python source of the program."}},
            "required": ["source"],
        },
    },
    {
        "name": "edit_program",
        "description": "Replace the one exact occurrence of `old` in the program file by `new`. Nothing changes and "
        "the status is 'error' when `old` is not in the file or is there more than once: give more of the "
        "surrounding text then. Returns the number of lines and `check` as write_program does.",
        "parameters": {
            "type": "object",
            "properties": {
                "old": {"type": "string", "description": "Text that stands in the file exactly once."},
                "new": {"type": "string", "description": "What replaces it."},
            },
            "required": ["old", "new"],
        },
    },
    {
        "name": "read_program",
        "description": "The current program file with line numbers: all of it, or the lines from `first_line` to "
        "`last_line` (counted from 1, both included).",
        "parameters": {
            "type": "object",
            "properties": {"first_line": {"type": "integer"}, "last_line": {"type": "integer"}},
            "required": [],
        },
    },
    {
        "name": RUN_TRIAL,
        "description": "Run the program file as it stands on practice layout `layout` (0 is the first), from the "
        "start of the job, alone, as it will run later. Returns `passed` (the judge's verdict), `failure` (the "
        "category of the failure, null when passed), `cell_time_s` of `cell_time_allowed_s`, `robot_calls` of "
        "`robot_calls_allowed`, `protective_stops`, `error` (what ended the program if it did not return: the last "
        f"{ERROR_LENGTH} characters of the traceback, or why it was stopped; else null), `stdout` (the last "
        f"{STDOUT_LENGTH} characters the program printed), `report` (the text `run` returned), `pictures` and "
        "`trials_left`. The pictures follow the results of your reply: the first "
        f"{SHOWN_TO_MODEL} images the program passed to `show`, with their captions (`pictures_dropped` says how many "
        "more it passed), and then the station's fixed cameras as they see the station at the end of the trial. A "
        "program that the static check refuses is not run and uses up no trial.",
        "parameters": {
            "type": "object",
            "properties": {"layout": {"type": "integer", "description": "Number of the practice layout, from 0."}},
            "required": ["layout"],
        },
    },
    {
        "name": SUBMIT,
        "description": "End the session. The program file as it stands is your final program.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]
TOOL_NAMES = tuple(spec["name"] for spec in TOOL_SPECS)

ROLE = (
    "You write the program of a robot at a workplace. The station and its job are described below. You write one "
    "Python file, try it on practice layouts of the station in simulation, look at what comes back, and change it. "
    "When you hand it in, the program runs on other layouts of the same station with nobody there: nobody looks at "
    "a picture, reads an output or decides anything while it runs. Every one of those runs is judged by the same "
    "test as your trials."
)
CONTRACT = (
    "The program. It is one Python file that defines `def run(robot, instruction)`; it may define anything else at "
    "module level. For every job the file is executed once in a fresh Python interpreter, from the start of the "
    "job, and then `run` is called. `robot` is the robot, with the calls described below. `instruction` is the "
    "job's instruction as one string. `print` writes to the run's output. `show(image, caption='')` keeps an image "
    "with the run: a uint8 numpy array of shape (height, width, 3), RGB, or (height, width), grey, a camera image "
    f"or one the program made or cut out, at most {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} pixels; the first "
    f"{program.SHOW_LIMIT} of a run are kept, a further `show` keeps nothing and returns False. The job ends when "
    "`run` returns, when an exception leaves it, or when the program is stopped (see the limits); the station is "
    "then judged as it stands. A text that `run` returns is kept as the program's report (its first "
    f"{program.REPORT_LIMIT} characters); nobody acts on it."
)
TOOLS = (
    "Your tools. write_program, edit_program and read_program work on the program file. run_trial runs the file as "
    "it stands on one practice layout and returns what happened. submit ends the session. You see the station only "
    "in the pictures of a trial: those the program passed to `show`, and the fixed cameras at the end of the "
    "trial. There is no other way to look, and no way to move the robot but a trial of the program. Nobody reads "
    "or answers your replies; a reply without a tool call changes nothing."
)
LAYOUTS = (
    "The layouts. You have {layouts} practice layouts of the station, numbered 0 to {last}. The layouts the program "
    "runs on later are others; they differ from the practice layouts as the practice layouts differ from each "
    "other."
)
KEEP = (
    "What you keep. Each request carries your last {window} replies with their tool results in full, and of the "
    "pictures those of your last {trials} trials. Of each older reply it carries one line per tool call: the "
    "tool's name and, for run_trial, `passed` and `failure`. The program file is always there: read_program."
)
BUDGET = (
    "Budget. You have at most {replies} replies and at most {trials} trials. The session ends when you call "
    "submit or when the replies are used up{cost}; the program file as it stands then is your final program. The "
    "time you take to reply is not counted: the cell's clock runs only while the program runs."
)
COST = ", or when the session's cost has passed a limit that was set for it"
STATION = "The station, as the program has it: the robot, its calls, its cameras and the workplace."
LIMITS = (
    "The clock and the limits. The cell's clock runs while the robot moves and for as long as the program computes "
    "between its robot calls. A job has {time_limit:g} s on that clock and {robot_calls} robot calls, get_state "
    "and get_image like any other; a robot call that is given wrong arguments returns the status `invalid` with "
    f"an `error`, does nothing and counts. The program may compute for {code.COMPUTE_LIMIT_S:g} s between two robot "
    "calls; computing longer, it is stopped and the job ends there. When the job's time has passed or the robot "
    "calls are used up, the robot does nothing more: a robot call then returns the status `time_limit` or "
    f"`budget_exhausted`, and the program has {code.RETURN_GRACE_S:g} s to return; it is stopped if it does not, "
    "or at its next robot call. Of a program that was stopped, nothing it printed or passed to `show` is kept. "
    "`calls_used` and `calls_allowed` "
    "in the state do not count a program's robot calls; the program has to count them itself."
)
JOB = "The job. This is the instruction of practice layout 0, as `instruction` holds it there:\n\n{instruction}"
STATUS = "Reply {reply} of {replies}. Trials left: {trials}."
NUDGE = "Call a tool or call submit."
PICTURES = "Pictures of the trial on practice layout {layout} (trial {trial}), in this order: {names}."
SHOWN = "picture {number}, shown by the program with the caption {caption!r}"
SHOWN_BARE = "picture {number}, shown by the program without a caption"
CAMERA_AT_END = "`{camera}` at the end of the trial"
# The sentence of the mode's text on what `calls_used` counts for a model; LIMITS says what holds for a program.
COUNTED_FOR_A_MODEL = (
    " `calls_used`" + mode_text.ARGUMENTS.format(counted="which are the run_code calls").split(" `calls_used`")[1]
)
PICTURES_LEFT_OUT = "The pictures of this earlier trial are left out."


def robot_calls_allowed(task: str) -> int:
    """The robot calls a program may make on a job: what the mode `code` allows the code of a job."""
    return code.ROBOT_CALLS_PER_CALL * TASKS[task].tool_budget


def fixed_cameras(task: str) -> tuple[str, ...]:
    """The station's fixed cameras: all the job's cameras but the one on the wrist."""
    return tuple(camera for camera in families.of_task(task).cell.cameras if camera != model.WRIST_CAMERA)


def station_text(task: str) -> str:
    """What the mode `code` tells a model about the robot, a move, the cameras, safety, the robot's calls in code
    and the sandbox, in its words: the job's system text of that mode without the paragraphs on how a model works
    (its tools, its limits, what it keeps of the conversation)."""
    system = base_prompt(task, "vision", modes.CODE)
    for_a_model = (text.OPENING, text.KEPT, text.CLOSING)
    starts = (mode_text.BY_CODE, mode_text.CLOCK)
    kept = [p for p in system.split("\n\n") if p not in for_a_model and not p.startswith(starts)]
    return "\n\n".join(kept).replace(COUNTED_FOR_A_MODEL, "")


def system_message(layouts: int, replies: int, trials: int, window: int, picture_trials: int, cost_limit: bool) -> str:
    return "\n\n".join(
        [
            ROLE,
            CONTRACT,
            TOOLS,
            LAYOUTS.format(layouts=layouts, last=layouts - 1),
            KEEP.format(window=window, trials=picture_trials),
            BUDGET.format(replies=replies, trials=trials, cost=COST if cost_limit else ""),
        ]
    )


def opening_message(task: str, instruction: str) -> str:
    limits = LIMITS.format(time_limit=TASKS[task].time_limit_s, robot_calls=robot_calls_allowed(task))
    return "\n\n".join([STATION, station_text(task), limits, JOB.format(instruction=instruction)])


def status_message(reply: int, replies: int, trials_left: int) -> str:
    return STATUS.format(reply=reply, replies=replies, trials=trials_left)


def pictures_caption(layout: int, trial: int, shown: list[dict], cameras: tuple[str, ...]) -> str:
    """The text that goes before a trial's pictures and names each of them in order."""
    names = [
        (SHOWN if item["caption"] else SHOWN_BARE).format(number=number, caption=item["caption"])
        for number, item in enumerate(shown, start=1)
    ]
    names += [CAMERA_AT_END.format(camera=camera) for camera in cameras]
    return PICTURES.format(layout=layout, trial=trial, names="; ".join(names))
