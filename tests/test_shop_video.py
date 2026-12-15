"""The shop film's account of what the controller does: the text of each action at a given cell time."""

import numpy as np

from ternfield.families.shop.video import Film
from ternfield.families.shop.video_actions import CUT_MARK, MESSAGE_LIMIT, ActionLog, entry

STRAIGHT_DOWN = [0.0, 3.1415, 0.0]


def texts(shown) -> list[str]:
    return [line.text for line in shown.details]


def test_calls_show_their_time_arguments_and_status_and_the_one_in_progress_is_current():
    log = ActionLog()
    log.begin("get_image", {"camera": "cam_left"}, 1.46)
    log.end({"status": "ok", "images": {"cam_left": b""}}, 1.46)
    move = {"position": [0.6, -0.25, 0.4], "rotation_vector": STRAIGHT_DOWN, "path": "linear", "speed": 0.3}
    log.begin("move_pose", move, 9.92)
    image, running = (entry(action, 10.5, "model") for action in log.actions)
    assert (image.time, image.head.text, image.status.text, image.current) == ("1.5 s", "get_image cam_left", "ok", False)
    assert (running.time, running.head.text, running.status.text, running.current) == ("9.9 s", "move_pose", "", True)
    assert texts(running) == ["to 0.600 -0.250 0.400", "rot 0.00 3.14 0.00", "linear, speed 0.3"]

    log.end({"status": "protective_stop", "reason": "contact force above the limit"}, 10.86)
    stopped = entry(log.actions[-1], 12.0, "model")
    assert (stopped.status.text, stopped.status.failure, stopped.current) == ("protective_stop", True, False)
    assert (stopped.details[-1].text, stopped.details[-1].failure) == ("contact force above the limit", True)
    log.begin("move_pose", {**move, "position": [3.0, 0.0, 0.4]}, 12.0)
    log.end({"status": "unreachable", "reason": "out of reach"}, 12.0)
    unreachable = entry(log.actions[-1], 12.0, "model")
    assert (unreachable.status.text, unreachable.status.failure, texts(unreachable)[-1]) == ("unreachable", False, "out of reach")
    log.begin("set_gripper", {"opening_mm": 20, "force_n": 40}, 12.0)
    assert texts(entry(log.actions[-1], 12.5, "model")) == ["opening 20 mm, force 40 N"]
    assert log.calls == 4


def test_a_think_period_counts_up_on_the_cell_clock_and_is_not_a_call():
    log = ActionLog()
    assert log.thinking is None
    log.begin("_think", {"seconds": 5.917}, 4.0)
    thinking = entry(log.thinking, 7.4, "model")
    assert (thinking.time, thinking.head.text, thinking.head.number, thinking.current) == ("4.0 s", "thinking", "3.4 s", True)
    log.end({}, 9.92)
    thought = entry(log.actions[-1], 20.0, "model")
    assert (thought.head.text, thought.head.number, thought.status.text, thought.current) == ("thought", "5.9 s", "", False)
    assert log.thinking is None and log.calls == 0


def test_a_run_code_call_shows_its_first_line_and_the_robot_calls_of_its_code_as_they_happen():
    log = ActionLog()
    log.begin("run_code", {"code": "\nimport numpy as np\nrobot.wait(1)\n"}, 3.0)
    log.begin("wait", {"seconds": 1}, 3.1)
    run, wait = (entry(action, 3.5, "model") for action in log.actions)
    assert run.current and wait.current and (run.head.text, wait.head.text) == ("run_code", "robot.wait")
    assert texts(run) == ["import numpy as np"] and log.calls == 1

    log.end({"status": "ok"}, 4.1)
    log.end({"status": "error", "error": "Traceback\n  File x\nValueError: no", "robot_calls": 1, "compute_s": 0.02}, 4.2)
    run, wait = (entry(action, 5.0, "model") for action in log.actions)
    assert (run.current, run.status.text, wait.current, wait.status.text) == (False, "error", False, "ok")
    assert texts(run) == ["import numpy as np", "1 robot calls, computed 0.02 s", "ValueError: no"]


class ArmAt:
    """Stands for the arm with its tool at a position, pointing straight down."""

    def __init__(self, position):
        self.position = np.array(position)

    def tcp(self):
        return self.position, np.array(STRAIGHT_DOWN)


def test_a_move_through_waypoints_shows_the_one_the_arm_is_driving_to():
    points = [{"position": [0.45, y, 0.6], "rotation_vector": STRAIGHT_DOWN} for y in (0.0, 0.2, 0.4)]
    log = ActionLog()
    log.begin("move_pose", {"waypoints": points, "path": "linear"}, 2.0)
    log.follow(ArmAt([0.45, -0.1, 0.6]))
    assert texts(entry(log.actions[-1], 2.5, "model"))[:2] == ["driving to waypoint 1 of 3", "to 0.450 0.000 0.600"]
    log.follow(ArmAt([0.45, 0.001, 0.6]))
    assert texts(entry(log.actions[-1], 3.0, "model"))[:2] == ["driving to waypoint 2 of 3", "to 0.450 0.200 0.600"]
    log.end({"status": "blocked", "waypoints_completed": 1}, 4.0)
    blocked = entry(log.actions[-1], 4.0, "model")
    assert blocked.status.text == "blocked" and texts(blocked)[:2] == ["reached 1 of 3 waypoints", "to 0.450 0.200 0.600"]


def test_the_closing_message_is_marked_as_the_controllers_words_and_cut_with_a_mark():
    log = ActionLog()
    log.begin("finish", {"message": "I did not open the door. " * 20}, 54.8)
    log.end({"status": "ok"}, 54.8)
    said, words = entry(log.actions[-1], 54.8, "Claude Haiku 5.5").details
    assert (said.text, said.kind) == ("Claude Haiku 5.5 wrote:", "bold")
    assert words.text.endswith(CUT_MARK) and len(words.text) <= MESSAGE_LIMIT + len(CUT_MARK)
    log.begin("finish", {"message": "Done."}, 54.8)
    assert texts(entry(log.actions[-1], 54.8, "the model")) == ["The model wrote:", "Done."]


def test_the_film_never_names_the_run_s_model_id():
    llm = {"task": "shop_open_door", "controller": "llm", "llm": {"model": "example/model-a"}}
    assert Film(llm).who == "the model"
    assert Film(llm, 1, "Claude Haiku 5.5").who == "Claude Haiku 5.5"
    assert Film({"task": "shop_open_door", "controller": "reference", "llm": None}).who == "reference"


def test_the_film_says_who_drives_and_in_which_mode():
    llm = {"task": "shop_open_door", "controller": "llm", "llm": {"model": "any"}, "policy_type": "manual"}
    assert Film(llm, 1, "Claude Haiku 5.5").driver == "driven by Claude Haiku 5.5, manual mode"
    assert Film({"task": "shop_open_door", "controller": "reference", "llm": None}).driver == "driven by reference"


def test_a_reply_without_a_tool_call_is_shown_in_plain_words():
    log = ActionLog()
    log.begin(None, None, 7.2)
    log.end({"status": "invalid", "error": "no tool was called"}, 7.2)
    shown = entry(log.actions[0], 8.0, "model")
    assert (shown.head.text, shown.status.text) == ("reply without a tool call", "invalid")
