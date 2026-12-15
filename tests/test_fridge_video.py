"""The fridge film's account of an action: which arm a call is for, and where the lift is sent."""

import numpy as np
from PIL import Image, ImageDraw

from ternfield.families.fridge.video import Film, reading
from ternfield.families.fridge.video_actions import ArmsLog, entry
from ternfield.families.shop import video as shop


def texts(shown) -> list[str]:
    return [line.text for line in shown.details]


def test_a_call_for_an_arm_names_the_arm_after_the_call():
    log = ArmsLog()
    log.begin("set_gripper", {"arm": "right", "opening_mm": 0, "force_n": 60}, 2.0)
    log.end({"status": "ok"}, 2.5)
    log.begin("move_pose", {"arm": "left", "position": [0.4, 0.5, 0.9], "path": "linear", "speed": 0.35}, 3.0)
    grip, move = (entry(action, 3.2, "reference") for action in log.actions)
    assert (grip.head.text, grip.status.text) == ("set_gripper right", "ok")
    assert texts(grip) == ["opening 0 mm, force 60 N"]
    assert (move.head.text, move.current) == ("move_pose left", True)
    assert texts(move) == ["to 0.400 0.500 0.900", "linear, speed 0.35"]


def test_moves_of_the_lift_and_of_the_whole_robot_show_their_goals():
    log = ArmsLog()
    log.begin("move_lift", {"height_m": 0.3}, 0.0)
    log.end({"status": "ok", "lift_m": 0.3}, 2.4)
    log.begin("move_all", {"left": [0.0, -1.5, 1.5, 0.0, 1.57, 0.0], "lift_m": 0.5, "speed": 0.5}, 2.4)
    log.end({"status": "protective_stop", "reason": "the left arm met the right arm"}, 3.0)
    lift, everything = (entry(action, 3.0, "reference") for action in log.actions)
    assert (lift.head.text, texts(lift)) == ("move_lift", ["to 0.3 m"])
    assert everything.head.text == "move_all"
    assert texts(everything)[:3] == ["left joints 0.00 -1.50 1.50 0.00 1.57 0.00", "lift to 0.5 m", "speed 0.5"]
    assert (everything.details[-1].text, everything.details[-1].failure) == ("the left arm met the right arm", True)
    assert log.calls == 2


def test_a_long_status_is_never_written_over_the_call_it_belongs_to():
    """A call made from code for an arm that ends in a protective stop: 'robot.move_pose right' reaches into the
    place of 'protective_stop' at the line's right end."""
    film = Film({"task": "fridge_open_hold", "controller": "llm", "llm": {"model": "any"}})
    film.begin("run_code", {"code": "robot.move_pose('right', ...)"}, 1.0)
    film.begin("move_pose", {"arm": "right", "position": [0.3, -0.3, 0.9], "path": "linear", "speed": 0.15}, 1.0)
    film.end({"status": "protective_stop", "reason": "contact force above the limit"}, 1.4)
    shown = film._entry(film.log.actions[1], 2.0)
    assert (shown.head.text, shown.status.text) == ("robot.move_pose right", "protective_stop")
    panel = Image.new("RGB", (shop.PANEL, 400), shop.PAPER)
    film._draw_entry(ImageDraw.Draw(panel), shown, 100)
    head_ends = shop.TEXT_LEFT + shop._font("mono", shop.TEXT).getlength(shown.head.text)
    first_line = np.asarray(panel)[100 : 100 + shop.LINE, : int(head_ends) + 1].astype(int)
    red = (first_line[..., 0] - first_line[..., 1] > 80).sum()  # the status is red, the call is ink on paper
    assert red == 0
    assert (np.asarray(panel).astype(int)[..., 0] - np.asarray(panel).astype(int)[..., 1] > 80).any()


def test_the_band_names_the_driver_and_the_mode_in_full():
    """The top row of the band belongs to the driver alone, so a long model name with its mode is never cut short."""
    contract = {"task": "fridge_restock_shelf", "controller": "llm", "llm": {"model": "any"}, "policy_type": "manual"}
    assert Film(contract, 10, "GPT-6.3 Astra").headline == "Driven by GPT-6.3 Astra, manual mode"


def test_a_shut_door_reads_zero_degrees_without_a_sign():
    assert reading(0.35, -0.004) == "lift 0.35 m   door   0 deg"
    assert reading(0.12, 0.79) == "lift 0.12 m   door  45 deg"
