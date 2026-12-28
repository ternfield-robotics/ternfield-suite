"""What an audit of the judges on 2026-12-25 found to pass and must fail: one test for each thing a judge now
latches while the job is done. States are set by hand (judge_cases)."""

import numpy as np

from judge_cases import pose, put, session, steps, verdict
from ternfield.families.fry import places as fry_places
from ternfield.families.lab import controllers as lab
from ternfield.families.shop.tasks import VISE_PART


def test_a_part_lifted_out_of_the_closed_vise_fails_the_change():
    s = session("shop_change_part")
    assert s.sim.state.vise_closed
    put(s, VISE_PART, pose(s, VISE_PART)[0] + [0.0, 0.0, 0.02])
    steps(s, 1)
    out = verdict(s)
    assert out["metrics"]["checks"]["part_forced"] and out["code"] == "part_forced"


def test_a_part_lifted_out_of_the_open_vise_is_not_forced():
    s = session("shop_unload")
    assert not s.sim.state.vise_closed
    put(s, VISE_PART, pose(s, VISE_PART)[0] + [0.0, 0.0, 0.02])
    steps(s, 1)
    assert not verdict(s)["metrics"]["checks"]["part_forced"]


def test_a_cycle_that_runs_with_the_vise_open_fails():
    s = session("shop_press_start")
    state = s.sim.state
    state.vise_closed, state.cycle, state.cycle_end = False, "running", s.sim.time + 60.0
    steps(s, 1)
    state.vise_closed = True  # clamping afterwards does not undo it
    out = verdict(s)
    assert out["code"] == "cut_unclamped"


def test_another_billet_knocked_from_its_pocket_fails_the_unload():
    s = session("shop_unload")
    other = next(b.name for b in s.sim.scene.extra.billets if b.name != VISE_PART)
    put(s, other, pose(s, other)[0] + [0.06, 0.06, 0.05])  # out of its pocket, wherever it comes to lie
    steps(s, 100)
    out = verdict(s)
    assert out["metrics"]["checks"]["goods_disturbed"] and other in out["metrics"]["goods_disturbed"]


def test_a_basket_that_reaches_the_oil_with_no_gripper_on_its_handle_fails():
    s = session("fry_drop_basket")
    basket = s.sim.scene.extra.baskets[0]
    put(s, basket.name, fry_places.pose(s.sim, basket.name)[0] + np.array([-0.04, 0.0, 0.004]))  # off its hook
    steps(s, 150)
    out = verdict(s)
    assert out["metrics"]["checks"]["basket_not_by_handle"] and basket.name in out["metrics"]["off_handle"]


def test_a_basket_left_alone_is_not_held_against_the_robot():
    s = session("fry_drop_basket")
    steps(s, 50)
    assert not verdict(s)["metrics"]["checks"]["basket_not_by_handle"]


def test_a_tube_still_between_the_pads_is_left_in_the_gripper():
    """A gold top is lowered into a holder and the job finished with the gripper still closed on its cap."""
    s = session("lab_load_one")
    op = lab.Operator(s, 0.0)
    name = lab._gold(op)[0]
    seat_at, along = op.holder_at(0)
    turn = lab._turned(along)
    cap, across = op.tube_at(name)
    hand = lab._turned(across)
    op.grip(lab.CAP_OPEN_MM)
    op.along([(op._over(cap), hand), (cap, hand)], lab.FAST)
    op.grip(lab.CAP_GRIP_MM, lab.CAP_N)
    op.along([(op._over(cap), hand), (op._over(seat_at), turn), (seat_at + [0.0, 0.0, 0.03], turn)], lab.FAST)
    op.move(seat_at + [0.0, 0.0, lab.ABOVE_SEAT], turn, "linear", lab.SLOW)
    out = verdict(s)
    assert not out["success"] and out["code"] == "tube_left_out"


def test_the_fry_text_gives_the_5_cm_a_basket_may_move_by_itself():
    for job in ("fry_drop_basket", "fry_one_batch", "fry_two_batches"):
        sentence = "A basket may not move more than 5 cm, falling or pushed, while the gripper is not on its handle."
        assert sentence in session(job).scene.instruction


def test_a_basket_pushed_6_cm_sideways_fails_though_it_did_not_fall():
    s = session("fry_drop_basket")  # the text says "move", not "fall": this is what the judge measures
    basket = s.sim.scene.extra.baskets[0]
    start = fry_places.pose(s.sim, basket.name)[0]
    for step in range(30):  # sideways at 0.1 m/s with no gripper on its handle, at one height
        put(s, basket.name, start + [0.0, 0.002 * (step + 1), 0.0], velocity=[0.0, 0.1, 0.0, 0.0, 0.0, 0.0])
        steps(s, 1)
    out = verdict(s)
    assert out["metrics"]["off_handle"].get(basket.name) == "basket moved with no gripper on its handle"
