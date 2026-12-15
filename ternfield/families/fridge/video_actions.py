"""fridge: an action of the two-arm robot as a replay film tells it. The shop film's entry, with the arm a call is
for after the call's name, and with the height and the joint goals of a move of the lift or of the whole robot."""

from dataclasses import replace

from ternfield.families.shop import video_actions as shop
from ternfield.families.shop.video_actions import Action, ActionLog, Entry, Line
from ternfield.general.dual_model import SIDES


class ArmsLog(ActionLog):
    def follow(self, robot) -> None:
        """Move on to the next waypoint once the arm that the move in progress is for has come to the present one."""
        last = self._running()
        if last is not None and last.args.get("arm") in robot.arms:
            super().follow(robot.arms[last.args["arm"]])


def _speed(args: dict) -> list[str]:
    return [f"speed {args['speed']}"] if args.get("speed") is not None else []


def _lift(action: Action) -> list[str]:
    return [", ".join([f"to {action.args.get('height_m')} m", *_speed(action.args)])]


def _all(action: Action) -> list[str]:
    args = action.args
    lines = [f"{side} joints {shop._numbers(args[side], 2)}" for side in SIDES if args.get(side) is not None]
    if args.get("lift_m") is not None:
        lines.append(f"lift to {args['lift_m']} m")
    return lines + _speed(args)


def entry(action: Action, now: float, who: str) -> Entry:
    shown = shop.entry(action, now, who)
    arm = action.args.get("arm")
    head = shown.head if arm is None or action.thinking else replace(shown.head, text=f"{shown.head.text} {arm}")
    more = {"move_lift": _lift, "move_all": _all}.get(action.tool, lambda action: [])(action)
    return replace(shown, head=head, details=(*(Line(text) for text in more), *shown.details))
