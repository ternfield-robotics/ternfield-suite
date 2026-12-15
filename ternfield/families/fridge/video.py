"""fridge: how a replay is filmed. The shop family's film with this workplace in the picture; the list of actions
names the arm each call is for, and the band under the picture shows the lift's height and how far the door is
open."""

import math

from PIL import Image

from ternfield.cells.film import PAPER, SIGNAL_RED, SIZE, STRIP, Caption
from ternfield.families.shop import video as shop

from .cell import door_angle
from .video_actions import ArmsLog, Entry, entry
from .views import ROOM_CAMERA

VIEW_WIDTH = 800
WIDEST_READING = "lift 0.00 m   door 100 deg"


def reading(lift_m: float, door_rad: float) -> str:
    """The lift's height and how far the door is open; a door a hair past shut reads 0, never -0."""
    return f"lift {lift_m:.2f} m   door {abs(round(math.degrees(door_rad))):3d} deg"


class Film(shop.Film):
    def __init__(self, contract: dict, speed: int = 1, label: str | None = None):
        super().__init__(contract, speed, label)
        self.log = ArmsLog()
        self.headline = self.driver[:1].upper() + self.driver[1:]  # the band's top row: who drives, in which mode

    def _entry(self, action, now: float) -> Entry:
        return entry(action, now, self.who)

    def _scene(self, sim) -> Image.Image:
        scene = Image.fromarray(sim.render(ROOM_CAMERA.name, VIEW_WIDTH, shop.SCENE[1]))
        if self.log.thinking is not None:
            scene.paste(self._waiting(sim.time - self.log.thinking.start), (0, 0))
        return scene

    def _band(self, sim, verdict: tuple[str, str] | None) -> Image.Image:
        """Under the picture: the driver and cell time; the task and the lift, the door or the state; the limits."""
        width = shop.SCENE[0]
        top = Caption(self.headline, width)
        top.put_right(f"{sim.time:7.1f} s" + (f"  {self.speed}x" if self.speed > 1 else ""), "mono")
        middle = Caption(self.task, width)
        robot = sim.state.robot
        if verdict is not None:
            middle.put_right(verdict[0], "bold", verdict[1], widest=WIDEST_READING)
        elif robot.protective_stop:
            middle.put_right("protective stop", fill=SIGNAL_RED, widest=WIDEST_READING)
        else:
            middle.put_right(reading(robot.lift_m(), door_angle(sim)), "mono", widest=WIDEST_READING)
        band = Image.new("RGB", (width, SIZE[1] - shop.SCENE[1]), PAPER)
        for row, image in enumerate((top.image, middle.image)):
            band.paste(image, (0, row * STRIP))
        band.paste(self._limits(sim), (0, 2 * STRIP))
        return band
