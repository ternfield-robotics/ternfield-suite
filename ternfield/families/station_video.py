"""How a replay at a one-arm station on the general robot interface is filmed. The fridge film's layout with the
picture from a camera of the film's own, which no controller is given: who drives and the cell time, the task and
one reading of the workplace, the limits, and on the right the images the controller last asked for and its
actions as they happen."""

from dataclasses import dataclass

import mujoco
from PIL import Image

from ternfield.cells.film import PAPER, SIGNAL_RED, SIZE, STRIP, Caption
from ternfield.families.shop import video as shop


@dataclass(frozen=True)
class View:
    """Where the film's camera looks, from how far, and from which side and height (degrees)."""

    look_at: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float

    def camera(self) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.look_at
        camera.distance, camera.azimuth, camera.elevation = self.distance, self.azimuth, self.elevation
        return camera


class Film(shop.Film):
    VIEW: View
    WIDEST_READING: str

    def __init__(self, contract: dict, speed: int = 1, label: str | None = None):
        super().__init__(contract, speed, label)
        self.headline = self.driver[:1].upper() + self.driver[1:]  # the band's top row: who drives, in which mode
        self.camera = self.VIEW.camera()

    def reading(self, sim) -> str:
        raise NotImplementedError

    def _scene(self, sim) -> Image.Image:
        scene = Image.fromarray(sim.render(self.camera, *shop.SCENE))
        if self.log.thinking is not None:
            scene.paste(self._waiting(sim.time - self.log.thinking.start), (0, 0))
        return scene

    def _band(self, sim, verdict: tuple[str, str] | None) -> Image.Image:
        width = shop.SCENE[0]
        top = Caption(self.headline, width)
        top.put_right(f"{sim.time:7.1f} s" + (f"  {self.speed}x" if self.speed > 1 else ""), "mono")
        middle = Caption(self.task, width)
        if verdict is not None:
            middle.put_right(verdict[0], "bold", verdict[1], widest=self.WIDEST_READING)
        elif sim.state.robot.protective_stop:
            middle.put_right("protective stop", fill=SIGNAL_RED, widest=self.WIDEST_READING)
        else:
            middle.put_right(self.reading(sim), "mono", widest=self.WIDEST_READING)
        band = Image.new("RGB", (width, SIZE[1] - shop.SCENE[1]), PAPER)
        for row, image in enumerate((top.image, middle.image)):
            band.paste(image, (0, row * STRIP))
        band.paste(self._limits(sim), (0, 2 * STRIP))
        return band
