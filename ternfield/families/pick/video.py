"""pick: how a replay is filmed. The shop family's film with this station in the picture: one fixed camera, under
it the task, who drives, the cell time, the state and the limits, and on the right the images the controller last
asked for and its actions as they happen."""

from PIL import Image

from ternfield.cells.film import SIGNAL_RED, SIZE, STRIP, Caption
from ternfield.families.shop import video as shop

TITLE = "Pick station, general robot interface"
CAMERA = {True: "cam_left", False: "cam_right"}  # with the belt and without: the one that shows the work
VIEW_WIDTH = 800  # the view is rendered this wide: the whole of it is the picture


class Film(shop.Film):
    def _scene(self, sim) -> Image.Image:
        scene = Image.fromarray(sim.render(CAMERA[sim.state.belt is not None], VIEW_WIDTH, shop.SCENE[1]))
        if self.log.thinking is not None:
            scene.paste(self._waiting(sim.time - self.log.thinking.start), (0, 0))
        return scene

    def _band(self, sim, verdict: tuple[str, str] | None) -> Image.Image:
        """What stands under the picture: title and cell time, task, driver and state, and the limits."""
        width = shop.SCENE[0]
        top = Caption(TITLE, width)
        top.put_right(f"{sim.time:7.1f} s" + (f"  {self.speed}x" if self.speed > 1 else ""), "mono")
        middle = Caption(self.task, width)
        if verdict is not None:
            middle.put_right(verdict[0], "bold", verdict[1], widest=shop.WIDEST_STATE)
        elif sim.state.robot.protective_stop:
            middle.put_right("protective stop", fill=SIGNAL_RED, widest=shop.WIDEST_STATE)
        else:
            middle.put_right("belt running" if sim.state.belt is not None else "", widest=shop.WIDEST_STATE)
        middle.put_between(self.driver)
        band = Image.new("RGB", (width, SIZE[1] - shop.SCENE[1]), shop.PAPER)
        for row, image in enumerate((top.image, middle.image)):
            band.paste(image, (0, row * STRIP))
        band.paste(self._limits(sim), (0, 2 * STRIP))
        return band
