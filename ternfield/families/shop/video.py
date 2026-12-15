"""shop: how a replay is filmed. One fixed camera is the picture. Under it stand the task, who drives, the cell
time, the state and how much of the call and time limits is used; the column on the right shows the images the
controller last asked for and the sequence of its actions, thinking included, as they happen on the cell's clock.
Colours and fonts as in the palletize film."""

import io

import numpy as np
from PIL import Image, ImageDraw

from ternfield.cells.film import (
    CLOSING_SECONDS,
    COBALT,
    FPS,
    INK,
    PAPER,
    SIGNAL_RED,
    SIZE,
    STRIP,
    Caption,
    _font,
)
from ternfield.tasks import TASKS

from .video_actions import ActionLog, Entry, Line, entry

SLATE, WHITE = "#A3B2BB", "#FFFFFF"
WIDEST_STATE = "protective stop"
SCENE = (800, 564)  # the picture: a window of the camera's view that holds the robot, the door, the buttons, the trays
VIEW_WIDTH, VIEW_LEFT = 1088, 204  # the view is rendered this wide, and the window starts here
BELT_VIEW_LEFT = 0  # in the belt jobs the window starts at the view's left edge, where the blank is taken off the belt
PANEL = SIZE[0] - SCENE[0]  # width of the column of images and actions
EDGE = 16  # px between the column's edges and what stands in it
TEXT, LINE = 18, 24  # the column's type size and line height
TEXT_LEFT = EDGE + 97  # where an action's text starts, right of its time
ENTRY_GAP = 8
STATUS_GAP = 11  # px at least between a call's text and its status on one line
IMAGES_TOP, IMAGES_HEIGHT, IMAGE_GAP = 46, 150, 8
LIST_TOP = 240
SHOWN_IMAGES = 4  # as many as one reply may ask for
GAUGE = (360, 4)  # the bar under a limit
LABEL_HEIGHT, LABEL_TEXT = 52, 22  # the label over the picture while the controller thinks


def _wrap(text: str, kind: str, room: float) -> list[str]:
    """`text` in lines no wider than `room` px."""
    font, lines = _font(kind, TEXT), [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if font.getlength(longer) <= room:
            lines[-1] = longer
            continue
        if lines[-1]:
            lines.append("")
        for letter in word:  # a word wider than the room, as a line of code can be, breaks where the room ends
            if lines[-1] and font.getlength(lines[-1] + letter) > room:
                lines.append("")
            lines[-1] += letter
    return lines


def _write(draw: ImageDraw.ImageDraw, left: float, middle: float, line: Line, fill: str, size: int = TEXT) -> float:
    """Write a line's text and, in mono, the number after it; returns where it ends."""
    font, mono = _font(line.kind, size), _font("mono", size)
    draw.text((left, middle), line.text, font=font, fill=fill, anchor="lm")
    right = left + font.getlength(line.text + " ")
    draw.text((right, middle), line.number, font=mono, fill=fill, anchor="lm")
    return right + mono.getlength(line.number)


def _status_row(shown: Entry) -> int:
    """The row of an entry on which its status stands: the first, at its right end, or the one under it when the
    call's text leaves no room there (`robot.move_pose right` beside `protective_stop`)."""
    mono = _font("mono", TEXT)
    head_ends = (
        TEXT_LEFT + _font(shown.head.kind, TEXT).getlength(shown.head.text + " ") + mono.getlength(shown.head.number)
    )
    return 0 if head_ends + STATUS_GAP <= PANEL - EDGE - mono.getlength(shown.status.text) else 1


class Film:
    """Built by `ternfield.replay` with the run's contract and the name to show for the controller; `begin` and
    `end` are called around every recorded action, `frame` once per video frame."""

    def __init__(self, contract: dict, speed: int = 1, label: str | None = None):
        self.task = contract["task"]
        self.who = label or ("the model" if contract.get("llm") else contract["controller"])
        mode = contract.get("policy_type")  # the run's mode on the general interface; a scripted run may have none
        self.driver = f"driven by {self.who}" + (f", {mode} mode" if mode else "")
        self.speed = speed
        self.log = ActionLog()
        self.images: list[tuple[str, Image.Image]] = []  # the images asked for at `images_at`, by camera
        self.images_at = 0.0

    def begin(self, tool: str, args, now: float) -> None:
        self.log.begin(tool, args, now)

    def end(self, result: dict, now: float) -> None:
        self.log.end(result, now)
        for camera, png in result.get("images", {}).items():
            if now != self.images_at:
                self.images, self.images_at = [], now
            self.images = (self.images + [(camera, Image.open(io.BytesIO(png)))])[-SHOWN_IMAGES:]

    def _scene(self, sim) -> Image.Image:
        view = Image.fromarray(sim.render("cam_right", VIEW_WIDTH, SCENE[1]))
        left = BELT_VIEW_LEFT if sim.state.belt is not None else VIEW_LEFT
        scene = view.crop((left, 0, left + SCENE[0], SCENE[1]))
        if self.log.thinking is not None:
            scene.paste(self._waiting(sim.time - self.log.thinking.start), (0, 0))
        return scene

    def _waiting(self, seconds: float) -> Image.Image:
        """The label over the picture, which stands still while the controller thinks."""
        words = Line(f"The robot waits for {self.who}", "bold", number=f"{seconds:5.1f} s")
        label = Image.new("RGB", (SCENE[0], LABEL_HEIGHT), INK)
        right = _write(ImageDraw.Draw(label), EDGE, LABEL_HEIGHT // 2, words, WHITE, LABEL_TEXT)
        return label.crop((0, 0, round(right) + EDGE, LABEL_HEIGHT))

    def _limits(self, sim) -> Image.Image:
        """How much of the call limit and of the time limit is used."""
        spec = TASKS[self.task]
        image = Image.new("RGB", (SCENE[0], SIZE[1] - SCENE[1] - 2 * STRIP), PAPER)
        draw = ImageDraw.Draw(image)
        gauges = (
            ("calls", f"{self.log.calls} of {spec.tool_budget}", self.log.calls / spec.tool_budget),
            ("cell time", f"{sim.time:.1f} of {spec.time_limit_s:.0f} s", sim.time / spec.time_limit_s),
        )
        for left, (name, value, share) in zip((24, 24 + GAUGE[0] + 32), gauges):
            draw.text((left, 12), name, font=_font("text", TEXT), fill=INK, anchor="lm")
            draw.text((left + GAUGE[0], 12), value, font=_font("mono", TEXT), fill=INK, anchor="rm")
            draw.rectangle([left, 28, left + GAUGE[0], 28 + GAUGE[1]], fill=SLATE)
            draw.rectangle([left, 28, left + round(GAUGE[0] * min(share, 1.0)), 28 + GAUGE[1]], fill=COBALT)
        return image

    def _band(self, sim, verdict: tuple[str, str] | None) -> Image.Image:
        """What stands under the picture: title and cell time, task, driver and state, and the limits."""
        top = Caption("Machine shop, general robot interface", SCENE[0])
        top.put_right(f"{sim.time:7.1f} s" + (f"  {self.speed}x" if self.speed > 1 else ""), "mono")
        middle = Caption(self.task, SCENE[0])
        state = sim.state
        if verdict is not None:
            middle.put_right(verdict[0], "bold", verdict[1], widest=WIDEST_STATE)
        elif state.robot.protective_stop:
            middle.put_right("protective stop", fill=SIGNAL_RED, widest=WIDEST_STATE)
        else:
            running = "belt running" if state.belt is not None else f"cycle {state.cycle}"
            middle.put_right("emergency stop" if state.estop else running, widest=WIDEST_STATE)
        middle.put_between(self.driver)
        band = Image.new("RGB", (SCENE[0], SIZE[1] - SCENE[1]), PAPER)
        for row, image in enumerate((top.image, middle.image)):
            band.paste(image, (0, row * STRIP))
        band.paste(self._limits(sim), (0, 2 * STRIP))
        return band

    def _draw_images(self, draw: ImageDraw.ImageDraw, panel: Image.Image) -> None:
        asked = Line("Images asked for at", "bold", number=f"{self.images_at:.1f} s")
        _write(draw, EDGE, 24, asked if self.images else Line("No image asked for yet", "bold"), INK)
        room = PANEL - 2 * EDGE
        width = min(IMAGES_HEIGHT * 4 // 3, (room - (len(self.images) - 1) * IMAGE_GAP) // max(len(self.images), 1))
        for place, (camera, image) in enumerate(self.images):
            left = EDGE + place * (width + IMAGE_GAP)
            panel.paste(image.resize((width, width * 3 // 4), Image.LANCZOS), (left, IMAGES_TOP))
            draw.text((left, IMAGES_TOP + width * 3 // 4 + 14), camera, font=_font("mono", TEXT), fill=INK, anchor="lm")

    def _entry_lines(self, shown: Entry) -> list[tuple[str, str, bool]]:
        """The lines under an entry's first, wrapped to the column: text, font, whether it tells of a failure."""
        room = PANEL - EDGE - TEXT_LEFT
        return [(text, line.kind, line.failure) for line in shown.details for text in _wrap(line.text, line.kind, room)]

    def _draw_entry(self, draw: ImageDraw.ImageDraw, shown: Entry, top: int) -> int:
        """Draw one action with its first line at `top`; the one in progress stands white on cobalt. Returns where
        the next one starts."""
        lines, status_row = self._entry_lines(shown), _status_row(shown)
        bottom = top + (1 + status_row + len(lines)) * LINE
        if shown.current:
            draw.rectangle([EDGE // 2, top - 2, PANEL - EDGE // 2, bottom + 2], fill=COBALT)
        ink = WHITE if shown.current else INK
        middle = top + LINE // 2
        draw.text((TEXT_LEFT - 11, middle), shown.time, font=_font("mono", TEXT), fill=ink, anchor="rm")
        _write(draw, TEXT_LEFT, middle, shown.head, ink)
        fill = SIGNAL_RED if shown.status.failure else ink
        draw.text(
            (PANEL - EDGE, middle + status_row * LINE),
            shown.status.text,
            font=_font("mono", TEXT),
            fill=fill,
            anchor="rm",
        )
        for row, (text, kind, failure) in enumerate(lines, start=1 + status_row):
            fill = SIGNAL_RED if failure else ink
            draw.text((TEXT_LEFT, middle + row * LINE), text, font=_font(kind, TEXT), fill=fill, anchor="lm")
        return bottom + ENTRY_GAP

    def _entry(self, action, now: float) -> Entry:
        return entry(action, now, self.who)

    def _newest_that_fit(self, now: float) -> list[Entry]:
        """The latest actions, as many as the column has room for, oldest first."""
        room, fitting = SIZE[1] - LIST_TOP - EDGE, []
        for action in reversed(self.log.actions):
            shown = self._entry(action, now)
            room -= (1 + _status_row(shown) + len(self._entry_lines(shown))) * LINE + ENTRY_GAP
            if room < -ENTRY_GAP and fitting:
                break
            fitting.insert(0, shown)
        return fitting

    def _panel(self, now: float) -> Image.Image:
        panel = Image.new("RGB", (PANEL, SIZE[1]), PAPER)
        draw = ImageDraw.Draw(panel)
        self._draw_images(draw, panel)
        draw.rectangle([0, 0, 1, SIZE[1]], fill=SLATE)
        draw.rectangle([EDGE, LIST_TOP - 14, PANEL - EDGE, LIST_TOP - 13], fill=SLATE)
        top = LIST_TOP
        for shown in self._newest_that_fit(now):
            top = self._draw_entry(draw, shown, top)
        return panel

    def frame(self, sim, verdict: tuple[str, str] | None = None) -> np.ndarray:
        self.log.follow(sim.state.robot)
        picture = Image.new("RGB", SIZE, PAPER)
        picture.paste(self._scene(sim), (0, 0))
        picture.paste(self._band(sim, verdict), (0, SCENE[1]))
        picture.paste(self._panel(sim.time), (SCENE[0], 0))
        return np.asarray(picture)

    def closing(self, sim, result: dict) -> list[np.ndarray]:
        """The frames after the episode: the workplace as it stands, with PASS, or FAIL and the judge's code."""
        verdict = ("PASS", COBALT) if result["success"] else (f"FAIL {result['diagnosis'] or ''}".strip(), SIGNAL_RED)
        return [self.frame(sim, verdict)] * (CLOSING_SECONDS * FPS)
