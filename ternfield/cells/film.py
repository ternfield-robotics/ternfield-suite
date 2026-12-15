"""Film strip: how a replay is filmed. The fixed cell camera is the picture, the straight-down pallet camera an
inset, and a plain strip under them says what is going on.

Fonts come from the directory the environment variable TERNFIELD_FONTS names (Schibsted Grotesk for text, IBM Plex
Mono for numbers); without it PIL's built-in font is used."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1280, 720)
STRIP = 56
INSET = (320, 240)
INSET_MARGIN = 16
PAPER, INK, COBALT, SIGNAL_RED = "#EEF0EC", "#10151C", "#1F4FE0", "#C8362B"
CLOSING_SECONDS = 4
FPS = 25
FONT_FILES = {
    "text": "SchibstedGrotesk-Regular.ttf",
    "bold": "SchibstedGrotesk-SemiBold.ttf",
    "mono": "IBMPlexMono-Regular.ttf",
}
RULES = {
    "incomplete": "rule 1, cases missing from the pallet",
    "not_upright": "rule 1, a case not upright and flat",
    "overhang": "rule 2, overhang",
    "over_height": "rule 3, load too high",
    "top_load": "rule 4, top load exceeded",
    "unsupported": "rule 5, a case not supported",
    "failed_transport_test": "rule 6, load shifted in the transport test",
}

INSET_EVERY = 5  # frames between two pictures from the pallet camera
MARGIN = GAP = 24  # px from the strip's ends, and between two of its texts
TEXT_SIZE, SMALLEST_TEXT = 22, 14


@lru_cache
def _font(kind: str, size: int):
    directory = os.environ.get("TERNFIELD_FONTS")
    if directory and (Path(directory) / FONT_FILES[kind]).is_file():
        return ImageFont.truetype(str(Path(directory) / FONT_FILES[kind]), size)
    return ImageFont.load_default(size)


class Caption:
    """The strip under the picture, filled from both ends so that no two texts can overlap: the title on the left,
    then what is put on the right, each text to the left of the one before; the task and who ran it get the room
    that is left between the two, in smaller type or cut short where it is not enough."""

    def __init__(self, title: str, width: int = SIZE[0]):
        self.image = Image.new("RGB", (width, STRIP), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.draw.text((MARGIN, STRIP // 2), title, font=_font("bold", TEXT_SIZE), fill=INK, anchor="lm")
        self.left = MARGIN + self.draw.textlength(title, font=_font("bold", TEXT_SIZE)) + GAP
        self.right = width - MARGIN

    def put_right(self, text: str, kind: str = "text", fill: str = INK, widest: str = "") -> None:
        """`widest` is the longest text this place ever shows, in plain type: it keeps the room, so the strip does
        not jump."""
        font = _font(kind, TEXT_SIZE)
        self.draw.text((self.right, STRIP // 2), text, font=font, fill=fill, anchor="rm")
        room = self.draw.textlength(widest, font=_font("text", TEXT_SIZE))
        self.right -= max(self.draw.textlength(text, font=font), room) + GAP

    def put_between(self, text: str) -> None:
        room = self.right - self.left
        size = TEXT_SIZE
        while size > SMALLEST_TEXT and self.draw.textlength(text, font=_font("text", size)) > room:
            size -= 1
        font = _font("text", size)
        while len(text) > 1 and self.draw.textlength(text, font=font) > room:
            text = text[:-2] + "…"
        self.draw.text((self.left, STRIP // 2), text, font=font, fill=INK, anchor="lm")


class Film:
    """Built by `ternfield.replay` with the run's contract; `frame` is called every other control step."""

    def __init__(self, contract: dict, speed: int = 1, label: str | None = None):
        self.speed = speed  # the video runs this many times as fast as the simulated time
        self.task = contract["task"]
        self.who = label or (contract["llm"]["model"] if contract.get("llm") else contract["controller"])
        self.frames, self.inset = 0, None

    def _strip(self, sim, verdict: tuple[str, str] | None) -> Image.Image:
        caption = Caption("Mixed-case palletizing")
        total = len(sim.scene.extra.cases)
        state = sim.state
        if verdict is not None:
            caption.put_right(verdict[0], "bold", verdict[1])
        else:
            caption.put_right(f"{sim.time:7.1f} s" + (f"  {self.speed}x" if self.speed > 1 else ""), "mono")
            doing = "transport test" if state.testing else f"case {min(max(state.released, 1), total)} of {total}"
            caption.put_right(doing, widest="transport test")
            caption.put_right("protective stop" if state.protective_stop else "", fill=SIGNAL_RED, widest="protective stop")
        caption.put_between(f"{self.task}  ·  {self.who}")
        return caption.image

    def frame(self, sim, verdict: tuple[str, str] | None = None) -> np.ndarray:
        width, height = SIZE
        picture = Image.new("RGB", SIZE, PAPER)
        picture.paste(Image.fromarray(sim.render("cell", width, height - STRIP)), (0, 0))
        if self.frames % INSET_EVERY == 0:  # software rendering: the second view is the dear part of a frame
            # Rendered at the size of the main view and cut down: a second size would mean a second renderer, and
            # changing between two of them costs seconds per frame.
            view = Image.fromarray(sim.render("pallet_top", width, height - STRIP))
            cut = (height - STRIP) * INSET[0] // INSET[1]
            self.inset = view.crop(((width - cut) // 2, 0, (width + cut) // 2, height - STRIP)).resize(INSET, Image.LANCZOS)
        self.frames += 1
        left, top = width - INSET[0] - INSET_MARGIN, INSET_MARGIN
        draw = ImageDraw.Draw(picture)
        draw.rectangle([left - 3, top - 3, left + INSET[0] + 2, top + INSET[1] + 24], fill=PAPER)
        picture.paste(self.inset, (left, top))
        draw.text((left + 6, top + INSET[1] + 11), "pallet camera", font=_font("text", 14), fill=INK, anchor="lm")
        picture.paste(self._strip(sim, verdict), (0, height - STRIP))
        return np.asarray(picture)

    def closing(self, sim, result: dict) -> list[np.ndarray]:
        """The frames after the episode: the cell as it stands, with PASS or the first rule broken."""
        if result["success"]:
            verdict = ("PASS", COBALT)
        else:
            reason = result["diagnosis"] or "failed"
            verdict = (f"FAIL: {RULES.get(reason, reason.replace('_', ' '))}", SIGNAL_RED)
        return [self.frame(sim, verdict)] * (CLOSING_SECONDS * FPS)
