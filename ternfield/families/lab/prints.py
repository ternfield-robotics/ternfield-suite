"""lab: what is printed or shown, as pictures: a tube's label, the centrifuge's display and its plates, the numbers
on the rotor head, the name on the balance rack, and the faces of the things that stand around on the bench."""

import hashlib
import math
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from ternfield.families.pick.labels import CODE_FONT, FONTS, NAME_FONT

PX_PER_MM = 10
PAPER, INK = (250, 250, 246), (16, 16, 20)
LCD, LCD_INK = (150, 172, 138), (22, 30, 24)
MESSAGES = ("READY", "LID", "EMPTY", "IMBALANCE", "RUN", "END")  # what the display's upper line can say


@lru_cache(maxsize=None)
def _font(file: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / file), size)


def _fit(text: str, file: str, width: float, height: float) -> ImageFont.FreeTypeFont:
    """The font in the largest size at which the text fits the room."""
    return _font(file, max(6, int(min(0.86 * height, 100 * width / _font(file, 100).getlength(text)))))


def _sheet(width_mm: float, height_mm: float, paper=PAPER) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    picture = Image.new("RGB", (round(width_mm * PX_PER_MM), round(height_mm * PX_PER_MM)), paper)
    return picture, ImageDraw.Draw(picture)


def _bars(draw: ImageDraw.ImageDraw, text: str, box) -> None:
    """Bars of a bar code made from the text: not a real symbology, the widths come from a hash."""
    left, top, right, bottom = box
    digest = hashlib.sha256(text.encode()).digest()
    widths = [1 + (byte >> shift) % 3 for byte in digest[:18] for shift in (0, 3)]
    unit = (right - left) / sum(widths)
    x = left
    for k, width in enumerate(widths):
        if k % 2 == 0:
            draw.rectangle((x, top, x + width * unit - 1, bottom), fill=INK)
        x += width * unit


def tube_label(lines: tuple[str, ...], width_mm: float, height_mm: float) -> Image.Image:
    """A specimen label as it is stuck along a tube: the picture's width goes round the tube and its height along
    it, so the print is set turned a quarter: read with the cap to the left."""
    upright, draw = _sheet(height_mm, width_mm)  # as it is read
    w, h = upright.size
    edge = 0.04 * w
    rows = [(0.04, 0.30, NAME_FONT), (0.30, 0.46, CODE_FONT), (0.46, 0.64, NAME_FONT), (0.64, 0.78, CODE_FONT)]
    for line, (top, bottom, file) in zip(lines, rows):
        font = _fit(line, file, w - 2 * edge, (bottom - top) * h)
        draw.text((edge, (top + bottom) / 2 * h), line, font=font, fill=INK, anchor="lm")
    _bars(draw, "".join(lines), (edge, 0.80 * h, w - edge, 0.96 * h))
    return upright.transpose(Image.Transpose.ROTATE_90)


def plate(text: str, width_mm: float, height_mm: float, paper=PAPER, ink=INK, border: bool = True) -> Image.Image:
    """A plate or sticker with lines of capitals, each as large as fits."""
    picture, draw = _sheet(width_mm, height_mm, paper)
    w, h = picture.size
    lines = text.split("\n")
    for k, line in enumerate(lines):
        font = _fit(line, NAME_FONT, 0.90 * w, 0.92 * h / len(lines))
        draw.text((w / 2, h * (k + 0.5) / len(lines)), line, font=font, fill=ink, anchor="mm")
    if border:
        draw.rectangle((2, 2, w - 3, h - 3), outline=ink, width=3)
    return picture


def message(text: str, width_mm: float, height_mm: float) -> Image.Image:
    """The upper line of the display."""
    picture, draw = _sheet(width_mm, height_mm, LCD)
    w, h = picture.size
    font = _fit("IMBALANCE", CODE_FONT, 0.92 * w, 0.9 * h)  # one size for every message
    draw.text((w / 2, h / 2), text, font=font, fill=LCD_INK, anchor="mm")
    return picture


def head_numbers(places: int, radius_mm: float) -> Image.Image:
    """The rotor head from above: a number at each place, read from outside the rotor; place 1 is along +x."""
    size = round(2 * radius_mm * PX_PER_MM)
    picture = Image.new("RGB", (size, size), (52, 54, 58))
    draw = ImageDraw.Draw(picture)
    draw.ellipse((2, 2, size - 3, size - 3), outline=(120, 122, 126), width=3)
    font = _font(NAME_FONT, round(0.34 * size / 2))
    for place in range(places):
        angle = 2 * math.pi * place / places
        tile = Image.new("L", (round(0.5 * size / 2),) * 2, 0)
        ImageDraw.Draw(tile).text((tile.width / 2, tile.height / 2), str(place + 1), font=font, fill=255, anchor="mm")
        tile = tile.rotate(math.degrees(angle) - 90, resample=Image.Resampling.BICUBIC)
        at = (size / 2 + 0.68 * size / 2 * math.cos(angle), size / 2 - 0.68 * size / 2 * math.sin(angle))
        picture.paste((240, 240, 236), (round(at[0] - tile.width / 2), round(at[1] - tile.height / 2)), tile)
    return picture


def clock_face(radius_mm: float, hour: int, minute: int) -> Image.Image:
    size = round(2 * radius_mm * 4)
    picture = Image.new("RGB", (size, size), (252, 252, 250))
    draw = ImageDraw.Draw(picture)
    mid = size / 2
    draw.ellipse((3, 3, size - 4, size - 4), outline=INK, width=10)
    font = _font(NAME_FONT, round(0.15 * size))
    for n in range(1, 13):
        angle = math.radians(30 * n)
        draw.text(
            (mid + 0.74 * mid * math.sin(angle), mid - 0.74 * mid * math.cos(angle)),
            str(n),
            font=font,
            fill=INK,
            anchor="mm",
        )
    for angle, length, width in (
        (math.radians(30 * (hour % 12) + minute / 2), 0.45, 14),
        (math.radians(6 * minute), 0.66, 9),
    ):
        draw.line(
            (mid, mid, mid + length * mid * math.sin(angle), mid - length * mid * math.cos(angle)),
            fill=INK,
            width=width,
        )
    draw.ellipse((mid - 12, mid - 12, mid + 12, mid + 12), fill=INK)
    return picture
