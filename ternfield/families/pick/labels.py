"""pick: the printed faces of the packages, as pictures. Each is drawn from the catalogue entry alone, with the
two font files in `fonts/`, so the same product always carries the same print. A carton has a top face and a long
side; a can or bottle has a wrap-around label with the same panel on its front and on its back. A face shows the
product name in the largest type that fits, and under it the product code and a bar code made from the code."""

import hashlib
import math
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .catalogue import BOTTLE, PRODUCTS, Product

FONTS = Path(__file__).parent / "fonts"
NAME_FONT, CODE_FONT = "SchibstedGrotesk-SemiBold.ttf", "IBMPlexMono-Regular.ttf"
PX_PER_MM = 6
PAPER, INK = (246, 246, 240), (18, 18, 22)
LEADING = 1.12  # line height over type size
WRAP_SHARE = 0.72  # of a round package's body height that the label covers
ROUND_TEXT_SHARE = 0.68  # of a panel's width that carries text: what faces a viewer before the curve turns it away
BARS = 30
MARGIN_MM = 2.0  # between the panel's edge and its print
FOOT_MM = (4.5, 10.0)  # least and most height of the row with the code


@lru_cache(maxsize=None)
def _font(file: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / file), size)


def _rgb(colour) -> tuple[int, int, int]:
    return tuple(round(255 * c) for c in colour)


def _breaks(words: list[str], most: int):
    """Every way to set the words in up to `most` lines."""
    for lines in range(1, min(most, len(words)) + 1):
        for cuts in combinations(range(1, len(words)), lines - 1):
            edges = (0, *cuts, len(words))
            yield [" ".join(words[a:b]) for a, b in zip(edges, edges[1:])]


def _fit(text: str, width: float, height: float, most: int) -> tuple[list[str], int]:
    """The lines and the type size (px) that set `text` largest in a box of `width` by `height` px."""
    probe = _font(NAME_FONT, 100)
    best = ([text], 1)
    for lines in _breaks(text.split(), most):
        size = int(min(100 * width / max(probe.getlength(line) for line in lines), height / (len(lines) * LEADING)))
        if size > best[1]:
            best = (lines, size)
    return best


def _bars(draw: ImageDraw.ImageDraw, code: str, box: tuple[float, float, float, float]) -> None:
    """A bar code that stands for the product code: looks like one, is not a readable symbology."""
    left, top, right, bottom = box
    bits = "".join(f"{byte:08b}" for byte in hashlib.sha256(code.encode()).digest())[:BARS]
    module = (right - left) / (2 * BARS + 1)
    for k, bit in enumerate(bits):
        x = left + (2 * k + 1) * module
        draw.rectangle([round(x), round(top), round(x + module * (1.6 if bit == "1" else 0.7)), round(bottom)], fill=INK)


def _panel(product: Product, width_mm: float, height_mm: float, most: int, text_share: float = 1.0) -> Image.Image:
    """One printed panel: an accent band, the name, the code and the bar code, on label paper."""
    width, height = round(width_mm * PX_PER_MM), round(height_mm * PX_PER_MM)
    panel = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(panel)
    band = round(0.07 * height)
    draw.rectangle([0, 0, width, band], fill=_rgb(product.design.accent))
    text_width = text_share * width - 2 * MARGIN_MM * PX_PER_MM
    left = (width - text_width) / 2
    foot = min(max(0.20 * height, FOOT_MM[0] * PX_PER_MM), FOOT_MM[1] * PX_PER_MM)  # the row of the code and the bar code
    top, room = band + MARGIN_MM * PX_PER_MM, height - band - foot - 3 * MARGIN_MM * PX_PER_MM
    lines, size = _fit(product.name, text_width, room, most)
    font = _font(NAME_FONT, size)
    for k, line in enumerate(lines):
        draw.text((left, top + (room - len(lines) * size * LEADING) / 2 + (k + 0.5) * size * LEADING), line, font=font, fill=INK, anchor="lm")
    row = height - MARGIN_MM * PX_PER_MM - foot / 2
    code = _font(CODE_FONT, max(int(0.62 * foot), 8))
    draw.text((left, row), product.code, font=code, fill=INK, anchor="lm")
    bars_left = left + code.getlength(product.code + "  ")
    if left + text_width - bars_left > foot:
        _bars(draw, product.code, (bars_left, row - 0.36 * foot, left + text_width, row + 0.36 * foot))
    return panel


def _on_board(panel: Image.Image, width_mm: float, height_mm: float, colour) -> Image.Image:
    """A carton face: the printed board with the panel in its middle."""
    face = Image.new("RGB", (round(width_mm * PX_PER_MM), round(height_mm * PX_PER_MM)), _rgb(colour))
    face.paste(panel, ((face.width - panel.width) // 2, (face.height - panel.height) // 2))
    return face


def _along(product: Product, width_mm: float, height_mm: float) -> Image.Image:
    """A bottle's panel: printed along the bottle's length, so that the type comes out larger than it would around
    a body this narrow."""
    print_ = _panel(product, height_mm, ROUND_TEXT_SHARE * width_mm, 3).rotate(-90, expand=True)
    panel = Image.new("RGB", (round(width_mm * PX_PER_MM), round(height_mm * PX_PER_MM)), PAPER)
    panel.paste(print_, ((panel.width - print_.width) // 2, 0))
    return panel


def wrap_height(product: Product) -> float:
    """m of a can's or bottle's body that its label covers."""
    return WRAP_SHARE * product.design.size[1]


@lru_cache(maxsize=None)
def faces(code: str) -> dict[str, Image.Image]:
    """The pictures of a product's printed faces, upright as a reader holds them: `top` and `side` of a carton
    (length across), or `wrap` of a can or bottle (once around, left to right)."""
    product = PRODUCTS[code]
    design = product.design
    if not product.round:
        length, width, height = (1000 * v for v in design.size)
        edge = 4.0
        return {
            "top": _on_board(_panel(product, length - 2 * edge, width - 2 * edge, 2), length, width, design.colour),
            "side": _on_board(_panel(product, length - 2 * edge, height - 2 * edge, 2), length, height, design.colour),
        }
    half_round, tall = 1000 * math.pi * design.size[0] / 2, 1000 * wrap_height(product)
    panel = _along(product, half_round, tall) if design.shape == BOTTLE else _panel(product, half_round, tall, 4, ROUND_TEXT_SHARE)
    wrap = Image.new("RGB", (2 * panel.width, panel.height))
    wrap.paste(panel, (0, 0))
    wrap.paste(panel, (panel.width, 0))
    seam = ImageDraw.Draw(wrap)
    for x in (0, panel.width):  # where the two panels meet
        seam.rectangle([x - 2, 0, x + 2, panel.height], fill=_rgb(design.accent))
    return {"wrap": wrap}


def pixels(picture: Image.Image) -> np.ndarray:
    return np.asarray(picture, dtype=np.uint8)
