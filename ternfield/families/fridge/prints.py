"""fridge: what is printed, as pictures: the shelf-edge label of a lane and the print on a unit. Each is drawn from
the product's catalogue entry alone, so the same product always looks the same. A label shows the product's name in
two lines, the size under the name, each as large as fits, black on white."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from ternfield.families.pick.labels import FONTS, NAME_FONT

from .catalogue import PRODUCTS

PX_PER_MM = 8
PAPER, INK = (250, 250, 246), (16, 16, 20)


@lru_cache(maxsize=None)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / NAME_FONT), size)


def split(name: str) -> tuple[str, str]:
    """A product name as its two lines: what it is, and the size ("Cola", "330 ml")."""
    words = name.split()
    return " ".join(words[:-2]), " ".join(words[-2:])


def _set(draw: ImageDraw.ImageDraw, lines, box, fill) -> None:
    """Set lines of text centred in a box, each as large as its share of the box allows."""
    left, top, right, bottom = box
    row = (bottom - top) / len(lines)
    for k, line in enumerate(lines):
        size = int(min(0.86 * row, 100 * 0.94 * (right - left) / _font(100).getlength(line)))
        draw.text(((left + right) / 2, top + (k + 0.5) * row), line, font=_font(size), fill=fill, anchor="mm")


def _rgb(colour) -> tuple[int, int, int]:
    return tuple(round(255 * c) for c in colour)


@lru_cache(maxsize=None)
def shelf_label(name: str, width_mm: float, height_mm: float) -> Image.Image:
    picture = Image.new("RGB", (round(width_mm * PX_PER_MM), round(height_mm * PX_PER_MM)), PAPER)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, picture.width - 1, picture.height - 1), outline=INK, width=4)
    what, size = split(name)
    edge, cut = 0.03 * picture.width, 0.64 * picture.height
    _set(draw, [what], (edge, 0.04 * picture.height, picture.width - edge, cut), INK)
    _set(draw, [size], (edge, cut, picture.width - edge, 0.97 * picture.height), INK)
    return picture


@lru_cache(maxsize=None)
def unit_print(name: str, width_mm: float, height_mm: float, panels: int) -> Image.Image:
    """The print on a unit: `panels` times the same panel side by side (a wrap-around label has two, a carton's
    face one), the product's colour with its name in the accent colour."""
    product = PRODUCTS[name]
    picture = Image.new("RGB", (round(width_mm * PX_PER_MM), round(height_mm * PX_PER_MM)), _rgb(product.colour))
    draw = ImageDraw.Draw(picture)
    panel = picture.width / panels
    for k in range(panels):
        left = k * panel + 0.2 * panel
        box = (left, 0.25 * picture.height, left + 0.6 * panel, 0.75 * picture.height)
        draw.rectangle((box[0] - 0.04 * panel, box[1], box[2] + 0.04 * panel, box[3]), fill=_rgb(product.accent))
        _set(draw, split(name), box, _rgb(product.colour))
    return picture
