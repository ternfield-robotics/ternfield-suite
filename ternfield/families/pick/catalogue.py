"""pick: what the distributor stocks. Sixteen products in retail packages: folding cartons of fasteners and small
goods, aerosol cans, bottles. Sizes and masses are those of such packages, rounded; packages of one product line
have the same size, colour and layout and differ in the printed text alone."""

from dataclasses import dataclass

CARTON, CAN, BOTTLE = "carton", "spray can", "bottle"


@dataclass(frozen=True)
class Line:
    """A product line: one package design."""

    shape: str
    size: tuple[float, float, float]  # m. Carton: length, width, height as it stands. Can, bottle: diameter, body height, height with cap
    colour: tuple[float, float, float]  # the printed carton, the can's lacquer, the bottle's plastic
    accent: tuple[float, float, float]  # the band on the label; the cap of a can or bottle
    cap_diameter: float = 0.0  # m, cans and bottles


@dataclass(frozen=True)
class Product:
    code: str
    name: str  # printed on the label exactly so
    line: str
    kg: float

    @property
    def design(self) -> Line:
        return LINES[self.line]

    @property
    def round(self) -> bool:
        return self.design.shape != CARTON

    @property
    def height(self) -> float:
        """m from the base to the top of the package as it stands."""
        return self.design.size[2]


LINES = {
    "hex_bolts": Line(CARTON, (0.120, 0.075, 0.065), (0.13, 0.22, 0.40), (0.95, 0.70, 0.10)),
    "hex_nuts": Line(CARTON, (0.095, 0.070, 0.055), (0.16, 0.36, 0.26), (0.95, 0.70, 0.10)),
    "washers": Line(CARTON, (0.090, 0.065, 0.045), (0.42, 0.44, 0.47), (0.95, 0.70, 0.10)),
    "wood_screws": Line(CARTON, (0.110, 0.065, 0.050), (0.80, 0.50, 0.12), (0.20, 0.20, 0.22)),
    "cable_ties": Line(CARTON, (0.215, 0.070, 0.040), (0.90, 0.90, 0.87), (0.20, 0.20, 0.22)),
    "eyewear": Line(CARTON, (0.165, 0.065, 0.055), (0.10, 0.45, 0.50), (0.92, 0.92, 0.90)),
    "sprays": Line(CAN, (0.065, 0.165, 0.200), (0.80, 0.81, 0.82), (0.12, 0.12, 0.13), cap_diameter=0.056),
    "cleaners": Line(CAN, (0.065, 0.200, 0.235), (0.14, 0.15, 0.17), (0.95, 0.70, 0.10), cap_diameter=0.056),
    "fluids": Line(BOTTLE, (0.058, 0.120, 0.150), (0.90, 0.90, 0.86), (0.12, 0.30, 0.55), cap_diameter=0.030),
    "threadlockers": Line(BOTTLE, (0.040, 0.085, 0.110), (0.86, 0.87, 0.84), (0.12, 0.30, 0.55), cap_diameter=0.022),
}
PRODUCTS = {
    product.code: product
    for product in (
        Product("HB-0840", "Hex bolts M8 x 40, box of 50", "hex_bolts", 1.05),
        Product("HB-0860", "Hex bolts M8 x 60, box of 50", "hex_bolts", 1.40),
        Product("HB-1040", "Hex bolts M10 x 40, box of 50", "hex_bolts", 1.75),
        Product("HN-0800", "Hex nuts M8, box of 100", "hex_nuts", 0.52),
        Product("HN-1000", "Hex nuts M10, box of 100", "hex_nuts", 1.10),
        Product("FW-0800", "Flat washers M8, box of 200", "washers", 0.38),
        Product("WS-0440", "Wood screws 4 x 40, box of 200", "wood_screws", 0.50),
        Product("WS-0560", "Wood screws 5 x 60, box of 100", "wood_screws", 0.62),
        Product("CT-0200", "Cable ties 200 mm, box of 100", "cable_ties", 0.14),
        Product("SG-0100", "Safety glasses, clear", "eyewear", 0.07),
        Product("PO-0400", "Penetrating oil, 400 ml", "sprays", 0.39),
        Product("SS-0400", "Silicone spray, 400 ml", "sprays", 0.38),
        Product("BC-0500", "Brake cleaner, 500 ml", "cleaners", 0.47),
        Product("CF-0250", "Cutting fluid, 250 ml", "fluids", 0.30),
        Product("TL-050M", "Threadlocker, medium strength, 50 ml", "threadlockers", 0.085),
        Product("TL-050H", "Threadlocker, high strength, 50 ml", "threadlockers", 0.085),
    )
}
CODES = tuple(PRODUCTS)


def look_alikes(code: str) -> tuple[str, ...]:
    """The other products in the same package design."""
    line = PRODUCTS[code].line
    return tuple(other for other in CODES if other != code and PRODUCTS[other].line == line)
