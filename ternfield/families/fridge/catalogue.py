"""fridge: what the cooler sells. Three kinds of unit with the sizes and filled weights of the real ones: a 330 ml
can (66 x 115 mm, 0.35 kg), a 500 ml PET bottle (65 x 215 mm, 0.53 kg) and a 1 l gable-less carton (70 x 70 x 240
mm, 1.05 kg). Twelve generic products, four of each kind, one for each lane of the cooler."""

from dataclasses import dataclass

CAN, BOTTLE, CARTON = "can", "bottle", "carton"


@dataclass(frozen=True)
class Kind:
    name: str
    said: str  # as an instruction names one unit
    width: float  # m: diameter, or the side of the square carton
    height: float
    kg: float
    friction: float  # sliding, on a shelf, on the crate and on another unit
    body_height: float  # a bottle is this high below its shoulder; the others all the way


KINDS = {
    CAN: Kind(CAN, "330 ml can", 0.066, 0.115, 0.35, 0.35, 0.115),
    BOTTLE: Kind(BOTTLE, "500 ml bottle", 0.065, 0.215, 0.53, 0.40, 0.150),
    CARTON: Kind(CARTON, "1 l carton", 0.070, 0.240, 1.05, 0.45, 0.240),
}
NECK = 0.030  # diameter of a bottle's neck and cap


@dataclass(frozen=True)
class Product:
    name: str  # as the shelf label and the instruction give it
    kind: str
    colour: tuple[float, float, float]  # the unit
    accent: tuple[float, float, float]  # its print and cap


PRODUCTS = {
    product.name: product
    for product in (
        Product("Cola 330 ml", CAN, (0.70, 0.08, 0.08), (0.97, 0.97, 0.95)),
        Product("Lemonade 330 ml", CAN, (0.95, 0.83, 0.20), (0.13, 0.42, 0.20)),
        Product("Orange soda 330 ml", CAN, (0.95, 0.50, 0.10), (0.98, 0.96, 0.90)),
        Product("Tonic 330 ml", CAN, (0.82, 0.84, 0.86), (0.10, 0.25, 0.55)),
        Product("Water 500 ml", BOTTLE, (0.62, 0.80, 0.93), (0.10, 0.30, 0.65)),
        Product("Soda water 500 ml", BOTTLE, (0.60, 0.86, 0.78), (0.05, 0.40, 0.33)),
        Product("Iced tea 500 ml", BOTTLE, (0.66, 0.42, 0.20), (0.98, 0.90, 0.60)),
        Product("Apple fizz 500 ml", BOTTLE, (0.86, 0.78, 0.38), (0.25, 0.50, 0.15)),
        Product("Milk 1 l", CARTON, (0.96, 0.96, 0.94), (0.12, 0.35, 0.70)),
        Product("Orange juice 1 l", CARTON, (0.97, 0.62, 0.15), (0.99, 0.97, 0.90)),
        Product("Apple juice 1 l", CARTON, (0.55, 0.72, 0.25), (0.99, 0.97, 0.90)),
        Product("Oat drink 1 l", CARTON, (0.80, 0.70, 0.55), (0.30, 0.20, 0.12)),
    )
}


def kind_of(product: str) -> Kind:
    return KINDS[PRODUCTS[product].kind]


def of_kind(kind: str) -> tuple[str, ...]:
    return tuple(name for name, product in PRODUCTS.items() if product.kind == kind)
