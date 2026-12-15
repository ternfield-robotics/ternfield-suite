"""Robustness factors: one named deviation from the validated setup per run.

python -m ternfield.run ... --perturb friction_scale=0.5
"""

from dataclasses import asdict, dataclass, fields

import numpy as np

# Sub-streams of the episode seed. Stream 2 belongs to the random controller.
NOISE_STREAM = 1
CAMERA_STREAM = 3


@dataclass(frozen=True)
class Perturbation:
    obs_noise_mm: float = 0.0  # Gaussian sigma per axis on observed block and marker positions
    friction_scale: float = 1.0  # multiplies the sliding friction of blocks, table and zone surfaces
    spawn_scale: float = 1.0  # scales the placement region about its centre in x and y
    action_delay_steps: int = 0  # policy interface: control steps between issuing an action and applying it
    camera_shift_mm: float = 0.0  # displacement of the overhead camera from its reported pose

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            wanted = (int,) if field.type is int else (int, float)
            if isinstance(value, bool) or not isinstance(value, wanted) or not np.isfinite(value):
                kind = "a whole number" if field.type is int else "a finite number"
                raise ValueError(f"perturbation {field.name} must be {kind}, got {value!r}")
        for name in ("obs_noise_mm", "action_delay_steps", "camera_shift_mm"):
            if getattr(self, name) < 0:
                raise ValueError(f"perturbation {name} must not be negative, got {getattr(self, name)!r}")
        for name in ("friction_scale", "spawn_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"perturbation {name} must be greater than 0, got {getattr(self, name)!r}")

    @property
    def is_identity(self) -> bool:
        return self == Perturbation()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Perturbation":
        unknown = sorted(set(values) - {field.name for field in fields(cls)})
        if unknown:
            raise ValueError(f"unknown perturbation {unknown[0]!r}; choose from {[f.name for f in fields(cls)]}")
        return cls(**values)

    def noisy(self, rng: np.random.Generator, position) -> np.ndarray:
        """`position` as observed: with a fresh noise draw per axis, or untouched without noise."""
        position = np.asarray(position, dtype=np.float64)
        if self.obs_noise_mm == 0:
            return position
        return position + rng.normal(0.0, self.obs_noise_mm / 1000, size=position.shape)

    def camera_offset(self, seed: int) -> np.ndarray:
        """Displacement of the overhead camera in metres, in a direction fixed by the episode seed."""
        direction = np.random.default_rng([seed, CAMERA_STREAM]).normal(size=3)
        return direction / np.linalg.norm(direction) * self.camera_shift_mm / 1000


def noise_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng([seed, NOISE_STREAM])


def parse(items: list[str]) -> Perturbation:
    """Build a perturbation from `key=value` strings, as given to `--perturb`."""
    types = {field.name: field.type for field in fields(Perturbation)}
    values = {}
    for item in items:
        key, separator, text = item.partition("=")
        if not separator:
            raise ValueError(f"perturbation {item!r} is not of the form key=value")
        if key not in types:
            raise ValueError(f"unknown perturbation {key!r}; choose from {list(types)}")
        if key in values:
            raise ValueError(f"perturbation {key} is given more than once")
        try:
            values[key] = types[key](text)
        except ValueError:
            kind = "a whole number" if types[key] is int else "a number"
            raise ValueError(f"perturbation {key} must be {kind}, got {text!r}") from None
    return Perturbation(**values)
