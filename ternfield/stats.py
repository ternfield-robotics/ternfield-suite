"""Statistics for success rates: intervals, paired comparison, sample sizes."""

import math
from statistics import NormalDist

import numpy as np


def _z(probability: float) -> float:
    return NormalDist().inv_cdf(probability)


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = _z(1 - (1 - confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_difference(
    a: list[bool], b: list[bool], confidence: float = 0.95, n_boot: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Success-rate difference a - b on the same episodes with a paired bootstrap CI."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty outcome lists")
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    resampled = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    return float(diff.mean()), float(low), float(high)


def episodes_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Episodes per arm to tell p1 from p2 with two independent runs (two-sided z-test)."""
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    mean = (p1 + p2) / 2
    spread = _z(1 - alpha / 2) * math.sqrt(2 * mean * (1 - mean)) + _z(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil(spread**2 / (p1 - p2) ** 2)


def episodes_paired(
    p1: float, p2: float, alpha: float = 0.05, power: float = 0.8, discordant: float | None = None
) -> int:
    """Episodes to tell p1 from p2 when both run on the same seeds (McNemar, Connor 1987).

    `discordant` is the probability that the two runs disagree on an episode. It
    defaults to the value under independence, which is conservative when outcomes
    are positively correlated across runs.
    """
    delta = abs(p1 - p2)
    if delta == 0:
        raise ValueError("p1 and p2 must differ")
    if discordant is None:
        discordant = p1 * (1 - p2) + p2 * (1 - p1)
    if discordant < delta:
        raise ValueError("discordant probability cannot be below |p1 - p2|")
    spread = _z(1 - alpha / 2) * math.sqrt(discordant) + _z(power) * math.sqrt(discordant - delta**2)
    return math.ceil(spread**2 / delta**2)
