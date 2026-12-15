import pytest

from ternfield.stats import (
    episodes_paired,
    episodes_two_proportions,
    mcnemar_exact,
    paired_difference,
    wilson_interval,
)


def test_wilson_matches_published_values():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)
    low, high = wilson_interval(0, 50)
    assert low == 0.0
    assert high == pytest.approx(0.0713, abs=1e-4)
    assert wilson_interval(50, 50)[1] == 1.0


def test_mcnemar_exact_is_the_binomial_tail():
    assert mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
    assert mcnemar_exact(9, 1) == pytest.approx(22 / 1024)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)


def test_paired_difference_brackets_the_point_estimate():
    a = [True] * 40 + [False] * 10
    b = [True] * 30 + [False] * 20
    diff, low, high = paired_difference(a, b)
    assert diff == pytest.approx(0.2)
    assert 0.08 <= low < diff < high <= 0.32
    assert paired_difference(a, a) == (0.0, 0.0, 0.0)


def test_two_proportion_sample_size_matches_textbook():
    # Fleiss, no continuity correction: 0.5 vs 0.6 at alpha 0.05, power 0.8 needs 388 per arm.
    assert episodes_two_proportions(0.5, 0.6) == 388
    assert episodes_two_proportions(0.6, 0.5) == 388
    assert episodes_two_proportions(0.5, 0.9) < episodes_two_proportions(0.5, 0.7)


def test_paired_sample_size():
    # Connor (1987): discordant 0.3, difference 0.1 -> (1.96*sqrt(.3) + 0.8416*sqrt(.29))^2 / 0.01 = 233.1, rounded up.
    assert episodes_paired(0.6, 0.5, discordant=0.3) == 234
    assert episodes_paired(0.6, 0.5, discordant=0.2) < episodes_paired(0.6, 0.5)
    with pytest.raises(ValueError):
        episodes_paired(0.9, 0.5, discordant=0.1)
