import pytest

from ternfield.ik import top_down_rotation, yaw_of


def test_yaw_round_trips_through_the_rotation():
    for yaw in (-1.5, -0.4, 0.0, 0.9, 1.5):
        assert yaw_of(top_down_rotation(yaw)) == pytest.approx(yaw)
