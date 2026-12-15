import json

import pytest

from ternfield import perturb
from ternfield.perturb import Perturbation


def test_parse_reads_every_factor():
    parsed = perturb.parse(
        ["obs_noise_mm=5", "friction_scale=0.5", "spawn_scale=1.2", "action_delay_steps=3", "camera_shift_mm=20"]
    )
    assert parsed == Perturbation(5.0, 0.5, 1.2, 3, 20.0)
    assert perturb.parse([]) == Perturbation() and perturb.parse([]).is_identity
    assert not parsed.is_identity


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ("gravity=2", "unknown perturbation 'gravity'"),
        ("friction_scale", "not of the form key=value"),
        ("friction_scale=slippery", "friction_scale must be a number"),
        ("action_delay_steps=1.5", "action_delay_steps must be a whole number"),
        ("obs_noise_mm=-1", "obs_noise_mm must not be negative"),
        ("camera_shift_mm=-1", "camera_shift_mm must not be negative"),
        ("action_delay_steps=-1", "action_delay_steps must not be negative"),
        ("friction_scale=0", "friction_scale must be greater than 0"),
        ("spawn_scale=-2", "spawn_scale must be greater than 0"),
        ("obs_noise_mm=nan", "obs_noise_mm must be a finite number"),
    ],
)
def test_parse_rejects_bad_input_with_a_readable_message(item, message):
    with pytest.raises(ValueError, match=message):
        perturb.parse([item])


def test_parse_rejects_a_repeated_key():
    with pytest.raises(ValueError, match="more than once"):
        perturb.parse(["friction_scale=0.5", "friction_scale=1.5"])


def test_dict_round_trip_survives_json():
    original = Perturbation(obs_noise_mm=2.0, friction_scale=1.5, action_delay_steps=4)
    assert set(original.to_dict()) == {
        "obs_noise_mm",
        "friction_scale",
        "spawn_scale",
        "action_delay_steps",
        "camera_shift_mm",
    }
    assert Perturbation.from_dict(json.loads(json.dumps(original.to_dict()))) == original
    with pytest.raises(ValueError, match="unknown perturbation 'gravity'"):
        Perturbation.from_dict({"gravity": 2.0})
