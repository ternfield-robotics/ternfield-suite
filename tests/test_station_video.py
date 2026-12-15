"""The films of the one-arm stations (fry, lab): the reading under the picture, and a whole frame of each."""

import pytest

from ternfield.families.fry.video import under_oil
from ternfield.families.lab.video import reading
from ternfield.cells.film import SIZE
from ternfield.seeds import PUBLIC_MASTER, episode_seed
from ternfield.sim import Sim
from ternfield.tasks import sample_scene

CONTRACT = {"controller": "llm", "llm": {"model": "any"}, "policy_type": "manual"}


def test_the_fry_reading_names_each_kind_with_its_longest_time_under_the_oil():
    assert under_oil({"tenders": 0.0, "nuggets": 183.4}) == "under oil: nuggets 183 s, tenders   0 s"


def test_a_lid_a_hair_past_shut_reads_zero():
    assert reading(-0.001, "ready") == "lid   0 deg   centrifuge ready"
    assert reading(1.2, "running") == "lid  69 deg   centrifuge running"


@pytest.mark.parametrize(
    ("task", "expected"),
    [("fry_two_batches", "under oil: nuggets   0 s, tenders   0 s"), ("lab_spin_batch", "lid   0 deg   centrifuge ready")],
)
def test_a_frame_of_the_start_has_the_film_size_and_the_reading_of_the_start(task, expected):
    sim = Sim(sample_scene(task, episode_seed(PUBLIC_MASTER, "public", 0)))
    try:
        film = sim.cell.video({"task": task, **CONTRACT}, 4, "a model")
        assert film.reading(sim) == expected
        assert len(expected) <= len(film.WIDEST_READING)
        assert film.headline == "Driven by a model, manual mode"
        assert film.frame(sim).shape == (SIZE[1], SIZE[0], 3)
    finally:
        sim.close()
