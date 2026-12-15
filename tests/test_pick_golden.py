"""The four jobs that models have been run on stay what they were: for the public seeds 0 to 19 the instruction and
everything the seed decides about the station hash to the digests taken from the tree of task version 3
(commit 0148d18) with this same code."""

import hashlib
import json

import pytest

from ternfield.families.pick import tasks
from ternfield.seeds import PUBLIC_MASTER, episode_seed

SLOTS = range(20)
GOLDEN = {
    "pick_one": "c96beee04b30bd44e473833fa462a764b633eddb60d9d5185f13450d640d6d16",
    "pick_order": "1bc1ab088c7b92f9f792dbb86314250cc945ee0f936fd95df86e8da4f7dc9508",
    "pick_stream_20": "87c04829d09008076436e4a47c8f47bb42e73089500da045eb79e0f269fed29b",
    "pick_stream_40": "c91d7fce42fcde81bb0554b84d8d90baeb120c89c685acf4cc28aa0260dc74f8",
}


def _pose(pose) -> list:
    return [pose.x.hex(), pose.y.hex(), pose.yaw.hex()]


def sampled(task: str, seed: int) -> dict:
    """The instruction and the station of one seed, floats written out exactly."""
    scene = tasks.sample(task, seed)
    station = scene.extra
    return {
        "instruction": scene.instruction,
        "order": [list(line) for line in station.order],
        "tote": _pose(station.tote),
        "carton": _pose(station.carton),
        "packages": [
            [p.name, p.code, p.lie, [v.hex() for v in p.position], [v.hex() for row in p.rotation for v in row]]
            for p in station.packages
        ],
        "belt": None if station.belt is None else [station.belt.speed.hex(), station.belt.phase.hex()],
    }


def digest(task: str) -> str:
    scenes = [sampled(task, episode_seed(PUBLIC_MASTER, "public", slot)) for slot in SLOTS]
    return hashlib.sha256(json.dumps(scenes, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("task", list(GOLDEN))
def test_the_public_scenes_of_the_released_jobs_have_not_changed(task):
    assert digest(task) == GOLDEN[task]
