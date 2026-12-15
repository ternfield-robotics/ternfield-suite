import hashlib

import pytest

from ternfield.seeds import PUBLIC_MASTER, episode_seed, load_master, seed_commitment


def test_episode_seed_is_the_documented_hash():
    digest = hashlib.sha256(b"tt1-0.1/tt1-public/public/7").digest()
    assert episode_seed(PUBLIC_MASTER, "public", 7) == int.from_bytes(digest[:8], "big") >> 1
    assert episode_seed(PUBLIC_MASTER, "public", 7) != episode_seed(PUBLIC_MASTER, "public", 8)
    assert episode_seed(PUBLIC_MASTER, "public", 7) != episode_seed("other", "public", 7)


def test_episode_seeds_are_the_ones_tt1_0_1_used():
    assert episode_seed(PUBLIC_MASTER, "public", 0) == 581831137464056498
    assert episode_seed(PUBLIC_MASTER, "public", 1) == 9178183830194133285
    assert episode_seed(PUBLIC_MASTER, "public", 49) == 7778876973029096557
    assert episode_seed("some-master", "hidden", 0) == 8135811530892917694
    assert episode_seed("some-master", "hidden", 49) == 3152670894638961924


def test_hidden_master_comes_from_a_file(tmp_path):
    secret = tmp_path / "master.txt"
    secret.write_text("not-in-the-repo\n")
    assert load_master("hidden", str(secret)) == "not-in-the-repo"
    assert load_master("public") == PUBLIC_MASTER
    assert seed_commitment("not-in-the-repo") == hashlib.sha256(b"not-in-the-repo").hexdigest()
    with pytest.raises(ValueError):
        load_master("hidden")
