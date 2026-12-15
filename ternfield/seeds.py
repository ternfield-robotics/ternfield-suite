"""Episode seeds derived from a master string, and the commitment to that string."""

import hashlib
from pathlib import Path

# Stays fixed across suite versions so that tt1-0.1 and tt1-0.2 run the same scenes.
SEED_NAMESPACE = "tt1-0.1"
PUBLIC_MASTER = "tt1-public"
SPLITS = ("public", "hidden")


def episode_seed(master: str, split: str, slot: int) -> int:
    digest = hashlib.sha256(f"{SEED_NAMESPACE}/{master}/{split}/{slot}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def seed_commitment(master: str) -> str:
    return hashlib.sha256(master.encode()).hexdigest()


def load_master(split: str, master_file: str | None = None) -> str:
    """The public master is fixed; the hidden one is read from a caller-supplied file."""
    if split == "public":
        return PUBLIC_MASTER
    if split != "hidden":
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    if master_file is None:
        raise ValueError("the hidden split needs --master-file")
    master = Path(master_file).read_text().strip()
    if not master:
        raise ValueError("master file is empty")
    return master


def parse_slots(text: str) -> list[int]:
    """The slots of a range `A-B` (both included), or the one slot `A`."""
    first, _, last = text.partition("-")
    if not first.isdecimal() or not (last or first).isdecimal() or int(last or first) < int(first):
        raise ValueError(f"slots must be given as A-B with A not above B, or as one number, not {text!r}")
    return list(range(int(first), int(last or first) + 1))
