"""Fetch the robot models that are too large for this repository.

python -m ternfield.fetch_assets                 # sparse clone of MuJoCo Menagerie at the pinned commit
python -m ternfield.fetch_assets --from DIR      # copy from a local clone of mujoco_menagerie instead

The folders land in `assets_external/` at the repository root (git-ignored), or in the directory that the
environment variable TERNFIELD_ASSETS names. Every run record carries the pinned commit (`record.make_contract`).
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
MENAGERIE_FOLDERS = ("universal_robots_ur10e", "universal_robots_ur5e", "robotiq_2f85")
PINNED = {"mujoco_menagerie": MENAGERIE_COMMIT}


def assets_dir() -> Path:
    override = os.environ.get("TERNFIELD_ASSETS")
    return Path(override) if override else Path(__file__).resolve().parent.parent / "assets_external"


def menagerie(folder: str) -> Path:
    """The directory of one Menagerie model; raises with the command to run when it has not been fetched."""
    path = assets_dir() / "mujoco_menagerie" / folder
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is missing: run `python -m ternfield.fetch_assets` (or set TERNFIELD_ASSETS)")
    return path


def _checkout(target: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(target), *args], check=True)

    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", MENAGERIE_URL, str(target)], check=True)
    git("sparse-checkout", "set", *MENAGERIE_FOLDERS)
    git("checkout", MENAGERIE_COMMIT)


def _checked_local(source: Path) -> None:
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    if head.stdout.strip() != MENAGERIE_COMMIT:
        raise SystemExit(f"{source} is at {head.stdout.strip()}, not at the pinned commit {MENAGERIE_COMMIT}")


def fetch(source: Path | None = None) -> Path:
    destination = assets_dir() / "mujoco_menagerie"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        if source is None:
            source = Path(scratch) / "menagerie"
            _checkout(source)
        else:
            _checked_local(source)
        for folder in MENAGERIE_FOLDERS:
            shutil.rmtree(destination / folder, ignore_errors=True)
            shutil.copytree(source / folder, destination / folder)  # the model's LICENSE comes with it
        shutil.copy(source / "LICENSE", destination / "LICENSE")
    (destination / "COMMIT").write_text(MENAGERIE_COMMIT + "\n")
    return destination


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--from", dest="source", help="a local clone of mujoco_menagerie at the pinned commit")
    args = p.parse_args()
    print(f"assets in {fetch(Path(args.source) if args.source else None)}")


if __name__ == "__main__":
    main()
