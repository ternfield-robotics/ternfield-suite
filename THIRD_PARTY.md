# Third-party material

This file lists everything in or used by this repository that was not written for the suite. Sources and licences
are quoted from the files themselves.

## Fetched at install time, not in this repository

`python -m ternfield.fetch_assets` makes a sparse clone of MuJoCo Menagerie and copies three model folders and
Menagerie's top-level `LICENSE` into `assets_external/mujoco_menagerie/` (or into the directory named by
`TERNFIELD_ASSETS`).

- Source: https://github.com/google-deepmind/mujoco_menagerie
- Pinned commit: `526cc497b73413ecd990200b926be9357c6e6b26` (`MENAGERIE_COMMIT` in `ternfield/fetch_assets.py`)

| Folder | What | Licence, as stated in the folder | Copyright line in its `LICENSE` |
|---|---|---|---|
| `universal_robots_ur10e/` | MJCF model and meshes of the Universal Robots UR10e arm | BSD-3-Clause (`README.md` and `LICENSE` of the folder) | Copyright 2018 ROS Industrial Consortium |
| `universal_robots_ur5e/` | MJCF model and meshes of the Universal Robots UR5e arm | BSD-3-Clause (`README.md` and `LICENSE` of the folder) | Copyright 2018 ROS Industrial Consortium |
| `robotiq_2f85/` | MJCF model and meshes of the Robotiq 2F-85 gripper | BSD-2-Clause (`README.md` and `LICENSE` of the folder) | Copyright (c) 2013, ROS-Industrial |

The READMEs of the two arms say that the model is derived from the maker's publicly available URDF description.

The suite changes these models in memory only (`ternfield/general/model.py`, `ternfield/general/dual_model.py`): it
attaches the gripper to the arm, adds a tool centre point and a wrist camera, replaces the free joint in each
finger by a parallelogram, and for the two-arm robot puts two arms on a lift. No file of the fetched folders is
modified.

## In this repository

| Path | What | Source | Licence |
|---|---|---|---|
| `ternfield/families/pick/fonts/IBMPlexMono-Regular.ttf` | font for the product codes on package labels | IBM Plex, version 2.3 according to the file's name table | SIL Open Font License 1.1. The file's name table says "Copyright 2017 IBM Corp. All rights reserved." and gives the licence URL `scripts.sil.org/OFL`. See `ternfield/families/pick/fonts/LICENCE.md`. |
| `ternfield/families/pick/fonts/SchibstedGrotesk-SemiBold.ttf` | font for the product names on package labels | https://github.com/schibsted/schibsted-grotesk, version 1.100 according to the file's name table | SIL Open Font License 1.1. The file's name table says "Copyright 2023 The Schibsted-Grotesk Project Authors" and gives the licence URL `https://scripts.sil.org/OFL`. See `ternfield/families/pick/fonts/LICENCE.md`. |

The full text of the licence is in `ternfield/families/pick/fonts/OFL.txt`. That file was put together for this
release from the two fonts' copyright lines and the standard text of the licence.

There are no mesh, image or texture files in this repository. Floors, walls, labels and legend plates are drawn by
the code when a scene is built.

## Optional, supplied by the user

A replay film looks in the directory named by `TERNFIELD_FONTS` for `SchibstedGrotesk-Regular.ttf`,
`SchibstedGrotesk-SemiBold.ttf` and `IBMPlexMono-Regular.ttf` (`ternfield/cells/film.py`). Without them it uses the
built-in font of Pillow. `SchibstedGrotesk-Regular.ttf` is not in this repository.

## Python packages

Installed by `uv sync` from PyPI, pinned in `uv.lock`, not in this repository. Licences as declared in each
package's metadata.

| Package | Licence |
|---|---|
| mujoco 3.11.0 | Apache-2.0 |
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| pillow | MIT-CMU |
| imageio | BSD-2-Clause |
| imageio-ffmpeg | BSD-2-Clause. Its wheel contains an ffmpeg binary, which has its own licence; see the package. |
| pytest (development only) | MIT |

Their dependencies are listed in `uv.lock`.

## Figures taken from data sheets

`ternfield/general/robot.py` holds kinematic parameters, joint limits and speeds of the UR10e and the UR5e and the stroke and
force range of the 2F-85. `docs/general-interface.md` cites the Robotiq instruction manual for the gripper's
figures. Only numbers were taken. No file was copied.
