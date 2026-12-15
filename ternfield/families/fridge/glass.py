"""fridge: the glass of a cooler's door, as it is seen. A lightly tinted pane with the sheen of the shop's light on
it: bands across the pane that are brighter and less clear than the glass between them. A shut door then shows as a
pane in front of the stock, and the stock and the shelf labels still read through it. The pane is only seen: nothing
touches it (the door's one solid slab is in scene.py)."""

import mujoco
import numpy as np

NAME = "door_glass"  # the material and its texture
TINT = (0.38, 0.48, 0.48)  # the glass between the bands
SHEEN = (1.0, 1.0, 1.0)
# How much one face of the pane hides of what is behind it, between the bands and in the middle of a band. The pane's
# two faces are both drawn: together they hide 29% and 73%.
CLEAR, BRIGHT = 0.16, 0.48
# The bands' centres and half widths along the pane's diagonal, in pane widths.
BANDS = ((0.34, 0.09), (0.52, 0.03), (1.10, 0.06), (1.24, 0.025))
PIXELS = (128, 288)  # across and up
TURNED = [0.5, 0.5, 0.5, 0.5]  # a box whose x, y, z lie along the door's y, z, x: the picture is on its two faces


def material(spec) -> None:
    """The glass, once for a model."""
    across, up = PIXELS
    u, v = np.meshgrid((np.arange(across) + 0.5) / across, (np.arange(up) + 0.5) / across)
    along = (u + v) / 2  # bands that fall across the pane at 45 degrees
    sheen = np.zeros_like(along)
    for centre, half in BANDS:
        sheen = np.maximum(sheen, np.exp(-(((along - centre) / half) ** 2)))
    colour = np.array(TINT) + sheen[..., None] * (np.array(SHEEN) - TINT)
    cover = (CLEAR + sheen * (BRIGHT - CLEAR)) / BRIGHT  # of the material's own alpha
    data = np.round(np.dstack([colour, cover]) * 255).astype(np.uint8)
    texture = spec.add_texture(name=NAME, type=mujoco.mjtTexture.mjTEXTURE_2D, width=across, height=up, nchannel=4)
    texture.data = data.tobytes()
    # The renderer draws a material's RGB texture, and one of four channels with its alpha; a material's alpha below 1
    # is what makes it draw the pane after the solid things, blended over them.
    glass = spec.add_material(name=NAME, rgba=[1, 1, 1, BRIGHT], specular=0.0)
    glass.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = NAME


def pane(body, name: str, low, high, **more):
    """A pane by two opposite corners in the door's frame, thin along x. Nothing touches it."""
    pos = [(a + b) / 2 for a, b in zip(low, high)]
    half = [abs(b - a) / 2 for a, b in zip(low, high)]
    return body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, quat=TURNED, size=[half[1], half[2], half[0]],
        material=NAME, contype=0, conaffinity=0, **more,
    )  # fmt: skip
