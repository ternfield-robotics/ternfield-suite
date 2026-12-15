"""G1: the cameras a workplace declares. Three in every scene: `wrist` on the tool, `cam_left` and `cam_right` fixed
left and right of the robot. A declaration is the single source for the model, the calibration the robot is told
and the system text; `tests/test_general.py` checks the text against the simulator."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from . import model

IMAGE_SIZE = (640, 480)
NAMES = (model.WRIST_CAMERA, "cam_left", "cam_right")
MAX_IMAGES_PER_REPLY = 4


@dataclass(frozen=True)
class FixedCamera:
    """A camera on a stand. `position` and `target` are in the robot's base frame; the image's up is the base z."""

    name: str
    mount: str  # what it is mounted on, in words
    position: tuple[float, float, float]
    target: tuple[float, float, float]  # the point the optical axis passes through
    fovy: float  # degrees, vertical

    def rotation(self) -> np.ndarray:
        """Columns: the camera's x (image right), y (image down) and z (along the view) in the base frame."""
        forward = np.subtract(self.target, self.position)
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right = right / np.linalg.norm(right)
        return np.column_stack([right, np.cross(forward, right), forward])


def focal_px(fovy: float) -> float:
    return (IMAGE_SIZE[1] / 2) / math.tan(math.radians(fovy) / 2)


def add_fixed(spec: mujoco.MjSpec, camera: FixedCamera, base_position) -> None:
    """Put a declared camera into a scene whose robot base stands at `base_position` with the base frame's axes
    along the world's, with a small housing so the other camera sees it."""
    rotation = camera.rotation()
    position = np.add(camera.position, base_position)
    spec.worldbody.add_camera(
        name=camera.name, pos=position.tolist(), xyaxes=[*rotation[:, 0], *(-rotation[:, 1])], fovy=camera.fovy
    )
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    spec.worldbody.add_geom(
        name=f"{camera.name}_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(position - 0.03 * rotation[:, 2]).tolist(),
        quat=quat.tolist(), size=[0.045, 0.015, 0.02], rgba=[0.12, 0.12, 0.13, 1], contype=0, conaffinity=0,
    )  # fmt: skip
