"""fridge: the cameras of the workplace and what the model is told about the robot frame there."""

from ternfield.general import dual_text
from ternfield.general.cameras import FixedCamera

ROOM_CAMERA = FixedCamera(
    name="cam_room",
    mount="fixed under the ceiling to the robot's right, looking across the robot at the cooler's front and the cart",
    position=(-0.13, -1.97, 2.10),
    target=(0.08, 0.29, 0.98),
    fovy=46.0,
)
FIXED = (ROOM_CAMERA,)
CAMERAS = (*dual_text.CAMERAS, ROOM_CAMERA.name)
ROBOT_FRAME = (
    "The robot is parked in front of a display cooler, turned about 45 degrees to its front: the cooler's door is "
    "ahead of the robot and to its left, the cart with the new stock is at the robot's left. More coolers stand in a "
    "row on the hinge side of this one, with their doors shut."
)
