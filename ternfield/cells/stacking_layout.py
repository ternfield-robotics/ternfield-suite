"""Stacking cell: where everything stands in the cell. SI units; the origin is on the floor under the robot's base
axis, x points from the robot across the pallet, z up."""

import math

# Robot: UR10e on a steel pedestal.
PEDESTAL_HEIGHT = 0.70
PEDESTAL_HALF = 0.10
BASE_KEEP_OUT = 0.30  # the TCP may not come closer than this to the base axis

# Pallet: GMA 48 x 40 in, its 48 in side facing the robot.
PALLET_SIZE = (1.016, 1.219)  # x, y
PALLET_HEIGHT = 0.144
PALLET_CENTRE = (0.22 + PALLET_SIZE[0] / 2, 0.0)

# Infeed: roller conveyor along +x, ending at the stop beside the robot.
CONVEYOR_Y = -0.70
CONVEYOR_WIDTH = 0.61
CONVEYOR_TOP = 0.75
CONVEYOR_START_X = -4.2
STOP_X = 0.12  # the face of the end stop; a case rests with its leading end against it
ROLLER_PITCH = 0.075
ROLLER_RADIUS = 0.025
GUIDE_HEIGHT = 0.06
CONVEYOR_SPEED = 0.35  # m/s
CASE_GAP = 0.25  # accumulation gap between queued cases
QUEUE_VISIBLE = 3  # cases on the conveyor at once, the one at the stop included

# Staging table.
TABLE_SIZE = (0.90, 0.60)
TABLE_TOP = 0.75
TABLE_CENTRE = (-0.30, 0.70)

# Reject table (full store pallets only): behind the robot, between the infeed and the staging table.
REJECT_SIZE = (0.85, 0.72)
REJECT_TOP = 0.75
REJECT_CENTRE = (-0.825, 0.02)

# Robot limits (UR10e data sheet).
REACH = 1.30
PAYLOAD_KG = 12.5
GRIPPER_KG = 1.5
JOINT_SPEED = (2.094, 2.094, 3.142, 3.142, 3.142, 3.142)  # rad/s: 120 deg/s base and shoulder, 180 deg/s the rest
JOINT_TORQUE = (330.0, 330.0, 150.0, 56.0, 56.0, 56.0)  # N m
TCP_SPEED = 1.0  # m/s at speed 1.0
TCP_ACCELERATION = 2.0  # m/s^2
YAW_SPEED = math.pi  # rad/s at speed 1.0

# Gripper: foam-pad area vacuum gripper.
PAD_SIZE = (0.30, 0.13)
GRIPPER_HEIGHT = 0.10  # flange to pad face

# Workspace of move_tcp.
Z_MIN = PALLET_HEIGHT + 0.05
Z_MAX = 1.75

HOME_TCP = (0.45, -0.35, 1.25)
# Elbow-up joint angles with the TCP at HOME_TCP, yaw 0.
HOME_ARM = (-0.3509, -1.3278, -1.8594, -1.5253, 1.5708, 1.2199)
