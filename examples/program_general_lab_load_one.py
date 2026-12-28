"""lab_load_one as a program written beforehand (`--mode program`): take one gold-top tube from the arrival rack and
stand it in a holder of the rotor, finding both with the wrist camera.

The scripted reference of the job reads from the simulator where the tube's cap is, how the rack is turned and
where the rotor's holders are. This program measures all three from images: it turns the hand so that the wrist
camera looks straight down, and uses the sizes the workplace text gives (cap 16 mm across, holders on a circle of
55 mm radius and 72 mm deep, tube 107 mm over all) to turn pixels into metres. What it is told beforehand is only
where to look first: roughly over the racks and roughly over the centrifuge, as the fixed cameras show them.
"""

import math

import numpy as np

# The wrist camera, from the text: focal length, principal point, pose in the tool frame.
FOCAL, CENTRE = 342.8, np.array([320.0, 240.0])
CAMERA_AT = np.array([0.0, -0.075, -0.115])
CAMERA_TURN = np.array([[1.0, 0.0, 0.0], [0.0, 0.9397, 0.3420], [0.0, -0.3420, 0.9397]])
# The camera looking straight down: image right is the base's -x, image down its +y.
LOOKING_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
TOOL_DOWN = np.diag([-1.0, 1.0, -1.0])
# Sizes from the text, m.
CAP_ACROSS, TUBE_OVER_ALL, CAP_TO_TUBE_TOP = 0.016, 0.107, 0.0085
PITCH_RADIUS, HOLDER_DEPTH, HOLDERS = 0.055, 0.072, 6
# Where to look first, base frame: over the racks to the right, over the centrifuge's bowl to the left.
OVER_RACKS = (0.58, -0.20, 0.60)
OVER_ROTOR = (0.705, 0.26, 0.52)
CAP_LOOK_M = (0.26, 0.19)  # the cap is looked at from these distances, the last one for its size
CARRY_Z = 0.50
TRAVEL_Z = 0.47  # the TCP's height when the camera is taken from one place to look to another
OPEN_MM, GRIP_N = 28.0, 40.0
DROP = 0.008  # the tube is let go this far above where it will stand


class Failed(RuntimeError):
    pass


def rotation_vector(matrix) -> list[float]:
    angle = math.acos(max(-1.0, min(1.0, (np.trace(matrix) - 1.0) / 2.0)))
    if angle < 1e-9:
        return [0.0, 0.0, 0.0]
    if math.pi - angle < 1e-6:
        k = int(np.argmax(np.diag(matrix)))
        axis = (matrix[:, k] + np.eye(3)[k]) / math.sqrt(2.0 * (1.0 + matrix[k, k]))
        return [float(a) for a in axis * angle]
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    return [float(a) for a in axis / (2.0 * math.sin(angle)) * angle]


def rotation_matrix(vector) -> np.ndarray:
    vector = np.asarray(vector, float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def turned(yaw: float) -> np.ndarray:
    """Tool down, the fingers closing along the direction at `yaw`; of the two such hands the one nearer the start."""
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ TOOL_DOWN


def done(result: dict, what: str) -> dict:
    if result["status"] != "ok":
        raise Failed(f"{what}: {result['status']} {result.get('reason', result.get('error', ''))}")
    return result


def move(robot, position, turn, path="linear", speed=0.5) -> dict:
    position = [float(p) for p in position]
    return done(
        robot.move_pose(position=position, rotation_vector=rotation_vector(turn), path=path, speed=speed), "move"
    )


class View:
    """An image of the wrist camera looking straight down, and where the camera was."""

    def __init__(self, robot, camera_at):
        tool = LOOKING_DOWN @ CAMERA_TURN.T
        goal = np.asarray(camera_at, float) - tool @ CAMERA_AT
        here = np.asarray(robot.get_state()["tcp"]["position"])
        if np.linalg.norm(goal[:2] - here[:2]) > 0.05:  # a longer way is gone high: up, across, down
            way = [[here[0], here[1], TRAVEL_Z], [goal[0], goal[1], TRAVEL_Z]]
            turn = rotation_vector(tool)
            waypoints = [{"position": [float(c) for c in point], "rotation_vector": turn} for point in way]
            done(robot.move_pose(waypoints=waypoints, path="linear", speed=0.5), "move")
        reached = move(robot, goal, tool)["tcp"]
        tool = rotation_matrix(reached["rotation_vector"])
        self.at = np.asarray(reached["position"]) + tool @ CAMERA_AT
        self.turn = tool @ CAMERA_TURN
        self.image = robot.get_image("wrist").astype(np.int32)

    def point(self, pixel, distance: float) -> np.ndarray:
        """The point in the base frame that is seen at `pixel` (u, v) and is `distance` along the view."""
        u, v = (np.asarray(pixel, float) - CENTRE) / FOCAL
        return self.at + self.turn @ np.array([u, v, 1.0]) * distance


def blobs(mask: np.ndarray) -> list[np.ndarray]:
    """The connected groups of a mask's pixels, each as an array of (u, v), largest first."""
    left = {(int(u), int(v)) for v, u in zip(*np.nonzero(mask))}
    groups = []
    while left:
        stack, group = [left.pop()], []
        while stack:
            u, v = stack.pop()
            group.append((u, v))
            for near in ((u + 1, v), (u - 1, v), (u, v + 1), (u, v - 1)):
                if near in left:
                    left.remove(near)
                    stack.append(near)
        groups.append(np.array(group, float))
    return sorted(groups, key=len, reverse=True)


def gold(image: np.ndarray) -> np.ndarray:
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return (red > 120) & (green > 80) & (green < red - 15) & (blue < 90) & (red - blue > 70)


def rack_blue(image: np.ndarray) -> np.ndarray:
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return (blue > 140) & (blue - red > 90) & (green > red + 30)


def thin_and_light(grey: np.ndarray, reach: int = 5, by: int = 6) -> np.ndarray:
    """The pixels that are lighter than most of what lies `reach` pixels around them: lines and rings a few pixels
    wide, such as a holder's rim, whatever the light on the surface they lie on."""
    height, width = grey.shape
    inner = grey[reach:-reach, reach:-reach]
    darker = np.zeros(inner.shape, int)
    for down in (-reach, 0, reach):
        for right in (-reach, 0, reach):
            if down or right:
                around = grey[reach + down : height - reach + down, reach + right : width - reach + right]
                darker += around <= inner - by
    mask = np.zeros(grey.shape, bool)
    mask[reach:-reach, reach:-reach] = (darker >= 5) & (inner > 140)
    return mask


def caps(view: View, least: int) -> list[np.ndarray]:
    return [group.mean(axis=0) for group in blobs(gold(view.image)) if len(group) >= least]


def nearest(pixels: list[np.ndarray], to) -> np.ndarray:
    if not pixels:
        raise Failed("no gold cap in view")
    return min(pixels, key=lambda pixel: float(np.linalg.norm(pixel - to)))


def find_tube(robot) -> tuple[np.ndarray, float]:
    """The middle of a gold cap's top in the base frame, and the direction across the rack's rows."""
    view = View(robot, OVER_RACKS)
    show(view.image.astype(np.uint8), "over the racks")
    v, u = np.nonzero(rack_blue(view.image))
    if len(u) < 500:
        raise Failed("no rack in view")
    spread = np.cov(np.stack([u, v]).astype(float))
    along = np.linalg.eigh(spread)[1][:, 1]  # the rack is longer along its rows; image right is -x, down is +y
    across = math.atan2(along[1], -along[0]) + math.pi / 2
    # Nothing says yet how high the cap is: aim at it for a height in the middle of what a tube in a rack can be,
    # then look again from straight above, where the height no longer matters.
    seen = caps(view, 30)
    cap = view.point(nearest(seen, CENTRE), view.at[2] - 0.20)
    top = 0.20
    for distance in CAP_LOOK_M:
        for _ in range(2):
            view = View(robot, (cap[0], cap[1], top + distance))
            group = min(
                (g for g in blobs(gold(view.image)) if len(g) >= 30),
                key=lambda g: float(np.linalg.norm(g.mean(axis=0) - CENTRE)),
                default=None,
            )
            if group is None:
                raise Failed("lost the gold cap")
            across_px = 2.0 * math.sqrt(len(group) / math.pi)
            away = FOCAL * CAP_ACROSS / across_px
            cap = view.point(group.mean(axis=0), away)
            top = float(cap[2])
            print(f"cap at {np.round(cap, 4)} from {away:.4f} m, {across_px:.1f} pixels across")
    show(view.image.astype(np.uint8), "the cap from above")
    return cap, across


def find_holder(robot) -> tuple[np.ndarray, float]:
    """The middle of a holder's rim in the base frame, and the direction along the rotor's rim there."""
    at = np.array(OVER_ROTOR)
    for _ in range(2):
        view = View(robot, at)
        grey = view.image.sum(axis=2) // 3
        rims = [g for g in blobs(thin_and_light(grey)) if len(g) >= 100]
        rings = [g.mean(axis=0) for g in rims if 15 < np.ptp(g[:, 0]) < 60 and 15 < np.ptp(g[:, 1]) < 60]
        rings = ring_of_six(rings)
        middle = np.mean(rings, axis=0)
        radius = float(np.mean([np.linalg.norm(ring - middle) for ring in rings]))
        away = FOCAL * PITCH_RADIUS / radius
        spindle = view.point(middle, away)
        print(f"spindle at {np.round(spindle, 4)}, rims {away:.4f} m below the camera, circle of {radius:.1f} pixels")
        at = np.array([spindle[0], spindle[1] + 0.04, at[2]])
    show(view.image.astype(np.uint8), "the rotor from above")
    holders = [view.point(ring, away) for ring in rings]
    holder = min(holders, key=lambda h: h[0])  # the one nearest the robot
    return holder, math.atan2(holder[1] - spindle[1], holder[0] - spindle[0]) + math.pi / 2


def ring_of_six(points: list[np.ndarray]) -> list[np.ndarray]:
    """The six of the points that lie evenly on one circle: the holders' rims among whatever else was as bright."""
    best, best_error = None, 4.0
    for first in range(len(points)):
        for second in range(first + 1, len(points)):
            middle = (points[first] + points[second]) / 2  # opposite holders
            radius = np.linalg.norm(points[first] - middle)
            on_circle = [p for p in points if abs(np.linalg.norm(p - middle) - radius) < 0.08 * radius]
            if len(on_circle) != HOLDERS:
                continue
            angles = np.sort([math.atan2(p[1] - middle[1], p[0] - middle[0]) for p in on_circle])
            steps = np.diff(np.append(angles, angles[0] + 2 * math.pi))
            error = float(np.max(np.abs(steps - 2 * math.pi / HOLDERS)) * radius)
            if error < best_error:
                best, best_error = on_circle, error
    if best is None:
        raise Failed(f"no ring of six holders among {len(points)} bright spots")
    return best


def run(robot, instruction):
    cap, across = find_tube(robot)
    holder, along = find_holder(robot)
    grip_at = cap - [0.0, 0.0, CAP_TO_TUBE_TOP]
    hand = turned(across)
    done(robot.set_gripper(OPEN_MM), "open")
    over = np.array([grip_at[0], grip_at[1], CARRY_Z])
    move(robot, over, hand, "joint")
    move(robot, grip_at, hand, speed=0.3)
    if not done(robot.set_gripper(0.0, GRIP_N), "grip")["object_detected"]:
        raise Failed("nothing between the fingers")
    move(robot, over, hand, speed=0.3)
    # The tube stands on the holder's floor, which is the holder's depth below its rim.
    seat = np.array([holder[0], holder[1], holder[2] - HOLDER_DEPTH + TUBE_OVER_ALL - CAP_TO_TUBE_TOP])
    turn = turned(along)
    above = np.array([seat[0], seat[1], CARRY_Z])
    move(robot, above, turn)
    move(robot, seat + [0.0, 0.0, 0.04], turn)
    move(robot, seat + [0.0, 0.0, DROP], turn, speed=0.1)
    done(robot.set_gripper(OPEN_MM), "let go")
    move(robot, above, turn)
    return f"Put the gold-top tube that stood at {np.round(cap[:2], 3)} into the holder at {np.round(holder[:2], 3)}."
