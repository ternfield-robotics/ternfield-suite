"""Simulator wrapper shared by both control interfaces."""

import hashlib

import mujoco
import numpy as np

from ternfield import families
from ternfield.ik import N_ARM, heading_of, yaw_of
from ternfield.perturb import Perturbation
from ternfield.scene import (
    CAMERA_FOVY,
    CARRIER_KP,
    CARRIER_KV,
    SPAWN_GAP,
    TIMESTEP,
    build_model,
    carrier_names,
)
from ternfield.tasks import COLOURS, Block, Scene
from ternfield.tasks_orders import instruction, restock_xy
from ternfield.tasks_stream import CARRIERS, POOL_NAMES

CONTROL_DT = 0.02
SUBSTEPS = round(CONTROL_DT / TIMESTEP)
SETTLE_STEPS = 25

# Top-down pose with the TCP at tasks.HOME_TCP, yaw 0.
HOME_ARM = np.array([0.0, 1.6283, 1.2826, -1.2251, 0.0, 0.0])
MAX_OPENING = 0.075
MAX_JOINT_SPEED = 2.5  # rad/s, limit on how fast joint targets may move
MAX_OPENING_SPEED = 0.15  # m/s
# Cubes that are not on the bench are held here, below the floor, without collisions.
PARK_ORIGIN = (-1.0, 0.0, -0.5)
PARK_PITCH = 0.1


class Sim:
    def __init__(self, scene: Scene, perturbation: Perturbation = Perturbation()):
        self.scene = scene
        self.cell = families.cell_of(scene.family)  # a family's own robot cell; None for the desk arm
        self.model = build_model(scene, perturbation)
        self.data = mujoco.MjData(self.model)
        self.tcp_site = self.model.site("pinch_site" if self.cell is None else self.cell.tcp_site).id
        # Keyed by cube name. In belt_stream a cube has a body only while it is in the world, and a body
        # without a cube goes by its own name.
        self._block_body: dict[str, int] = {}
        self._block_qadr: dict[str, int] = {}
        self._block_vadr: dict[str, int] = {}
        bodies = POOL_NAMES if scene.stream is not None else tuple(b.name for b in scene.blocks)
        for name in bodies:
            self._bind(name, name)
        self._park_slot = {name: index for index, name in enumerate(bodies)}
        self._finger_side = self._finger_bodies() if self.cell is None else {}
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._hash = hashlib.sha256()
        self.steps = 0
        self.on_step = None  # optional callback(sim) after every control step, e.g. to capture video

        self.orders_shipped = 0
        self._parked: dict[str, np.ndarray] = {}
        for order in scene.orders:
            for name in order.restock:
                self._park(name)
        self.arrived = 0  # belt_stream: cubes that have entered so far
        self._spares = list(POOL_NAMES) if scene.stream is not None else []
        for name in self._spares:
            self._park(name)

        home = HOME_ARM if self.cell is None else np.array(self.cell.home_arm)
        # Where the driven joints are in ctrl, qpos and qvel: the first six, or the cell's named drives.
        drives = [] if self.cell is None else [self.model.actuator(name) for name in self.cell.drives]
        self._ctrl = np.array([drive.id for drive in drives]) if drives else np.arange(N_ARM)
        joints = [self.model.joint(drive.trnid[0]) for drive in drives]
        self._qadr = np.array([joint.qposadr[0] for joint in joints]) if drives else np.arange(N_ARM)
        self._vadr = np.array([joint.dofadr[0] for joint in joints]) if drives else np.arange(N_ARM)
        self.data.qpos[self._qadr] = home
        self.data.ctrl[self._ctrl] = home
        mujoco.mj_forward(self.model, self.data)
        # Joint targets, and for the desk arm the gripper opening.
        self.target = np.concatenate([home, [0.0]]) if self.cell is None else home.copy()
        for _ in range(SETTLE_STEPS if self.cell is None else self.cell.settle_steps):
            mujoco.mj_step(self.model, self.data, SUBSTEPS)
        self.data.time = 0.0
        if scene.belt is not None:
            self._start_carriers()
        if scene.stream is not None:
            self._admit()
        # A registered family (ternfield/families) keeps what it tracks during the episode in `state`.
        self.family = families.get(scene.family)
        self.state = self.family.start(self) if self.family is not None and self.family.start is not None else None

    def _bind(self, name: str, body: str) -> None:
        """From now on the cube `name` is the model body `body`."""
        joint = self.model.joint(f"{body}_joint")
        self._block_body[name] = self.model.body(body).id
        self._block_qadr[name] = joint.qposadr[0]
        self._block_vadr[name] = joint.dofadr[0]

    def _unbind(self, name: str) -> None:
        for addresses in (self._block_body, self._block_qadr, self._block_vadr):
            del addresses[name]

    def _start_carriers(self) -> None:
        """Set the carriers and everything resting on them moving at the belt speed from time zero."""
        velocity = self.scene.belt.direction * self.scene.belt.speed
        count = 1 if self.scene.stream is None else CARRIERS
        names = [carrier_names(index) for index in range(count)]
        self._carrier_joints = [self.model.joint(joint) for joint, _ in names]
        self._carrier_ctrls = [self.model.actuator(drive).id for _, drive in names]
        for index, joint in enumerate(self._carrier_joints):
            self.data.qvel[joint.dofadr[0]] = velocity
            if self.scene.stream is not None:
                self.data.qpos[joint.qposadr[0]] = velocity * self._carrier_clock(index, 0)
        for block in self.present_blocks():
            self.data.qvel[self._block_vadr[block.name] + 1] = velocity

    def _carrier_clock(self, index: int, substep: int) -> float:
        """Seconds a carrier has travelled from its start once `substep` substeps of this control step are done.

        In belt_stream the carriers go round one spacing apart, so this is counted in whole substeps
        and runs from above zero to the time of a full round."""
        if self.scene.stream is None:
            return self.data.time + TIMESTEP * substep
        spacing = round(self.scene.stream.spacing_s / TIMESTEP)
        ticks = self.steps * SUBSTEPS + substep - index * spacing
        return ((ticks - 1) % (CARRIERS * spacing) + 1) * TIMESTEP

    def _step_with_carrier(self) -> None:
        """Substeps with every carrier's drive following its reference position and velocity."""
        velocity = self.scene.belt.direction * self.scene.belt.speed
        for _ in range(SUBSTEPS):
            for index, ctrl in enumerate(self._carrier_ctrls):
                reference = velocity * self._carrier_clock(index, 1)
                self.data.ctrl[ctrl] = reference + velocity * CARRIER_KV / CARRIER_KP
            mujoco.mj_step(self.model, self.data)

    def _admit(self) -> None:
        """belt_stream: once per spacing the carrier whose turn it is goes back to the start of the lane,
        with the next cube on it while there are cubes left."""
        slot, into_spacing = divmod(self.steps, round(self.scene.stream.spacing_s / CONTROL_DT))
        if into_spacing:
            return
        joint = self._carrier_joints[slot % CARRIERS]
        self.data.qpos[joint.qposadr[0]] = 0.0
        self.data.qvel[joint.dofadr[0]] = self.scene.belt.direction * self.scene.belt.speed
        if slot < len(self.scene.blocks):
            self._enter(self.scene.blocks[slot])
        mujoco.mj_forward(self.model, self.data)

    def _enter(self, block: Block) -> None:
        """Put the next cube of the stream on the carrier at the start of the lane, moving with it."""
        if not self._spares:
            self.take_away(self.present_blocks()[0].name)  # the one that arrived first is no longer on the belt
        body = self._spares.pop(0)
        del self._parked[body]
        self._unbind(body)
        self._bind(block.name, body)
        belt = self.scene.belt
        self._place(block, (*block.xy, belt.top_z + block.size[2] / 2 + SPAWN_GAP))
        self.data.qvel[self._block_vadr[block.name] + 1] = belt.direction * belt.speed
        self.model.geom_rgba[self._geom(block.name), :3] = COLOURS[block.colour]
        self.arrived += 1

    def take_away(self, name: str) -> None:
        """belt_stream: take a cube out of the world for good; its body is then free for a later cube."""
        body = self.model.body(self._block_body[name]).name
        self._unbind(name)
        self._bind(body, body)
        self._park(body)
        self._spares.append(body)
        mujoco.mj_forward(self.model, self.data)

    def _park(self, name: str) -> None:
        """Take a cube out of the world."""
        index = self._park_slot[name]
        self._parked[name] = np.add(PARK_ORIGIN, (0.0, PARK_PITCH * index, 0.0))
        self._set_collisions(name, 0)
        self._pin(name)

    def _pin(self, name: str) -> None:
        self.data.qpos[self._block_qadr[name] :][:3] = self._parked[name]
        self.data.qvel[self._block_vadr[name] :][:6] = 0.0

    def _geom(self, name: str) -> int:
        return self.model.body_geomadr[self._block_body[name]]

    def _set_collisions(self, name: str, bit: int) -> None:
        geom = self._geom(name)
        self.model.geom_contype[geom] = bit
        self.model.geom_conaffinity[geom] = bit

    def _put_on_bench(self, block: Block) -> None:
        """Bring a parked cube into the world, at rest just above the table."""
        occupied = [self.block_pos(other.name)[:2] for other in self.present_blocks()] + [self.tcp_pos()[:2]]
        x, y = restock_xy(block, self.scene.grid, occupied)
        del self._parked[block.name]
        self._place(block, (x, y, block.size[2] / 2 + SPAWN_GAP))

    def _place(self, block: Block, xyz) -> None:
        adr = self._block_qadr[block.name]
        self.data.qpos[adr : adr + 3] = xyz
        self.data.qpos[adr + 3 : adr + 7] = (np.cos(block.yaw / 2), 0.0, 0.0, np.sin(block.yaw / 2))
        self.data.qvel[self._block_vadr[block.name] :][:6] = 0.0
        self._set_collisions(block.name, 1)

    def present_blocks(self) -> list[Block]:
        """The cubes that are in the world now, in scene order; all of them except in orders_N and belt_stream_N."""
        return [b for b in self.scene.blocks if b.name in self._block_body and b.name not in self._parked]

    def ship_order(self) -> None:
        """orders_N: take the cubes of the open order away and put the new cubes on the bench."""
        order = self.scene.orders[self.orders_shipped]
        for name in order.items:
            self._park(name)
        for name in order.restock:
            self._put_on_bench(self.scene.block(name))
        self.orders_shipped += 1
        mujoco.mj_forward(self.model, self.data)

    @property
    def instruction(self) -> str:
        """The instruction as it reads now; only orders_N changes it during an episode."""
        scene = self.scene
        return instruction(scene, self.orders_shipped) if scene.orders else scene.instruction

    def _finger_bodies(self) -> dict[int, str]:
        """Map every gripper body id to 'left', 'right' or 'palm'."""
        sides = {self.model.body("link_6").id: "palm"}
        for body in range(self.model.nbody):
            parent = self.model.body_parentid[body]
            name = self.model.body(body).name
            if name == "link_left_finger":
                sides[body] = "left"
            elif name == "link_right_finger":
                sides[body] = "right"
            elif parent in sides and sides[parent] != "palm":
                sides[body] = sides[parent]
        return sides

    def step(self, action: np.ndarray) -> None:
        """Advance one control period toward `action` = 6 joint targets (rad) + gripper opening (m); a family's
        own cell takes the targets of its drives only (the 6 joints, or those the cell names)."""
        low, high = self.model.actuator_ctrlrange[self._ctrl].T
        max_delta = np.full(N_ARM, MAX_JOINT_SPEED) if self.cell is None else np.array(self.cell.max_joint_speed)
        if self.cell is None:
            low, high = np.append(low, 0.0), np.append(high, MAX_OPENING)
            max_delta = np.append(max_delta, MAX_OPENING_SPEED)
        max_delta = max_delta * CONTROL_DT
        wanted = np.clip(np.asarray(action, dtype=np.float64), low, high)
        self.target = self.target + np.clip(wanted - self.target, -max_delta, max_delta)
        self.data.ctrl[self._ctrl] = self.target[: len(self._ctrl)]
        if self.cell is None:
            self.data.ctrl[N_ARM] = self.target[N_ARM] / 2
        if self.scene.belt is None:
            mujoco.mj_step(self.model, self.data, SUBSTEPS)
        else:
            self._step_with_carrier()
        for name in self._parked:
            self._pin(name)
        self.steps += 1
        if self.scene.stream is not None:
            self._admit()
        noted = self.family.on_step(self) if self.family is not None and self.family.on_step is not None else None
        self._hash.update(self.data.qpos.tobytes())
        if noted:
            self._hash.update(noted)
        if self.on_step is not None:
            self.on_step(self)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def trajectory_hash(self) -> str:
        return self._hash.hexdigest()

    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self._qadr].copy()

    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self._vadr].copy()

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def tcp_rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.tcp_site].reshape(3, 3).copy()

    def tcp_quat(self) -> np.ndarray:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.tcp_site])
        return quat

    def tcp_yaw(self) -> float:
        return yaw_of(self.tcp_rotation())

    def tcp_heading(self) -> float:
        return heading_of(self.tcp_rotation())

    def gripper_opening(self) -> float:
        return float(2 * self.data.qpos[N_ARM])

    def gripper_speed(self) -> float:
        return float(abs(2 * self.data.qvel[N_ARM]))

    def block_pos(self, name: str) -> np.ndarray:
        adr = self._block_qadr[name]
        return self.data.qpos[adr : adr + 3].copy()

    def block_quat(self, name: str) -> np.ndarray:
        adr = self._block_qadr[name]
        return self.data.qpos[adr + 3 : adr + 7].copy()

    def block_yaw(self, name: str) -> float:
        w, x, y, z = self.block_quat(name)
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def block_velocity(self, name: str) -> np.ndarray:
        adr = self._block_vadr[name]
        return self.data.qvel[adr : adr + 3].copy()

    def block_speed(self, name: str) -> float:
        adr = self._block_vadr[name]
        return float(np.linalg.norm(self.data.qvel[adr : adr + 3]))

    def gripper_contacts(self, name: str) -> set[str]:
        """Which gripper parts ('left', 'right', 'palm') touch the named block."""
        block = self._block_body[name]
        parts = set()
        for contact in self.data.contact[: self.data.ncon]:
            b1 = self.model.geom_bodyid[contact.geom1]
            b2 = self.model.geom_bodyid[contact.geom2]
            other = b2 if b1 == block else b1 if b2 == block else None
            if other in self._finger_side:
                parts.add(self._finger_side[other])
        return parts

    def blocks_touch(self, a: str, b: str) -> bool:
        pair = {self._block_body[a], self._block_body[b]}
        return any(
            {self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]} == pair
            for c in self.data.contact[: self.data.ncon]
        )

    def held_block(self) -> str | None:
        for name in self._block_body:
            if {"left", "right"} <= self.gripper_contacts(name):
                return name
        return None

    def render(self, camera: str, width: int, height: int) -> np.ndarray:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        renderer = self._renderers[key]
        renderer.update_scene(self.data, "overhead_actual" if camera == "overhead" else camera)
        return renderer.render()

    def camera_intrinsics(self, camera: str, width: int, height: int) -> dict:
        fovy = CAMERA_FOVY[camera] if self.cell is None else float(self.model.camera(camera).fovy[0])
        focal = (height / 2) / np.tan(np.radians(fovy) / 2)
        return {"width": width, "height": height, "fx": focal, "fy": focal, "cx": width / 2, "cy": height / 2}

    def camera_extrinsics(self, camera: str) -> dict:
        """Camera pose in the table frame. Columns of `rotation` are the camera's
        right, up and backward axes (the camera looks along its -z axis)."""
        cam = self.model.camera(camera).id
        return {
            "position": self.data.cam_xpos[cam].tolist(),
            "rotation": self.data.cam_xmat[cam].reshape(3, 3).tolist(),
        }

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
