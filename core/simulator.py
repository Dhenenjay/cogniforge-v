"""PyBullet simulator utilities."""

from __future__ import annotations

import base64
import json
import math
import os
import random
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image

from .vision import ask_gpt_for_offset, apply_micro_nudge, pixel_to_world

DEFAULT_INTRINSICS = np.array(
    [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]], dtype=np.float32
)
DEFAULT_FX = float(DEFAULT_INTRINSICS[0, 0])
DEFAULT_FY = float(DEFAULT_INTRINSICS[1, 1])
DEFAULT_CX = float(DEFAULT_INTRINSICS[0, 2])
DEFAULT_CY = float(DEFAULT_INTRINSICS[1, 2])

WRIST_CAMERA_WIDTH = 256
WRIST_CAMERA_HEIGHT = 256
WRIST_CAMERA_FOV = 60.0
WRIST_CAMERA_NEAR = 0.01
WRIST_CAMERA_FAR = 5.0
WRIST_CAMERA_OFFSET = (0.05, 0.0, 0.0)
WRIST_TARGET_OFFSET = (0.2, 0.0, 0.0)
DEFAULT_GUIDANCE_INSTRUCTION = (
    "Given this wrist camera frame, return JSON with " "dx_px and dy_px to center the grasp target."
)
_GUIDANCE_EPS = 1e-6


@dataclass(slots=True)
class SimulationAssets:
    """Identifiers for common assets placed into the scene."""

    plane_id: int
    robot_id: int


class RobotSimulator:
    """Manage a minimal PyBullet scene with a fixed-base manipulator."""

    def __init__(self, robot: str = "kuka", gui: Optional[bool] = None, seed: int = 0) -> None:
        self.robot = robot.lower()
        self._requested_robot = self.robot
        if self.robot not in {"kuka", "panda"}:
            raise ValueError("robot must be 'kuka' or 'panda'")

        self.gui = bool(os.getenv("DISPLAY")) if gui is None else gui
        random.seed(seed)
        np.random.seed(seed)
        self.connection_id = p.connect(p.GUI if self.gui else p.DIRECT)
        p.setPhysicsEngineParameter(
            fixedTimeStep=1.0 / 240.0,
            numSolverIterations=50,
            physicsClientId=self.connection_id,
        )
        if self.connection_id < 0:
            raise RuntimeError("Failed to connect to PyBullet")

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self._assets: Optional[SimulationAssets] = None
        self._tool_link_index: Optional[int] = None
        self._gripper_joint_indices: Optional[Sequence[int]] = None
        self._controllable_joint_indices: Optional[Sequence[int]] = None
        self._vision_responder: Optional[Callable[[str], str]] = None
        self._vision_instruction: str = DEFAULT_GUIDANCE_INSTRUCTION
        self._vision_nudge_limit: float = 0.03
        self._vision_steps_per_segment: int = 25
        self._vision_action_repeat: int = 2
        self._last_guidance_result: Optional[dict[str, Any]] = None
        self.setup()

    def __enter__(self) -> "RobotSimulator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def setup(self) -> SimulationAssets:
        """(Re)initialize the world and return the IDs of key bodies."""

        p.resetSimulation(physicsClientId=self.connection_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.connection_id)

        plane_id = p.loadURDF("plane.urdf", physicsClientId=self.connection_id)
        robot_id, robot_name, controllable = self._load_robot_model()
        self.robot = robot_name
        self._assets = SimulationAssets(plane_id=plane_id, robot_id=robot_id)
        self._controllable_joint_indices = tuple(controllable)
        self._tool_link_index = self._detect_tool_link_index(robot_id)
        self._gripper_joint_indices = self._detect_gripper_joint_indices(robot_id)
        return self._assets

    def configure_grasp_guidance(
        self,
        *,
        responder: Optional[Callable[[str], str]] = None,
        instruction: Optional[str] = None,
        nudge_limit: Optional[float] = None,
        steps_per_segment: Optional[int] = None,
        action_repeat: Optional[int] = None,
    ) -> None:
        """Configure wrist-guided vision parameters for grasping."""

        if responder is not None:
            self._vision_responder = responder
        if instruction is not None:
            self._vision_instruction = instruction
        if nudge_limit is not None:
            limit_val = float(nudge_limit)
            if limit_val <= 0:
                raise ValueError("nudge_limit must be positive")
            self._vision_nudge_limit = limit_val
        if steps_per_segment is not None:
            steps_val = int(steps_per_segment)
            if steps_val <= 0:
                raise ValueError("steps_per_segment must be positive")
            self._vision_steps_per_segment = steps_val
        if action_repeat is not None:
            repeat_val = int(action_repeat)
            if repeat_val <= 0:
                raise ValueError("action_repeat must be positive")
            self._vision_action_repeat = repeat_val

    @property
    def last_guidance_result(self) -> Optional[dict[str, Any]]:
        """Return metadata from the most recent vision-guided adjustment."""

        return self._last_guidance_result

    def _load_robot_model(self) -> Tuple[int, str, Sequence[int]]:
        """Load the requested robot, falling back to Panda if needed."""

        mapping = {
            "kuka": ("kuka_iiwa/model.urdf", 7),
            "panda": ("franka_panda/panda.urdf", None),
        }
        requested = self._requested_robot
        if requested not in mapping:
            raise ValueError(f"Unsupported robot '{requested}'")

        options = [requested]
        if requested == "kuka":
            options.append("panda")

        data_path = pybullet_data.getDataPath()
        for name in options:
            rel_path, expected_dofs = mapping[name]
            full_path = os.path.join(data_path, rel_path)
            if not os.path.exists(full_path):
                continue
            robot_id = p.loadURDF(
                rel_path,
                useFixedBase=True,
                physicsClientId=self.connection_id,
            )
            controllable = self._detect_controllable_joint_indices(robot_id)
            dof = len(controllable)
            if expected_dofs is not None and dof != expected_dofs:
                p.removeBody(robot_id, physicsClientId=self.connection_id)
                continue
            if name != requested:
                print(f"[RobotSimulator] Falling back to '{name}' robot model")
            return robot_id, name, tuple(controllable)

        raise RuntimeError(
            f"Unable to load requested robot '{requested}'. Ensure URDF assets are available."
        )

    @property
    def assets(self) -> SimulationAssets:
        """Return the most recently created assets, ensuring setup ran."""

        if self._assets is None:
            raise RuntimeError("Simulator not set up; call setup() first")
        return self._assets

    def close(self) -> None:
        """Disconnect from the physics server and clear cached IDs."""

        if self.connection_id >= 0 and p.isConnected(self.connection_id):
            p.disconnect(self.connection_id)
        self.connection_id = -1
        self._assets = None
        self._tool_link_index = None
        self._gripper_joint_indices = None
        self._controllable_joint_indices = None

    def tool_link_index(self) -> int:
        """Return the kinematic link index for the robot tool / gripper."""

        if self._tool_link_index is None:
            raise RuntimeError("Tool link index unavailable; call setup() first")
        return self._tool_link_index

    def ee_pose(
        self,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
        """Return the end-effector pose (position, orientation)."""

        link_index = self.tool_link_index()
        state = p.getLinkState(self.assets.robot_id, link_index, physicsClientId=self.connection_id)
        return state[0], state[1]

    def get_ids(self) -> Tuple[int, int]:
        """Return the tuple of (plane_id, robot_id) for convenience."""

        assets = self.assets
        return assets.plane_id, assets.robot_id

    def _detect_tool_link_index(self, robot_id: int) -> int:
        """Locate the manipulator tool link for IK and pose queries."""

        candidates = {
            "kuka": ("lbr_iiwa_link_7", "lbr_iiwa_link_ee"),
            "panda": ("panda_hand", "panda_grasptarget", "panda_link7"),
        }
        desired = candidates[self.robot]
        num_joints = p.getNumJoints(robot_id, physicsClientId=self.connection_id)
        for joint_index in range(num_joints):
            info = p.getJointInfo(robot_id, joint_index, physicsClientId=self.connection_id)
            link_name = info[12].decode("utf-8")
            if link_name in desired:
                return joint_index
        raise RuntimeError(f"Tool link not found for {self.robot}")

    def _detect_controllable_joint_indices(self, robot_id: int) -> Sequence[int]:
        """Return indices for all non-fixed joints."""

        indices = []
        num_joints = p.getNumJoints(robot_id, physicsClientId=self.connection_id)
        for joint_index in range(num_joints):
            info = p.getJointInfo(robot_id, joint_index, physicsClientId=self.connection_id)
            if info[2] != p.JOINT_FIXED:
                indices.append(joint_index)
        return indices

    def _detect_gripper_joint_indices(self, robot_id: int) -> Sequence[int]:
        """Find controllable gripper joints if the robot provides a gripper."""

        candidates = {
            "kuka": (),
            "panda": ("panda_finger_joint1", "panda_finger_joint2"),
        }
        desired = candidates[self.robot]
        if not desired:
            return []
        matches = []
        num_joints = p.getNumJoints(robot_id, physicsClientId=self.connection_id)
        for joint_index in range(num_joints):
            info = p.getJointInfo(robot_id, joint_index, physicsClientId=self.connection_id)
            joint_name = info[1].decode("utf-8")
            if joint_name in desired:
                matches.append(joint_index)
        if len(matches) != len(desired):
            raise RuntimeError(f"Gripper joints not found for {self.robot}")
        return matches

    def reset_robot(self, q_default: Sequence[float]) -> None:
        """Reset the robot joints to the provided configuration."""

        robot_id = self.assets.robot_id
        controllable = self._controllable_joint_indices
        if controllable is None:
            raise RuntimeError("Controllable joints not initialized")
        if len(q_default) != len(controllable):
            raise ValueError("q_default must match the number of controllable joints")
        for value, joint_index in zip(q_default, controllable):
            p.resetJointState(
                robot_id, joint_index, targetValue=value, physicsClientId=self.connection_id
            )

    def open_gripper(self, target: float = 0.04) -> None:
        """Command the gripper to an open configuration."""

        self._set_gripper_target(target)

    def close_gripper(
        self,
        target: float = 0.0,
        *,
        vision_responder: Optional[Callable[[str], str]] = None,
        vision_instruction: Optional[str] = None,
        guidance: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Command the gripper to a closed configuration with optional vision guidance."""

        guidance_result: Optional[dict[str, Any]] = None
        if guidance:
            responder = vision_responder or self._vision_responder
            if responder is not None:
                instruction = vision_instruction or self._vision_instruction
                guidance_result = self._vision_guided_micro_nudge(
                    responder=responder,
                    instruction=instruction,
                    nudge_limit=self._vision_nudge_limit,
                    steps_per_segment=self._vision_steps_per_segment,
                    action_repeat=self._vision_action_repeat,
                )
        self._set_gripper_target(target)
        self._last_guidance_result = guidance_result
        return guidance_result

    def _vision_guided_micro_nudge(
        self,
        *,
        responder: Callable[[str], str],
        instruction: str,
        nudge_limit: float,
        steps_per_segment: int,
        action_repeat: int,
        width: int = WRIST_CAMERA_WIDTH,
        height: int = WRIST_CAMERA_HEIGHT,
        fov: float = WRIST_CAMERA_FOV,
        near: float = WRIST_CAMERA_NEAR,
        far: float = WRIST_CAMERA_FAR,
        camera_offset: Sequence[float] = WRIST_CAMERA_OFFSET,
        target_offset: Sequence[float] = WRIST_TARGET_OFFSET,
    ) -> dict[str, Any]:
        """Render the wrist camera, query GPT, and apply a micro-nudge before grasping."""

        (
            intrinsics,
            view_matrix,
            projection_matrix,
            tool_pos,
            tool_quat,
            rot_mat,
        ) = self._compute_wrist_camera_setup(
            width=width,
            height=height,
            fov=fov,
            near=near,
            far=far,
            camera_offset=camera_offset,
            target_offset=target_offset,
        )
        rgb, depth = self.render_camera(
            view_matrix,
            projection_matrix,
            width=width,
            height=height,
            near=near,
            far=far,
        )
        base64_image = self._encode_rgb_to_base64(rgb)
        offsets = ask_gpt_for_offset(base64_image, instruction, responder=responder)
        depth_value = self.estimate_depth_at_center(depth)
        fx = float(intrinsics[0, 0])
        fy = float(intrinsics[1, 1])
        dx_m, dy_m = pixel_to_world(offsets["dx_px"], offsets["dy_px"], depth_value, fx, fy)
        nudge_dx, nudge_dy = apply_micro_nudge(dx_m, dy_m, limit=nudge_limit)
        guidance_applied = False
        if math.hypot(nudge_dx, nudge_dy) > _GUIDANCE_EPS:
            local_offset = np.array([-nudge_dx, -nudge_dy, 0.0], dtype=np.float32)
            world_offset = rot_mat.dot(local_offset)
            target_pos = (tool_pos + world_offset).tolist()
            self.move_through_waypoints(
                [(target_pos, tool_quat)],
                steps_per_segment=steps_per_segment,
                action_repeat=action_repeat,
            )
            guidance_applied = True
        result = {
            "offset_px": (float(offsets["dx_px"]), float(offsets["dy_px"])),
            "nudge_m": (float(nudge_dx), float(nudge_dy)),
            "depth_m": float(depth_value),
            "guidance_applied": guidance_applied,
        }
        print(json.dumps(result))
        return result

    def _set_gripper_target(self, target: float) -> None:
        """Apply a target opening for each detected gripper joint."""

        if not self._gripper_joint_indices:
            raise RuntimeError("Current robot does not expose controllable gripper joints")
        robot_id = self.assets.robot_id
        for joint_index in self._gripper_joint_indices:
            p.resetJointState(
                robot_id, joint_index, targetValue=target, physicsClientId=self.connection_id
            )
            p.setJointMotorControl2(
                robot_id,
                joint_index,
                p.POSITION_CONTROL,
                targetPosition=target,
                force=20.0,
                physicsClientId=self.connection_id,
            )

    def calculate_ik(
        self, target_pos: Sequence[float], target_orn: Optional[Sequence[float]] = None
    ) -> List[float]:
        """Return joint targets from inverse kinematics for the tool link."""

        if len(target_pos) != 3:
            raise ValueError("target_pos must be a 3-element sequence")
        if target_orn is None:
            _, target_orn = self.ee_pose()
        elif len(target_orn) != 4:
            raise ValueError("target_orn must be a 4-element sequence")
        controllable = self._controllable_joint_indices
        if controllable is None:
            raise RuntimeError("Controllable joints not initialized")
        joint_indices = list(controllable)
        solution = list(
            p.calculateInverseKinematics(
                self.assets.robot_id,
                self.tool_link_index(),
                target_pos,
                targetOrientation=target_orn,
                physicsClientId=self.connection_id,
            )
        )
        results: List[float] = []
        for index in joint_indices:
            if index < len(solution):
                results.append(solution[index])
            else:
                results.append(0.0)
        return results

    def move_through_waypoints(
        self,
        waypoints: Sequence[Union[Sequence[float], Tuple[Sequence[float], Sequence[float]]]],
        steps_per_segment: int = 60,
        action_repeat: int = 4,
    ) -> List[float]:
        """Track a sequence of Cartesian waypoints using IK and position control."""

        if steps_per_segment <= 0:
            raise ValueError("steps_per_segment must be positive")
        if action_repeat <= 0:
            raise ValueError("action_repeat must be positive")
        if not waypoints:
            raise ValueError("waypoints must not be empty")

        controllable = self._controllable_joint_indices
        if controllable is None:
            raise RuntimeError("Controllable joints not initialized")
        joint_indices = list(controllable)
        robot_id = self.assets.robot_id

        def _normalize_waypoint(
            entry: Union[Sequence[float], Tuple[Sequence[float], Sequence[float]]],
        ):
            if isinstance(entry, Sequence) and not isinstance(entry[0], Sequence):
                pos = list(entry)
                if len(pos) != 3:
                    raise ValueError("Position waypoints must be length 3")
                return pos, None
            if len(entry) != 2:
                raise ValueError("Waypoints must be [x,y,z] or (pos, orn)")
            pos, orn = entry
            pos = list(pos)
            if len(pos) != 3:
                raise ValueError("Waypoint position must be length 3")
            if orn is not None:
                orn = list(orn)
                if len(orn) != 4:
                    raise ValueError("Waypoint orientation must be length 4")
            return pos, orn

        current = [
            p.getJointState(robot_id, joint, physicsClientId=self.connection_id)[0]
            for joint in joint_indices
        ]

        for waypoint in waypoints:
            pos, orn = _normalize_waypoint(waypoint)
            target = self.calculate_ik(pos, orn)
            for step in range(1, steps_per_segment + 1):
                blend = step / steps_per_segment
                blended = [
                    (1.0 - blend) * start + blend * goal for start, goal in zip(current, target)
                ]
                p.setJointMotorControlArray(
                    robot_id,
                    joint_indices,
                    p.POSITION_CONTROL,
                    targetPositions=blended,
                    forces=[150.0] * len(joint_indices),
                    physicsClientId=self.connection_id,
                )
                for _ in range(action_repeat):
                    p.stepSimulation(physicsClientId=self.connection_id)
            current = target

        return current

    def create_fixed_camera(
        self,
        look_from: Sequence[float] = (0.6, 0.0, 1.2),
        look_at: Sequence[float] = (0.6, 0.0, 0.0),
        up: Sequence[float] = (0.0, 1.0, 0.0),
        width: int = 640,
        height: int = 480,
        fov: float = 60.0,
        near: float = 0.01,
        far: float = 5.0,
    ) -> Tuple[np.ndarray, Sequence[float], Sequence[float]]:
        """Create a static camera above the workspace and return parameters."""

        if len(look_from) != 3 or len(look_at) != 3 or len(up) != 3:
            raise ValueError("Camera vectors must be 3D sequences")
        aspect = width / float(height)
        view_matrix = p.computeViewMatrix(look_from, look_at, up)
        projection_matrix = p.computeProjectionMatrixFOV(fov, aspect, near, far)
        f_y = 0.5 * height / math.tan(math.radians(fov) / 2.0)
        f_x = f_y
        c_x = width / 2.0
        c_y = height / 2.0
        intrinsics = np.array([[f_x, 0.0, c_x], [0.0, f_y, c_y], [0.0, 0.0, 1.0]], dtype=np.float32)
        return intrinsics, view_matrix, projection_matrix

    def render_camera(
        self,
        view_matrix: Sequence[float],
        projection_matrix: Sequence[float],
        width: int = 256,
        height: int = 256,
        near: float = 0.01,
        far: float = 5.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Render the scene from a provided camera and return RGB and depth."""

        if len(view_matrix) != 16 or len(projection_matrix) != 16:
            raise ValueError("View and projection matrices must each contain 16 elements")
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        _, _, rgba, depth_buffer, _ = p.getCameraImage(
            width,
            height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL if self.gui else p.ER_TINY_RENDERER,
            flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            physicsClientId=self.connection_id,
        )
        rgb = np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)
        depth_buffer = np.reshape(depth_buffer, (height, width))
        depth = far * near / (far - (far - near) * depth_buffer)
        return rgb, depth

    def _compute_wrist_camera_setup(
        self,
        *,
        width: int,
        height: int,
        fov: float,
        near: float,
        far: float,
        camera_offset: Sequence[float],
        target_offset: Sequence[float],
    ) -> Tuple[
        np.ndarray,
        Sequence[float],
        Sequence[float],
        np.ndarray,
        Tuple[float, float, float, float],
        np.ndarray,
    ]:
        """Prepare wrist camera parameters relative to the tool link."""

        if len(camera_offset) != 3 or len(target_offset) != 3:
            raise ValueError("Offsets must be 3-element sequences")
        if self._tool_link_index is None:
            raise RuntimeError("Tool link index unavailable; call setup() first")

        robot_id = self.assets.robot_id
        link_state = p.getLinkState(
            robot_id,
            self._tool_link_index,
            computeForwardKinematics=True,
            physicsClientId=self.connection_id,
        )
        tool_pos = np.array(link_state[4])
        tool_quat = tuple(link_state[5])
        rot_mat = np.array(p.getMatrixFromQuaternion(tool_quat)).reshape(3, 3)
        cam_eye = tool_pos + rot_mat.dot(np.asarray(camera_offset, dtype=np.float32))
        cam_target = tool_pos + rot_mat.dot(np.asarray(target_offset, dtype=np.float32))
        cam_up = rot_mat.dot(np.array([0.0, 0.0, 1.0], dtype=np.float32))

        intrinsics, view_matrix, projection_matrix = self.create_fixed_camera(
            look_from=cam_eye.tolist(),
            look_at=cam_target.tolist(),
            up=cam_up.tolist(),
            width=width,
            height=height,
            fov=fov,
            near=near,
            far=far,
        )
        return intrinsics, view_matrix, projection_matrix, tool_pos, tool_quat, rot_mat

    def render_wrist_cam(
        self,
        width: int = WRIST_CAMERA_WIDTH,
        height: int = WRIST_CAMERA_HEIGHT,
        fov: float = WRIST_CAMERA_FOV,
        near: float = WRIST_CAMERA_NEAR,
        far: float = WRIST_CAMERA_FAR,
        camera_offset: Sequence[float] = WRIST_CAMERA_OFFSET,
        target_offset: Sequence[float] = WRIST_TARGET_OFFSET,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Render from a wrist-mounted camera aligned with the tool link."""

        (
            _intrinsics,
            view_matrix,
            projection_matrix,
            _tool_pos,
            _tool_quat,
            _rot_mat,
        ) = self._compute_wrist_camera_setup(
            width=width,
            height=height,
            fov=fov,
            near=near,
            far=far,
            camera_offset=camera_offset,
            target_offset=target_offset,
        )
        rgb, depth = self.render_camera(
            view_matrix,
            projection_matrix,
            width=width,
            height=height,
            near=near,
            far=far,
        )
        return rgb, depth

    def estimate_depth_at_center(self, depth_map: np.ndarray) -> float:
        """Return the depth value at the centre pixel of a depth map."""

        if depth_map.ndim != 2:
            raise ValueError("depth_map must be a 2D array")
        height, width = depth_map.shape
        if height == 0 or width == 0:
            raise ValueError("depth_map must have non-zero dimensions")
        center_y = height // 2
        center_x = width // 2
        return float(depth_map[center_y, center_x])

    @staticmethod
    def _encode_rgb_to_base64(rgb: np.ndarray) -> str:
        """Encode an RGB image (HxWx3) to a base64 PNG string."""

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB image must be an HxWx3 array")

        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        with BytesIO() as buffer:
            image.save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode("ascii")

    def run_expert_and_record(self, expert_callable) -> List[dict[str, Any]]:
        """Execute an expert policy once and log (state, action) per simulation tick."""

        if self._controllable_joint_indices is None:
            raise RuntimeError("Simulator must be set up before recording expert runs")

        records: List[dict[str, Any]] = []
        joint_indices = list(self._controllable_joint_indices)
        robot_id = self.assets.robot_id
        current_action: Optional[dict[str, Any]] = None
        step_index = 0

        def snapshot_action(action: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
            if action is None:
                return None
            snap = {"type": action["type"]}
            for key, value in action.items():
                if key == "type":
                    continue
                if isinstance(value, list):
                    snap[key] = list(value)
                elif isinstance(value, tuple):
                    snap[key] = list(value)
                else:
                    snap[key] = value
            return snap

        def capture_state() -> dict[str, Any]:
            joint_positions: List[float] = []
            joint_velocities: List[float] = []
            for joint in joint_indices:
                pos, vel, _, _ = p.getJointState(
                    robot_id, joint, physicsClientId=self.connection_id
                )
                joint_positions.append(float(pos))
                joint_velocities.append(float(vel))
            tool_pos, tool_orn = self.ee_pose()
            return {
                "joint_positions": joint_positions,
                "joint_velocities": joint_velocities,
                "tool_pose": {"position": tool_pos, "orientation": tool_orn},
            }

        original_step = p.stepSimulation
        original_array = p.setJointMotorControlArray
        original_single = p.setJointMotorControl2

        def logging_step(*args, **kwargs):
            nonlocal step_index
            records.append(
                {
                    "step": step_index,
                    "state": capture_state(),
                    "action": snapshot_action(current_action),
                }
            )
            step_index += 1
            return original_step(*args, **kwargs)

        def logging_array(bodyUniqueId, jointIndices, controlMode, *args, **kwargs):
            nonlocal current_action
            action = {
                "type": "JointControlArray",
                "body": int(bodyUniqueId),
                "joints": [int(j) for j in jointIndices],
                "mode": controlMode,
            }
            for key in [
                "targetPositions",
                "targetVelocities",
                "forces",
                "positionGains",
                "velocityGains",
            ]:
                if key in kwargs and kwargs[key] is not None:
                    action[key] = [float(v) for v in kwargs[key]]
            current_action = action
            return original_array(bodyUniqueId, jointIndices, controlMode, *args, **kwargs)

        def logging_single(bodyUniqueId, jointIndex, controlMode, *args, **kwargs):
            nonlocal current_action
            action = {
                "type": "JointControl",
                "body": int(bodyUniqueId),
                "joint": int(jointIndex),
                "mode": controlMode,
            }
            if "targetPosition" in kwargs:
                action["targetPosition"] = float(kwargs["targetPosition"])
            if "targetVelocity" in kwargs:
                action["targetVelocity"] = float(kwargs["targetVelocity"])
            if "force" in kwargs:
                action["force"] = float(kwargs["force"])
            current_action = action
            return original_single(bodyUniqueId, jointIndex, controlMode, *args, **kwargs)

        p.stepSimulation = logging_step
        p.setJointMotorControlArray = logging_array
        p.setJointMotorControl2 = logging_single

        try:
            expert_callable(self)
        finally:
            p.stepSimulation = original_step
            p.setJointMotorControlArray = original_array
            p.setJointMotorControl2 = original_single
            records.append(
                {
                    "step": step_index,
                    "state": capture_state(),
                    "action": snapshot_action(current_action),
                }
            )

        return records

    def spawn_block(self, color_rgb: Sequence[float], size: float = 0.03) -> int:
        """Spawn a colored cube above the workspace and return its body id."""

        if len(color_rgb) != 3:
            raise ValueError("color_rgb must contain three floats")
        half = size / 2.0
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[half, half, half], physicsClientId=self.connection_id
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[half, half, half],
            rgbaColor=[*color_rgb, 1.0],
            physicsClientId=self.connection_id,
        )
        body_id = p.createMultiBody(
            baseMass=0.1,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[0.5, 0.0, 0.05],
            physicsClientId=self.connection_id,
        )
        return body_id

    def spawn_platform(self, color_rgb: Sequence[float], size: float = 0.1) -> int:
        """Create a static platform box and return its body id."""

        if len(color_rgb) != 3:
            raise ValueError("color_rgb must contain three floats")
        half = size / 2.0
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[half, half, half], physicsClientId=self.connection_id
        )
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[half, half, half],
            rgbaColor=[*color_rgb, 1.0],
            physicsClientId=self.connection_id,
        )
        body_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[0.6, 0.2, 0.05],
            physicsClientId=self.connection_id,
        )
        p.changeDynamics(body_id, -1, lateralFriction=1.0, physicsClientId=self.connection_id)
        return body_id

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
