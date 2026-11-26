"""RoboTwin bimanual relative position transform for the refiner (latent IDM).

Converts absolute 16-dim ee-pose actions to a camera-aware xy displacement of each arm's TCP,
used as the refiner target:

Action/State format:
    [left_xyz(3), left_quat(4), left_grip(1),
     right_xyz(3), right_quat(4), right_grip(1)]

forward:  absolute → relative (training); quaternions are set to identity and grippers to 0.
backward: relative → absolute xyz (adds the base position back).
"""

import json
from typing import Dict, List

import torch


class RoboTwinRelativePositionLIDMTransform:
    """Bimanual TCP displacement on the head camera's image plane, for RoboTwin 16-dim eepose actions.

    For each arm, the target TCP is projected through the head camera and back-projected onto the
    horizontal plane at the source TCP's height, so the delta (indices 0:3 and 8:11) has z = 0 and
    preserves the TCP's pixel motion. Frames whose TCP is above `max_tcp_z` get a zero delta and are
    flagged in `batch["action_projection_invalid"]`.
    """

    LEFT_XYZ_SLICE = slice(0, 3)
    LEFT_QUAT_SLICE = slice(3, 7)
    RIGHT_XYZ_SLICE = slice(8, 11)
    RIGHT_QUAT_SLICE = slice(11, 15)

    def __init__(self, action_keys: List[str], state_keys: List[str],
                 xy_correction_camera_json: str,
                 max_tcp_z: float = 1.2,
                 high_rate: float = 1.0):
        """
        Args:
            action_keys: keys in batch["action"] to transform, e.g. ["action_eepose"]
            state_keys: corresponding keys in batch["state"] for the base pose,
                        e.g. ["observation.state_eepose"]
            xy_correction_camera_json: head-camera json (intrinsic_cv, cam2world_gl) used to
                        project the TCP motion onto the image plane.
            max_tcp_z: maximum acceptable TCP z-height. Frames where either source or
                        target TCP z exceeds this are marked invalid (delta set to 0).
                        Default 1.2.
            high_rate: TCP position along finger length. 1.0 = finger base (default),
                        0.0 = finger tip midpoint. Controls the X offset used for
                        palm/TCP position computation.
        """
        assert len(action_keys) == len(state_keys)
        self.action_keys = action_keys
        self.state_keys = state_keys
        self.max_tcp_z = float(max_tcp_z)
        self.high_rate = float(high_rate)
        # Compute TCP offset based on high_rate
        finger_tip_length = 0.071
        finger_base_x = 0.08457
        tcp_x = finger_base_x + (1 - self.high_rate) * finger_tip_length
        self.TCP_OFFSET = (tcp_x, 0.0, 0.0)
        self.K, self.R_cam, self.t_cam = self._load_camera(xy_correction_camera_json)

    def forward(self, batch: Dict) -> Dict:
        """absolute → relative (training time)."""
        if "action" not in batch:
            return batch
        for action_key, state_key in zip(self.action_keys, self.state_keys):
            action = batch["action"][action_key]   # [..., T_action, 16]
            state = batch["state"][state_key]      # [..., T_state, 16]
            base = state[..., :1, :]               # first observed frame (current obs)
            result = action.clone()
            left_base = base[..., self.LEFT_XYZ_SLICE]
            left_base_quat = base[..., self.LEFT_QUAT_SLICE]
            right_base = base[..., self.RIGHT_XYZ_SLICE]
            right_base_quat = base[..., self.RIGHT_QUAT_SLICE]
            left_target = action[..., self.LEFT_XYZ_SLICE]
            left_target_quat = action[..., self.LEFT_QUAT_SLICE]
            right_target = action[..., self.RIGHT_XYZ_SLICE]
            right_target_quat = action[..., self.RIGHT_QUAT_SLICE]
            left_delta, left_invalid = self._compute_depth_normalized_delta(
                left_base, left_base_quat, left_target, left_target_quat)
            right_delta, right_invalid = self._compute_depth_normalized_delta(
                right_base, right_base_quat, right_target, right_target_quat)
            # Per-timestep invalid mask (True = should skip loss): invalid if either arm is invalid.
            batch["action_projection_invalid"] = left_invalid | right_invalid  # [..., T]
            result[..., self.LEFT_XYZ_SLICE] = left_delta
            result[..., self.RIGHT_XYZ_SLICE] = right_delta
            # Set rotation to identity quaternion [1,0,0,0] (wxyz) and gripper to 0
            result[..., self.LEFT_QUAT_SLICE] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=result.device, dtype=result.dtype)
            result[..., 7] = 0.0   # left gripper
            result[..., self.RIGHT_QUAT_SLICE] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=result.device, dtype=result.dtype)
            result[..., 15] = 0.0  # right gripper
            batch["action"][action_key] = result
        return batch

    @staticmethod
    def _load_camera(camera_json: str):
        with open(camera_json) as f:
            cam = json.load(f)["head_camera"]
        K = torch.as_tensor(cam["intrinsic_cv"], dtype=torch.float64)
        cam2world_gl = torch.as_tensor(cam["cam2world_gl"], dtype=torch.float64)
        if cam2world_gl.shape == (3, 4):
            bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
            cam2world_gl = torch.cat([cam2world_gl, bottom], dim=0)
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64))
        extrinsic = flip @ torch.linalg.inv(cam2world_gl)
        return K, extrinsic[:3, :3], extrinsic[:3, 3]

    def _camera_tensors_like(self, x: torch.Tensor):
        return (
            self.K.to(device=x.device),
            self.R_cam.to(device=x.device),
            self.t_cam.to(device=x.device),
        )

    def _palm_position(self, xyz: torch.Tensor, quat_wxyz: torch.Tensor) -> torch.Tensor:
        """World palm/TCP position from xyz + quaternion (wxyz)."""
        q = quat_wxyz.to(dtype=torch.float64)
        xyz64 = xyz.to(dtype=torch.float64)
        qw, qx, qy, qz = q.unbind(dim=-1)
        two = torch.tensor(2.0, dtype=torch.float64, device=q.device)
        one = torch.tensor(1.0, dtype=torch.float64, device=q.device)
        # First column of rotation matrix times TCP_OFFSET=[0.08457,0,0].
        offset_x, offset_y, offset_z = self.TCP_OFFSET
        rot_col0 = torch.stack([
            one - two * (qy * qy + qz * qz),
            two * (qx * qy + qz * qw),
            two * (qx * qz - qy * qw),
        ], dim=-1)
        offset = rot_col0 * offset_x
        if offset_y or offset_z:
            raise NotImplementedError("Only TCP_OFFSET on local x axis is supported.")
        return xyz64 + offset

    def _normalize_to_depth(self, point_world: torch.Tensor, target_z_world: torch.Tensor) -> torch.Tensor:
        """Project world point to pixel, then back-project onto world horizontal plane z=target_z_world.

        Finds the point on the ray (from camera origin through the pixel) that intersects
        the horizontal plane z_world = target_z_world. This ensures the output always has
        z_world = target_z_world, so delta z is always 0 in world frame.

        Args:
            point_world: [..., 3] world coordinates
            target_z_world: [...] the world z-height to project onto

        Returns:
            [..., 3] world coordinates on plane z=target_z_world with same pixel
        """
        K, R_cam, t_cam = self._camera_tensors_like(point_world)
        pw64 = point_world.to(dtype=torch.float64)
        tz64 = target_z_world.to(dtype=torch.float64)

        # World → camera
        p_cam = torch.matmul(pw64, R_cam.transpose(0, 1)) + t_cam  # [..., 3]

        # Camera origin in world frame: R_cam^T @ (0 - t_cam) = -R_cam^T @ t_cam
        cam_origin_world = -torch.matmul(t_cam, R_cam)  # [3]

        # Ray direction in world frame (unnormalized): point_world - cam_origin
        # But we want any point on the same ray, so use the camera-frame direction
        # Ray in camera frame: p_cam / ||p_cam|| (direction from origin through pixel)
        # Ray in world frame: R_cam^T @ p_cam (unnormalized direction)
        ray_dir_world = torch.matmul(p_cam, R_cam)  # [..., 3]

        # Find t such that: cam_origin_world[2] + t * ray_dir_world[..., 2] = target_z_world
        # t = (target_z_world - cam_origin_world[2]) / ray_dir_world[..., 2]
        dz = ray_dir_world[..., 2]  # [...] z-component of ray direction

        # Invalid case 1: point behind camera (p_cam z <= 0) — direction is flipped
        behind_camera = p_cam[..., 2] <= 0

        # Invalid case 2: ray nearly horizontal — intersection shoots to infinity
        ray_norm = torch.linalg.norm(ray_dir_world, dim=-1)  # [...]
        dz_threshold = ray_norm * 0.05  # ~2.9 degrees from horizontal
        ray_horizontal = dz.abs() < dz_threshold

        invalid = behind_camera | ray_horizontal
        safe_dz = torch.where(invalid, torch.ones_like(dz), dz)
        t_param = (tz64 - cam_origin_world[2]) / safe_dz  # [...]

        # Intersection point in world
        intersection = cam_origin_world + t_param.unsqueeze(-1) * ray_dir_world  # [..., 3]

        # Fallback: keep original xy, set z=target
        fallback = pw64.clone()
        fallback[..., 2] = tz64
        result = torch.where(invalid.unsqueeze(-1), fallback, intersection)
        return result.to(dtype=point_world.dtype)

    def _compute_depth_normalized_delta(
        self,
        source_xyz: torch.Tensor,
        source_quat: torch.Tensor,
        target_xyz: torch.Tensor,
        target_quat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute delta by projecting the target TCP onto the world horizontal plane at the
        source TCP's height: delta = target' - source_tcp (delta z is always 0).

        Frames where source or target TCP z > max_tcp_z are marked invalid
        (delta set to 0, invalid mask = True).

        Args:
            source_xyz: [..., 3] source link6 position
            source_quat: [..., 4] source quaternion (wxyz)
            target_xyz: [..., 3] target link6 position
            target_quat: [..., 4] target quaternion (wxyz)

        Returns:
            tuple of:
                [..., 3] depth-normalized delta (z=0, invalid frames set to 0)
                [...] bool mask, True = invalid (should be excluded from loss)
        """
        source_palm = self._palm_position(source_xyz, source_quat)  # [..., 3]
        target_palm = self._palm_position(target_xyz, target_quat)  # [..., 3]

        # Mark frames where TCP z exceeds max_tcp_z as invalid
        source_z = source_palm[..., 2]
        target_z_val = target_palm[..., 2]
        invalid = (source_z > self.max_tcp_z) | (target_z_val > self.max_tcp_z)
        # Target normalized to source TCP's world z
        source_z_depth = source_palm[..., 2].to(dtype=torch.float64)
        source_normalized = source_palm
        target_normalized = self._normalize_to_depth(target_palm, source_z_depth)

        delta = target_normalized.to(dtype=source_xyz.dtype) - source_normalized.to(dtype=source_xyz.dtype)
        # Zero out invalid frames
        delta[invalid] = 0.0
        return delta, invalid

    def backward(self, batch: Dict) -> Dict:
        """relative → absolute (inference time)."""
        for action_key, state_key in zip(self.action_keys, self.state_keys):
            action = batch["action"][action_key]
            state = batch["state"][state_key]
            base = state[..., :1, :]               # first observed frame (current obs)
            result = action.clone()
            result[..., self.LEFT_XYZ_SLICE] = (
                action[..., self.LEFT_XYZ_SLICE] + base[..., self.LEFT_XYZ_SLICE]
            )
            result[..., self.RIGHT_XYZ_SLICE] = (
                action[..., self.RIGHT_XYZ_SLICE] + base[..., self.RIGHT_XYZ_SLICE]
            )
            batch["action"][action_key] = result
        return batch
