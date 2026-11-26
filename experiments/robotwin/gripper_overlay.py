"""
Annotate model-generated video frames with the gripper palm position.

Draws circles on each predicted video frame:
  - Green circle: palm keypoint detected in the predicted frame (color threshold)
  - Red/blue circle: actual palm position (left/right arm), projected from the
    observed end-effector pose via the camera parameters

Usage:
    from gripper_overlay import annotate_model_video_with_gripper
"""

import cv2
import numpy as np

from gripper_keypoints import FINGER_BASE_X, endpose_7d_to_4x4 as _endpose_7d_to_4x4


# ─────────────────────────────────────────────────────────────────────────────
# Gripper geometry (see gripper_keypoints.py)
# ─────────────────────────────────────────────────────────────────────────────

TCP_OFFSET = np.array([FINGER_BASE_X, 0.0, 0.0])  # "palm" = TCP point


# ─────────────────────────────────────────────────────────────────────────────
# Projection utils
# ─────────────────────────────────────────────────────────────────────────────

def _project_point_to_image(
    point_world: np.ndarray,
    intrinsic_cv: np.ndarray,
    extrinsic_cv: np.ndarray,
) -> tuple[int, int] | None:
    """Project a 3D world point to 2D pixel. Returns (u, v) or None if behind camera."""
    K = np.asarray(intrinsic_cv, dtype=np.float64)
    E = np.asarray(extrinsic_cv, dtype=np.float64)
    R_cam = E[:3, :3]
    t_cam = E[:3, 3]
    pt_cam = R_cam @ point_world + t_cam
    if pt_cam[2] <= 0:
        return None
    px = K @ pt_cam
    u = int(round(px[0] / px[2]))
    v = int(round(px[1] / px[2]))
    return (u, v)


def _get_palm_world_from_action(action: np.ndarray, arm: str = "left") -> np.ndarray:
    """
    Get palm (TCP) world position from a single action vector.

    Action format (16-dim end-effector action):
        [left_xyz(3), left_quat(4), left_grip(1),
         right_xyz(3), right_quat(4), right_grip(1)]

    quat order: [qw, qx, qy, qz] (RoboTwin convention)
    """
    if arm == "left":
        xyz = action[0:3]
        quat_wxyz = action[3:7]  # [qw, qx, qy, qz]
    else:
        xyz = action[8:11]
        quat_wxyz = action[11:15]

    endpose_7d = np.concatenate([xyz, quat_wxyz])
    T = _endpose_7d_to_4x4(endpose_7d)
    # TCP in world frame
    palm_world = T[:3, :3] @ TCP_OFFSET + T[:3, 3]
    return palm_world


# ─────────────────────────────────────────────────────────────────────────────
# Green keypoint detection (from video frame pixels)
# ─────────────────────────────────────────────────────────────────────────────

def _detect_green_palm(frame_rgb: np.ndarray, min_area: int = 10) -> tuple[int, int] | None:
    """
    Detect green palm keypoint via color thresholding (largest cluster).
    Returns (u, v) centroid or None.
    """
    results = _detect_all_green_palms(frame_rgb, min_area=min_area)
    if not results:
        return None
    # Return largest
    return max(results, key=lambda x: x[1])[0]


def _detect_all_green_palms(
    frame_rgb: np.ndarray, min_area: int = 10
) -> list[tuple[tuple[int, int], int]]:
    """
    Detect all green palm keypoint clusters via color thresholding.

    Returns list of ((u, v), area) for each valid cluster, sorted by area descending.
    """
    r, g, b = frame_rgb[:, :, 0], frame_rgb[:, :, 1], frame_rgb[:, :, 2]
    mask = (g > 200) & (r < 80) & (b < 80)
    if mask.sum() < min_area:
        return []
    mask_u8 = mask.astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )
    if num_labels <= 1:
        return []
    results = []
    for idx in range(1, num_labels):
        area = stats[idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            cx, cy = centroids[idx]
            results.append(((int(round(cx)), int(round(cy))), int(area)))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main annotation function
# ─────────────────────────────────────────────────────────────────────────────

def annotate_model_video_with_gripper(
    model_frames_np: list[np.ndarray],
    all_executed_actions: list[np.ndarray],
    camera_intrinsic: np.ndarray,
    camera_extrinsic: np.ndarray,
    camera_raw_size_wh: tuple[int, int] = (320, 256),
    action_video_freq_ratio: int = 4,
    arms: list[str] | None = None,
    circle_radius: int = 12,
    circle_thickness: int = 2,
) -> list[np.ndarray]:
    """
    Annotate model video frames with detected vs GT palm positions.

    Parameters
    ----------
    model_frames_np : list of np.ndarray (RGB, uint8)
        Model-generated video frames.
    all_executed_actions : list of np.ndarray, each shape [16]
        All executed actions in sequence (ee format: [left 8, right 8]).
        Action i was executed at global step i.
    camera_intrinsic : np.ndarray (3x3)
        Head camera intrinsic matrix.
    camera_extrinsic : np.ndarray (3x4 or 4x4)
        Head camera extrinsic matrix (world-to-camera).
    camera_raw_size_wh : tuple
        Camera's native resolution (W, H) for scaling projection.
    action_video_freq_ratio : int
        Number of action steps per video frame.
    arms : list of str
        Which arms to visualize. Default: ["left"].
    circle_radius : int
        Radius of annotation circles.
    circle_thickness : int
        Thickness of circle outlines.

    Returns
    -------
    list of np.ndarray : annotated frames (RGB, uint8).
    """
    if arms is None:
        arms = ["left"]

    annotated = []
    n_actions = len(all_executed_actions)
    cam_w, cam_h = camera_raw_size_wh

    for frame_idx, frame in enumerate(model_frames_np):
        frame_out = frame.copy()
        h, w = frame_out.shape[:2]

        # Scale factors if model video size differs from camera resolution
        sx = w / cam_w
        sy = h / cam_h

        # Corresponding action step for this video frame
        action_step = frame_idx * action_video_freq_ratio
        if action_step >= n_actions:
            action_step = n_actions - 1

        # --- Detect green palm from rendered frame ---
        detected_pt = _detect_green_palm(frame_out)
        if detected_pt is not None:
            cv2.circle(frame_out, detected_pt, circle_radius,
                       (0, 255, 0), circle_thickness, cv2.LINE_AA)

        # --- GT palm from action output ---
        if action_step < n_actions:
            action = all_executed_actions[action_step]
            for arm in arms:
                palm_world = _get_palm_world_from_action(action, arm=arm)
                pt_2d = _project_point_to_image(palm_world, camera_intrinsic, camera_extrinsic)
                if pt_2d is not None:
                    # Scale to model video resolution
                    u = int(round(pt_2d[0] * sx))
                    v = int(round(pt_2d[1] * sy))
                    color = (255, 0, 0) if arm == "left" else (0, 0, 255)
                    cv2.circle(frame_out, (u, v), circle_radius,
                               color, circle_thickness, cv2.LINE_AA)

        annotated.append(frame_out)

    return annotated
