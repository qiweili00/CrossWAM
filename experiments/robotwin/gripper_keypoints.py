"""
Gripper keypoint visualization utilities for RoboTwin evaluation.

Projects gripper keypoints (TCP, finger tips, wrist) onto camera images
using endpose + camera extrinsic/intrinsic parameters.

Geometry based on Aloha-agilex gripper URDF.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R


# Aloha-agilex gripper geometry (meters)
FINGER_BASE_X = 0.08457
FINGER_TIP_LENGTH = 0.071
FINGER_BASE_HALF_Y = 0.014493
FINGER_Y_RANGE = 0.055
WRIST_OFFSET = 0.06
GRIPPER_MIN_OPENNESS = 0.3

KEYPOINT_COLORS = {
    "tcp": (0, 255, 0),
    "left_tcp": None,
    "right_tcp": None,
    "left_finger_tip": (255, 0, 0),
    "right_finger_tip": (0, 0, 255),
    "left_finger_base": (255, 128, 0),
    "right_finger_base": (0, 128, 255),
    "wrist": (255, 255, 0),
}

# Per-arm color overrides when color_by_arm is enabled (BGR)
ARM_KEYPOINT_COLORS = {
    "left": {
        "tcp": (0, 255, 0),
        "left_tcp": None,
        "right_tcp": None,
        "left_finger_tip": (255, 0, 0),
        "right_finger_tip": (255, 0, 0),
        "left_finger_base": (255, 128, 0),
        "right_finger_base": (255, 128, 0),
        "wrist": (255, 255, 0),
    },
    "right": {
        "tcp": (0, 200, 255),
        "left_tcp": None,
        "right_tcp": None,
        "left_finger_tip": (0, 0, 255),
        "right_finger_tip": (0, 0, 255),
        "left_finger_base": (0, 128, 255),
        "right_finger_base": (0, 128, 255),
        "wrist": (255, 0, 255),
    },
}

SKELETON_EDGES = [
    ("wrist", "tcp"),
    ("tcp", "left_tcp"),
    ("tcp", "right_tcp"),
    ("left_finger_base", "left_finger_tip"),
    ("right_finger_base", "right_finger_tip"),
]


def define_gripper_keypoints(gripper_openness: float = 1.0, high_rate: float = 1.0):
    """
    Define gripper keypoints in the end-effector local frame.

    The endpose frame convention (aloha-agilex, after global_trans_matrix):
      - X-axis: forward (along finger direction)
      - Y-axis: lateral (finger opening direction, right=+Y, left=-Y)
      - Z-axis: perpendicular to gripper plane

    gripper_openness in [0, 1]. Clamped to GRIPPER_MIN_OPENNESS for visibility.
    high_rate in [0, 1]: where along the finger to place the tcp (green) keypoint.
      1 = at finger base (the "top" connecting both fingers).
      0 = at finger tip (the "end" of the fingers).
    """
    gv = max(gripper_openness, GRIPPER_MIN_OPENNESS)
    # Half separation = base offset + gripper_val * range
    half_y = FINGER_BASE_HALF_Y + gv * FINGER_Y_RANGE

    tcp_x = FINGER_BASE_X + (1 - high_rate) * FINGER_TIP_LENGTH

    keypoints = {
        "tcp": np.array([tcp_x, 0.0, 0.0]),
        "left_tcp": np.array([tcp_x, -half_y, 0.0]),
        "right_tcp": np.array([tcp_x, half_y, 0.0]),
        "left_finger_tip": np.array([FINGER_BASE_X + FINGER_TIP_LENGTH, -half_y, 0.0]),
        "right_finger_tip": np.array([FINGER_BASE_X + FINGER_TIP_LENGTH, half_y, 0.0]),
        "left_finger_base": np.array([FINGER_BASE_X, -half_y, 0.0]),
        "right_finger_base": np.array([FINGER_BASE_X, half_y, 0.0]),
        "wrist": np.array([-WRIST_OFFSET, 0.0, 0.0]),
    }
    return keypoints


def endpose_7d_to_4x4(endpose_7d: np.ndarray) -> np.ndarray:
    """Convert 7D endpose [x, y, z, qw, qx, qy, qz] to 4x4 matrix."""
    pos = endpose_7d[:3]
    qw, qx, qy, qz = endpose_7d[3], endpose_7d[4], endpose_7d[5], endpose_7d[6]
    rot = R.from_quat([qx, qy, qz, qw])
    mat = np.eye(4)
    mat[:3, :3] = rot.as_matrix()
    mat[:3, 3] = pos
    return mat


def transform_keypoints_to_world(keypoints: dict, endpose_4x4: np.ndarray) -> dict:
    """Transform local gripper keypoints to world coordinates."""
    rot = endpose_4x4[:3, :3]
    t = endpose_4x4[:3, 3]
    return {name: rot @ pt + t for name, pt in keypoints.items()}


def project_world_to_image(points_world: dict, intrinsic_cv: np.ndarray,
                           extrinsic_cv: np.ndarray) -> dict:
    """Project 3D world points to 2D image pixels. Returns None for points behind camera."""
    K = np.asarray(intrinsic_cv, dtype=np.float64)
    E = np.asarray(extrinsic_cv, dtype=np.float64)
    R_cam = E[:3, :3]
    t_cam = E[:3, 3]
    projected = {}
    for name, pt_w in points_world.items():
        pt_cam = R_cam @ pt_w + t_cam
        if pt_cam[2] <= 0:
            projected[name] = None
            continue
        px = K @ pt_cam
        projected[name] = (int(round(px[0] / px[2])), int(round(px[1] / px[2])))
    return projected


def draw_gripper_keypoints(image: np.ndarray, projected_points: dict,
                           radius: int = 5, thickness: int = 3,
                           color_map: dict = None) -> np.ndarray:
    """Draw gripper keypoints and skeleton on an image (RGB input/output, colors in BGR)."""
    if color_map is None:
        color_map = KEYPOINT_COLORS
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for p1_name, p2_name in SKELETON_EDGES:
        pt1 = projected_points.get(p1_name)
        pt2 = projected_points.get(p2_name)
        if pt1 is not None and pt2 is not None:
            color = color_map.get(p1_name, (255, 255, 255))
            if color is None:
                color = color_map.get(p2_name, (255, 255, 255))
            if color is None:
                continue
            cv2.line(img_bgr, pt1, pt2, color, thickness)
    for name, pt in projected_points.items():
        if pt is None:
            continue
        color = color_map.get(name, (255, 255, 255))
        if color is None:
            continue
        cv2.circle(img_bgr, pt, radius, color, -1)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def draw_obs_with_keypoints(obs_rgb: np.ndarray, endpose_data: dict,
                            intrinsic_cv: np.ndarray, extrinsic_cv: np.ndarray,
                            target_size_wh: tuple = (320, 256),
                            arms: list = None, no_wrist=False, high_rate: float = 1.0,
                            tcp_only: bool = False, color_by_arm: bool = False) -> np.ndarray:
    """
    Draw gripper keypoints on an observation image.

    Parameters
    ----------
    obs_rgb : np.ndarray [H, W, 3] uint8
        Raw head camera RGB.
    endpose_data : dict
        {"left_endpose": [7], "left_gripper": float, "right_endpose": [7], "right_gripper": float}
    intrinsic_cv : np.ndarray [3, 3]
        Camera intrinsic (for original resolution).
    extrinsic_cv : np.ndarray [3, 4]
        Camera extrinsic.
    target_size_wh : tuple
        Output image size (width, height).
    arms : list
        Which arms to draw. Default: ["left", "right"].
    no_wrist : bool
        If True, skip wrist keypoint and wrist-to-tcp edge.
    high_rate : float
        Where along the finger to place tcp. 1=base, 0=tip.
    tcp_only : bool
        If True, only draw tcp, left_tcp, right_tcp (the green bar).
    color_by_arm : bool
        If True, use per-arm color scheme (left=green/blue, right=yellow/red).

    Returns
    -------
    np.ndarray [target_h, target_w, 3] uint8
    """
    if arms is None:
        arms = ["left", "right"]

    target_w, target_h = target_size_wh
    orig_h, orig_w = obs_rgb.shape[:2]
    img = cv2.resize(obs_rgb, (target_w, target_h))

    # Scale intrinsic to target resolution
    K = np.asarray(intrinsic_cv, dtype=np.float64).copy()
    K[0, :] *= target_w / orig_w
    K[1, :] *= target_h / orig_h
    E = np.asarray(extrinsic_cv, dtype=np.float64)

    for arm in arms:
        endpose_key = f"{arm}_endpose"
        gripper_key = f"{arm}_gripper"
        if endpose_key not in endpose_data:
            continue
        endpose_7d = np.asarray(endpose_data[endpose_key], dtype=np.float64)
        gripper_val = float(endpose_data.get(gripper_key, 0.5))

        endpose_4x4 = endpose_7d_to_4x4(endpose_7d)
        keypoints_local = define_gripper_keypoints(gripper_val, high_rate)
        if no_wrist:
            keypoints_local.pop("wrist", None)
        if tcp_only:
            keypoints_local = {k: v for k, v in keypoints_local.items()
                               if k in ("tcp", "left_tcp", "right_tcp")}
        keypoints_world = transform_keypoints_to_world(keypoints_local, endpose_4x4)
        projected = project_world_to_image(keypoints_world, K, E)

        if color_by_arm:
            cmap = ARM_KEYPOINT_COLORS[arm]
        else:
            cmap = None
        img = draw_gripper_keypoints(img, projected, color_map=cmap)

    return img
