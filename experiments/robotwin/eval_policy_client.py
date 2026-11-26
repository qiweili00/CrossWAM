"""
RoboTwin evaluation client for CrossWAM.

Runs RoboTwin episodes of one task and queries the WAM server (policy/inference_server.py,
/infer) for an action chunk plus the predicted video. With --action_correction the pending
actions are corrected with the refiner server (policy/inference_server_idm.py, /infer_idm),
with a strength that adapts to the head-camera offset from the training camera. The head
camera can be raised/lowered per run (--head_camera_z, --head_camera_z_begin). The flag
defaults are the settings of the paper evaluation; without --head_camera_z the task config's
camera is used unchanged.

Usually launched by run_client.py from an eval config (experiments/robotwin/configs/).
Direct use, from the repository root:
    ROBOTWIN_ROOT=/path/to/RoboTwin python experiments/robotwin/eval_policy_client.py \
        --server_url http://localhost:8150 \
        --task_name click_alarmclock \
        --task_config demo_clean_aloha

Outputs in --eval_output_dir: one episode<i>_seed-<s>_randomized-<b>_success-<b>.mp4 per
episode (plus -video/-correction/-compare.mp4, the executed actions and camera parameters),
_result_<task_config>.txt, and one line with the task success rate in ../perc.json.
"""

import argparse
import sys
import os
from pathlib import Path


def _resolve_robotwin_root() -> Path:
    """RoboTwin checkout from --robotwin_root or $ROBOTWIN_ROOT (read before the RoboTwin imports)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--robotwin_root", default=os.environ.get("ROBOTWIN_ROOT"))
    root = pre.parse_known_args()[0].robotwin_root
    if not root:
        sys.exit("RoboTwin checkout not set: export ROBOTWIN_ROOT=/path/to/RoboTwin or pass "
                 "--robotwin_root (see experiments/robotwin/robotwin_setup/).")
    root = Path(root).absolute()
    if not (root / "envs").is_dir():
        sys.exit(f"{root} is not a RoboTwin checkout (no envs/ directory); "
                 "check $ROBOTWIN_ROOT / --robotwin_root.")
    return root


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# RoboTwin simulator checkout (not vendored); task configs are read relative to it.
ROBOTWIN_ROOT = _resolve_robotwin_root()
if str(ROBOTWIN_ROOT) not in sys.path:
    sys.path.insert(0, str(ROBOTWIN_ROOT))
os.chdir(ROBOTWIN_ROOT)
sys.path.append(str(ROBOTWIN_ROOT / "description" / "utils"))

_eval_policy_dir = str(Path(__file__).resolve().parent)
if _eval_policy_dir not in sys.path:
    sys.path.insert(0, _eval_policy_dir)

# Inference client
_policy_dir = str(Path(__file__).resolve().parent / "policy")
if _policy_dir not in sys.path:
    sys.path.insert(0, _policy_dir)

from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import json
import math
import pickle
import random
import traceback
import zlib
from collections import deque
from datetime import datetime
from typing import Any, Dict, Optional

import cv2
import imageio
import numpy as np
import requests
import torch
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from generate_episode_instructions import generate_episode_descriptions
from gripper_keypoints import FINGER_BASE_X, FINGER_TIP_LENGTH, draw_obs_with_keypoints
from gripper_overlay import (
    _detect_green_palm,
    _get_palm_world_from_action,
    _project_point_to_image,
    annotate_model_video_with_gripper,
)
from inference_client import RemoteInferenceModel
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

# WAM request: the model predicts 32 actions and 9 video frames (one per 4 actions);
# the first 24 actions are executed before replanning.
ACTION_HORIZON = 32
REPLAN_STEPS = 24
NUM_VIDEO_FRAMES = 9

# Gripper keypoints drawn on the refiner input frame. They must match the keypoint videos the
# refiner was trained on: only the tcp bar (no wrist/finger points), one color per arm, and the
# tcp at the finger tip (high_rate 0, as in configs/data/robotwin_refiner.yaml).
KEYPOINT_HIGH_RATE = 0.0
KEYPOINT_STYLE = dict(no_wrist=True, high_rate=KEYPOINT_HIGH_RATE, tcp_only=True, color_by_arm=True)

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def class_decorator(task_name):
    import importlib
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except Exception:
        raise SystemExit("No Task")
    return env_instance


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    return bool(value)


def _result_suffix_from_task_config(task_config):
    if task_config == "demo_clean":
        return "clean"
    if task_config == "demo_randomized":
        return "random"
    return task_config


def _load_task_args(task_name, task_config):
    """Load and resolve task args from a task_config yml file."""
    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args["task_name"] = task_name
    args["task_config"] = task_config

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(et):
        robot_file = _embodiment_types[et]["file_path"]
        if robot_file is None:
            raise ValueError("No embodiment files")
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")

    def get_embodiment_config(robot_file):
        robot_config_file = os.path.join(robot_file, "config.yml")
        with open(robot_config_file, "r", encoding="utf-8") as f:
            return yaml.load(f.read(), Loader=yaml.FullLoader)

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
    return args


def append_json_line(data: dict, fpath: Path) -> None:
    """Append one JSON object per line to a JSONL file."""
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def _resize_rgb(image: np.ndarray, size_wh: tuple) -> np.ndarray:
    """Resize RGB image using PIL bilinear interpolation."""
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


# Head camera of the training embodiment (aloha-agilex, z=1.35).
TRAIN_CAMERA_JSON = PROJECT_ROOT / "configs" / "camera_params_aloha.json"


def _load_train_cam2world(path: Path = TRAIN_CAMERA_JSON) -> np.ndarray:
    """Load the fixed training head camera cam2world_gl as [4, 4]."""
    with open(path, "r", encoding="utf-8") as f:
        T = np.array(json.load(f)["head_camera"]["cam2world_gl"], dtype=np.float64)
    if T.shape == (3, 4):
        T = np.vstack([T, [0, 0, 0, 1]])
    return T


# ---------------------------------------------------------------------------
# WorldActionRobotWinPolicy (remote)
# ---------------------------------------------------------------------------

class WorldActionRobotWinPolicy:
    """CrossWAM policy: WAM action chunks from the remote server, optionally refined.

    At every replan the WAM server returns an end-effector action chunk and the predicted
    keypoint video. With action_correction on, at each later observation the refiner compares
    the current head frame (gripper keypoints drawn in) with the matching predicted frame and
    shifts x/y of the pending actions.
    """

    def __init__(
        self,
        server_urls: list,
        action_horizon: int = ACTION_HORIZON,
        replan_steps: int = REPLAN_STEPS,
        num_inference_steps: int = 10,
        seed: Optional[int] = 0,
        action_correction: bool = False,
        action_correction_scale: float = 1.0,
        action_correction_threshold: float = 0.0,
        action_correction_max_tilt: float = 360.0,
        # Camera-offset-adaptive correction strength (disabled when dist_thresh <= 0):
        # factor = scale_min + (1 - scale_min) * min(d / dist_thresh, 1), where d is the
        # distance (m) between the test head-camera center and the training camera center.
        action_correction_scale_min: float = 1.0,
        action_correction_dist_thresh: float = 0.0,
        idm_server_url: Optional[str] = None,
        # IDM denoising steps. None -> fall back to `num_inference_steps`.
        idm_num_inference_steps: Optional[int] = None,
    ) -> None:
        self.model = RemoteInferenceModel(server_urls)
        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.seed = seed
        self.action_correction = bool(action_correction)
        self.action_correction_scale = float(action_correction_scale)
        self.action_correction_threshold = float(action_correction_threshold)
        # Skip correction when the gripper tilt from world-down exceeds this
        # angle (deg). tilt is in [0, 180], so the 360 default disables the gate.
        self.action_correction_max_tilt = float(action_correction_max_tilt)
        self.action_correction_scale_min = float(action_correction_scale_min)
        self.action_correction_dist_thresh = float(action_correction_dist_thresh)
        self._adaptive_logged = False
        self._train_cam_center = None
        if self.action_correction and self.action_correction_dist_thresh > 0:
            self._train_cam_center = _load_train_cam2world()[:3, 3].copy()
        # Support multiple IDM server URLs, picked at random per request
        if idm_server_url and "," in str(idm_server_url):
            self._idm_server_urls = [u.strip() for u in str(idm_server_url).split(",")]
        elif idm_server_url:
            self._idm_server_urls = [str(idm_server_url)]
        else:
            self._idm_server_urls = []
        # Private RNG: seed_everything() resets the global `random` every
        # episode, which would make all workers pick the same replica.
        self._idm_rng = random.Random(os.getpid())
        # IDM steps default to the world-model steps unless explicitly overridden.
        self.idm_num_inference_steps = (
            int(idm_num_inference_steps)
            if idm_num_inference_steps is not None
            else self.num_inference_steps
        )

        self._last_video_frames: Optional[list] = None
        self._correction_video_frames: Optional[list] = None
        self._correction_frame_idx: int = 0
        self._correction_vis_frames: list = []
        self._last_correction_deltas: Dict[str, np.ndarray] = {}
        self._last_correction_deltas_raw: Dict[str, np.ndarray] = {}
        self._last_correction_applied: Dict[str, Any] = {}
        self._episode_actions: list = []
        self.pending_actions: deque = deque()

        # Compare video: [predicted_head | obs_head_with_keypoints]
        self._compare_video_frames: Optional[list] = None
        self._compare_frame_idx: int = 0
        self.compare_frames: list = []

    def _build_eepose_state(self, observation: Dict[str, Any]) -> np.ndarray:
        """Build raw state vector from observation endpose."""
        endpose = observation["endpose"]
        left_ee = np.asarray(endpose["left_endpose"], dtype=np.float32)
        right_ee = np.asarray(endpose["right_endpose"], dtype=np.float32)
        left_grip_raw = float(endpose["left_gripper"])
        right_grip_raw = float(endpose["right_gripper"])
        return np.concatenate([
            left_ee, [left_grip_raw],
            right_ee, [right_grip_raw],
        ]).astype(np.float32)

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> np.ndarray:
        """Build tiled image [H, W, 3] uint8 for the remote model.

        Head camera on top, the two wrist cameras below. Returns raw uint8; the server
        handles dtype conversion and normalization to [-1, 1] in model dtype.
        """
        obs_data = observation["observation"]
        head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
        left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
        right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]

        return image  # uint8 numpy, server normalizes

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        """Call remote model and return denormalized action chunk."""
        image = self._build_robotwin_image_tensor(observation)

        eepose_state = self._build_eepose_state(observation)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        pred = self.model.infer_joint(
            prompt=prompt,
            input_image=image,
            state_eepose=eepose_state,
            action_horizon=self.action_horizon,
            negative_prompt="",
            text_cfg_scale=1.0,
            num_inference_steps=self.num_inference_steps,
            seed=self.seed,
            rand_device="cpu",
            tiled=False,
            num_video_frames=NUM_VIDEO_FRAMES,
        )

        if pred.get("video") is not None:
            self._last_video_frames = pred["video"]

        return np.asarray(pred["action_eepose"], dtype=np.float32)

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)

        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def _adaptive_correction_factor(self, observation: Dict[str, Any]) -> float:
        """Correction multiplier from the head-camera offset to the training camera.

        Linear ramp: scale_min at zero offset, 1 at offset >= dist_thresh, then constant.
        Returns 1.0 when the feature is disabled or the camera pose is missing.
        """
        if self.action_correction_dist_thresh <= 0 or self._train_cam_center is None:
            return 1.0
        cam = observation["observation"]["head_camera"].get("cam2world_gl")
        if cam is None:
            return 1.0
        dist = float(np.linalg.norm(np.asarray(cam, dtype=np.float64)[:3, 3] - self._train_cam_center))
        ramp = min(dist / self.action_correction_dist_thresh, 1.0)
        factor = self.action_correction_scale_min + (1.0 - self.action_correction_scale_min) * ramp
        if not self._adaptive_logged:
            print(f"\033[93m[action_correction:adaptive] cam offset={dist * 100:.2f} cm "
                  f"-> factor={factor:.3f} (min={self.action_correction_scale_min}, "
                  f"thresh={self.action_correction_dist_thresh} m)\033[0m")
            self._adaptive_logged = True
        return factor

    def _get_obs_head_with_keypoints(self, observation: Dict[str, Any]) -> np.ndarray:
        """Draw keypoints on head camera observation once, return 256x320 RGB uint8."""
        obs_data = observation["observation"]
        head_rgb = np.asarray(obs_data["head_camera"]["rgb"], dtype=np.uint8)
        K = obs_data["head_camera"].get("intrinsic_cv")
        E = obs_data["head_camera"].get("extrinsic_cv")
        endpose_data = observation.get("endpose", {})

        if K is not None and E is not None and endpose_data:
            img = draw_obs_with_keypoints(
                head_rgb, endpose_data, K, E, target_size_wh=(320, 256), **KEYPOINT_STYLE)
        else:
            img = cv2.resize(head_rgb, (320, 256))
        return img

    def _apply_action_correction(self, observation: Dict[str, Any], video_frame: np.ndarray,
                                 obs_head_kp: np.ndarray) -> None:
        """Refiner correction of the pending actions via the remote IDM server."""
        if not self._idm_server_urls:
            return

        # Two-frame refiner: send obs (with keypoints) + predicted video frame
        frame_t = obs_head_kp
        frame_tk = video_frame[:256, :320, :3]
        payload = {
            "frame_t": frame_t,
            "frame_tk": frame_tk,
            "action_horizon": 32,
            "num_inference_steps": self.idm_num_inference_steps,
            "prompt": "do something",
            "seed": 42,
        }
        data = zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        # Pick a random IDM server replica
        idm_url = self._idm_rng.choice(self._idm_server_urls)
        resp = requests.post(
            f"{idm_url}/infer_idm",
            data=data,
            headers={"Content-Type": "application/octet-stream"},
            timeout=600,
        )
        resp.raise_for_status()
        result = pickle.loads(zlib.decompress(resp.content))

        # result["action"]: [action_horizon, D] denormalized delta action; the first step is used
        idm_actions = np.asarray(result["action"], dtype=np.float32)
        delta_action = idm_actions[0]

        # Apply correction: delta xyz for left and right arms
        delta_world_left = delta_action[0:3] * self.action_correction_scale
        delta_world_right = delta_action[8:11] * self.action_correction_scale

        # Raw IDM deltas, shown in the correction video
        self._last_correction_deltas_raw = {
            "left": delta_world_left.copy(),
            "right": delta_world_right.copy(),
        }
        self._last_correction_deltas = {
            "left": delta_world_left,
            "right": delta_world_right,
        }
        print(f"\033[93m[action_correction:idm] left_dxyz=({delta_world_left[0]:+.4f}, {delta_world_left[1]:+.4f}, {delta_world_left[2]:+.4f}) "
              f"right_dxyz=({delta_world_right[0]:+.4f}, {delta_world_right[1]:+.4f}, {delta_world_right[2]:+.4f})\033[0m")

        # Check arm visibility: only correct if arm projects within image bounds
        obs_data = observation["observation"]
        head_cam = obs_data.get("head_camera", {})
        K_cam = head_cam.get("intrinsic_cv")
        E_cam = head_cam.get("extrinsic_cv")
        endpose = observation.get("endpose", {})

        left_visible = True
        right_visible = True
        if K_cam is not None and E_cam is not None:
            K_cam = np.asarray(K_cam, dtype=np.float64)
            E_cam = np.asarray(E_cam, dtype=np.float64)
            R_c = E_cam[:3, :3]
            t_c = E_cam[:3, 3]
            # Use actual camera resolution from intrinsics (cx ~ w/2, cy ~ h/2)
            img_w = int(round(K_cam[0, 2] * 2))
            img_h = int(round(K_cam[1, 2] * 2))

            for arm in ("left", "right"):
                ep_key = f"{arm}_endpose"
                if ep_key in endpose:
                    ep = np.asarray(endpose[ep_key], dtype=np.float64)
                    # Compute TCP (palm/gripper center) world position
                    # endpose format: [x,y,z, qw,qx,qy,qz]
                    pos = ep[:3]
                    qw, qx, qy, qz = ep[3], ep[4], ep[5], ep[6]
                    rot_mat = R.from_quat([qx, qy, qz, qw]).as_matrix()
                    # Same tcp keypoint as the drawn overlay (define_gripper_keypoints):
                    # high_rate=1 puts it at the finger base, 0 at the finger tip.
                    tcp_x = FINGER_BASE_X + (1.0 - KEYPOINT_HIGH_RATE) * FINGER_TIP_LENGTH
                    TCP_OFFSET = np.array([tcp_x, 0.0, 0.0])
                    palm_world = rot_mat @ TCP_OFFSET + pos
                    # Project palm to image
                    pt_cam = R_c @ palm_world + t_c
                    if pt_cam[2] > 0:
                        u = K_cam[0, 0] * pt_cam[0] / pt_cam[2] + K_cam[0, 2]
                        v = K_cam[1, 1] * pt_cam[1] / pt_cam[2] + K_cam[1, 2]

                        if u < 0 or u >= img_w or v < 0 or v >= img_h:
                            if arm == "left":
                                left_visible = False
                            else:
                                right_visible = False
                    else:
                        if arm == "left":
                            left_visible = False
                        else:
                            right_visible = False

        # Only x and y are corrected.
        num_correct = 2
        delta_world_left_copy = delta_world_left[:num_correct].copy() if left_visible else np.zeros(num_correct)
        delta_world_right_copy = delta_world_right[:num_correct].copy() if right_visible else np.zeros(num_correct)

        # Threshold: skip correction if any xy dimension exceeds threshold
        if self.action_correction_threshold > 0:
            if np.any(np.abs(delta_world_left_copy) > self.action_correction_threshold):
                delta_world_left_copy = np.zeros(num_correct)
            if np.any(np.abs(delta_world_right_copy) > self.action_correction_threshold):
                delta_world_right_copy = np.zeros(num_correct)

        # Gripper-tilt gate: only correct an arm whose gripper points downward,
        # i.e. whose tilt from world-down is at most action_correction_max_tilt.
        # Arms tilted beyond that (more horizontal) are left uncorrected.
        # Default 360 exceeds the 0..180 range of tilt, so nothing is gated.
        left_tilt, right_tilt = self._gripper_downward_tilts(endpose)
        if left_tilt is not None and left_tilt > self.action_correction_max_tilt:
            delta_world_left_copy = np.zeros(num_correct)
        if right_tilt is not None and right_tilt > self.action_correction_max_tilt:
            delta_world_right_copy = np.zeros(num_correct)

        # Camera-offset-adaptive strength. Applied after the threshold/tilt gates so the
        # outlier gate still judges the IDM's own estimate.
        adaptive_factor = self._adaptive_correction_factor(observation)
        delta_world_left_copy = delta_world_left_copy * adaptive_factor
        delta_world_right_copy = delta_world_right_copy * adaptive_factor

        # Store the actually applied correction for visualization
        self._last_correction_applied = {
            "left": delta_world_left_copy.copy(),
            "right": delta_world_right_copy.copy(),
            "left_visible": left_visible,
            "right_visible": right_visible,
            "left_tilt": left_tilt,
            "right_tilt": right_tilt,
            "adaptive_factor": adaptive_factor,
        }

        # The same shift for every pending action.
        for action in self.pending_actions:
            action[0:num_correct] += delta_world_left_copy
            action[8:8+num_correct] += delta_world_right_copy

    @staticmethod
    def _gripper_downward_tilts(endpose: dict) -> tuple:
        """Angle (deg) between each gripper's approach axis and world-down.

        The gripper approach direction (the way the fingers point) is the local
        +X axis of the endpose frame, i.e. the first column of R(quat). World
        frame is z-up, so the tilt from straight-down is:

            tilt = arccos(-approach_world[2])

        0 deg = pointing straight down, 90 deg = horizontal, 180 deg = up.

        endpose entries are 7D [x, y, z, qw, qx, qy, qz] (wxyz order).

        Returns (left_tilt, right_tilt); an entry is None when that arm's
        endpose is absent, so callers can skip gating rather than gate on 0.
        """
        tilts = []
        for arm in ("left", "right"):
            ep = endpose.get(f"{arm}_endpose") if endpose else None
            if ep is None:
                tilts.append(None)
                continue
            ep = np.asarray(ep, dtype=np.float64)
            q = ep[3:7]
            norm = np.linalg.norm(q)
            if norm < 1e-8:
                tilts.append(None)
                continue
            qw, qx, qy, qz = q / norm
            # Third component of R(quat)[:, 0] -- the approach axis's world z.
            approach_z = 2.0 * (qx * qz - qy * qw)
            tilts.append(float(np.degrees(np.arccos(np.clip(-approach_z, -1.0, 1.0)))))
        return tilts[0], tilts[1]

    def _build_correction_vis_frame(self, video_frame: np.ndarray, obs_head_kp: np.ndarray,
                                     observation: Optional[Dict[str, Any]] = None) -> None:
        """Build correction visualization: [predicted_head | obs_head_with_keypoints] with delta text overlay
        and TCP circles (green=detected from predicted frame, red=actual from endpose)."""
        # Left: predicted head frame (crop to 256x320)
        pred_head = video_frame[:256, :320, :3].copy()

        # Right: observation with keypoints (already computed)
        obs_head = obs_head_kp.copy()

        # Draw TCP circles on both panels
        if observation is not None:
            obs_data = observation["observation"]
            head_cam = obs_data.get("head_camera", {})
            K = head_cam.get("intrinsic_cv")
            E = head_cam.get("extrinsic_cv")
            endpose_data = observation.get("endpose", {})

            # Green circle: detected from predicted video frame (same as -video.mp4)
            detected_pt = _detect_green_palm(pred_head)
            if detected_pt is not None:
                cv2.circle(pred_head, detected_pt, 12, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(obs_head, detected_pt, 12, (0, 255, 0), 2, cv2.LINE_AA)

            # Red circle: actual TCP from observation endpose projected via camera params
            if K is not None and E is not None and endpose_data:
                K_np = np.asarray(K, dtype=np.float64)
                E_np = np.asarray(E, dtype=np.float64)
                head_rgb = obs_data["head_camera"]["rgb"]
                orig_h, orig_w = head_rgb.shape[:2]
                K_scaled = K_np.copy()
                K_scaled[0, :] *= 320.0 / orig_w
                K_scaled[1, :] *= 256.0 / orig_h

                for arm in ["left", "right"]:
                    endpose_key = f"{arm}_endpose"
                    if endpose_key not in endpose_data:
                        continue
                    endpose_7d = np.asarray(endpose_data[endpose_key], dtype=np.float64)
                    # Build a fake action to reuse _get_palm_world_from_action
                    fake_action = np.zeros(16, dtype=np.float64)
                    if arm == "left":
                        fake_action[0:7] = endpose_7d
                    else:
                        fake_action[8:15] = endpose_7d
                    palm_world = _get_palm_world_from_action(fake_action, arm=arm)
                    pt_2d = _project_point_to_image(palm_world, K_scaled, E_np)
                    if pt_2d is not None:
                        cv2.circle(pred_head, pt_2d, 12, (255, 0, 0), 2, cv2.LINE_AA)
                        cv2.circle(obs_head, pt_2d, 12, (255, 0, 0), 2, cv2.LINE_AA)

        # Concatenate side by side
        vis = np.concatenate([pred_head, obs_head], axis=1)  # [256, 640, 3]

        # Overlay correction delta text (left half, green)
        if self._last_correction_deltas:
            y_offset = 20
            for arm, delta in self._last_correction_deltas.items():
                text = f"{arm}: dx={delta[0]:+.4f} dy={delta[1]:+.4f} dz={delta[2]:+.4f}"
                cv2.putText(vis, text, (5, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1, cv2.LINE_AA)
                y_offset += 18

        # Overlay raw IDM delta on right half, red
        if self._last_correction_deltas_raw:
            y_offset = 20
            for arm, delta in self._last_correction_deltas_raw.items():
                text = f"{arm} raw: dx={delta[0]:+.4f} dy={delta[1]:+.4f} dz={delta[2]:+.4f}"
                cv2.putText(vis, text, (325, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 0, 255), 1, cv2.LINE_AA)
                y_offset += 18

        # Third line: actually applied correction (blue), left arm on left, right arm on right
        if self._last_correction_applied:
            applied = self._last_correction_applied
            l_vis = "Y" if applied.get("left_visible", True) else "N"
            r_vis = "Y" if applied.get("right_visible", True) else "N"
            l_delta = applied.get("left", np.zeros(2))
            r_delta = applied.get("right", np.zeros(2))
            l_tilt = applied.get("left_tilt")
            r_tilt = applied.get("right_tilt")
            l_tilt_s = f" tilt={l_tilt:.0f}" if l_tilt is not None else ""
            r_tilt_s = f" tilt={r_tilt:.0f}" if r_tilt is not None else ""
            text_left = f"L apply[{l_vis}]{l_tilt_s}: ({l_delta[0]:+.4f},{l_delta[1]:+.4f})"
            text_right = f"R apply[{r_vis}]{r_tilt_s}: ({r_delta[0]:+.4f},{r_delta[1]:+.4f})"
            cv2.putText(vis, text_left, (5, 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(vis, text_right, (325, 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 0, 0), 1, cv2.LINE_AA)

        self._correction_vis_frames.append(vis)

    def _build_compare_frame(self, predicted_frame: np.ndarray, obs_head_kp: np.ndarray) -> None:
        """Build side-by-side frame: [predicted_head_256x320 | obs_head_with_keypoints_256x320]."""
        # Left side: predicted head (crop to 256x320)
        pred_head = predicted_frame[:256, :320, :3].copy()

        # Right side: observation with keypoints (already computed)
        # Concatenate side by side
        compare = np.concatenate([pred_head, obs_head_kp], axis=1)  # [256, 640, 3]
        self.compare_frames.append(compare)

    def should_request_observation(self) -> bool:
        """Observe at replanning and every 4 actions (one predicted video frame)."""
        if not self.pending_actions:
            return True
        if len(self.pending_actions) % 4 == 0:
            return True
        return False

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError("Observation is required when action queue is empty.")
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)
            # Cache video frames for action correction after replan
            self._correction_video_frames = [np.array(f) for f in self._last_video_frames[1:]]
            self._correction_frame_idx = 0

            # Build correction/compare frame for replan step (no text overlay)
            if self._last_video_frames:
                video_frame_replan = np.array(self._last_video_frames[0])
                obs_data = observation["observation"]
                head_rgb = np.asarray(obs_data["head_camera"]["rgb"], dtype=np.uint8)
                obs_head_replan = cv2.resize(head_rgb, (320, 256))
                # Correction vis: no text (clear deltas temporarily)
                saved_deltas = self._last_correction_deltas.copy()
                saved_raw = self._last_correction_deltas_raw.copy()
                saved_applied = self._last_correction_applied.copy()
                self._last_correction_deltas = {}
                self._last_correction_deltas_raw = {}
                self._last_correction_applied = {}
                self._build_correction_vis_frame(video_frame_replan, obs_head_replan, observation)
                self._last_correction_deltas = saved_deltas
                self._last_correction_deltas_raw = saved_raw
                self._last_correction_applied = saved_applied
                # Compare vis
                if self._compare_video_frames and self._compare_frame_idx < len(self._compare_video_frames):
                    self._build_compare_frame(
                        self._compare_video_frames[self._compare_frame_idx], obs_head_replan)
                    self._compare_frame_idx += 1
            # Cache video frames for compare video (skip first frame = input image)
            if self._last_video_frames:
                self._compare_video_frames = [np.array(f) for f in self._last_video_frames[1:]]
                self._compare_frame_idx = 0
        else:
            # Head observation with gripper keypoints: refiner input and visualization
            obs_head = None
            if observation is not None:
                obs_head = self._get_obs_head_with_keypoints(observation)

            if (observation is not None and self._correction_video_frames
                    and self._correction_frame_idx < len(self._correction_video_frames)):
                video_frame = self._correction_video_frames[self._correction_frame_idx]
                self._correction_frame_idx += 1

                if self.action_correction:
                    self._apply_action_correction(observation, video_frame, obs_head)

                self._build_correction_vis_frame(video_frame, obs_head, observation)

            # Build compare frame: predicted_head | obs_head
            if (observation is not None
                    and self._compare_video_frames
                    and self._compare_frame_idx < len(self._compare_video_frames)):
                self._build_compare_frame(
                    self._compare_video_frames[self._compare_frame_idx], obs_head)
                self._compare_frame_idx += 1

        if not self.pending_actions:
            return

        action = self.pending_actions.popleft()
        self._episode_actions.append(np.asarray(action, dtype=np.float32).copy())
        task_env.take_action(action, action_type="ee")

    def reset(self) -> None:
        self._episode_actions.clear()
        self.pending_actions.clear()
        self._last_video_frames = None
        self._correction_video_frames = None
        self._correction_frame_idx = 0
        self._correction_vis_frames.clear()
        self._last_correction_deltas.clear()
        self._compare_video_frames = None
        self._compare_frame_idx = 0
        self.compare_frames.clear()
        self._adaptive_logged = False


# ---------------------------------------------------------------------------
# eval_policy - the episode evaluation loop
# ---------------------------------------------------------------------------

# Abort a task after setup_demo raised this many times in a row (a healthy sim almost never does).
MAX_CONSECUTIVE_SETUP_ERRORS = 200


def eval_policy(task_name, TASK_ENV, args, model, st_seed, test_num=100,
                video_save_dir=None, instruction_type=None,
                head_camera_z_schedule=None, apply_head_camera_override=None):
    """Evaluate test_num episodes on the seeds whose expert demo succeeds.

    Returns (next seed, number of successful episodes).
    """
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")

    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    suc_test_seed_list = []
    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True

    consecutive_setup_errors = 0
    while succ_seed < test_num:
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        # Sweep the head camera height across episodes. Set before setup_demo so the
        # expert check and the rollout share one height; indexed by succ_seed so a
        # retried seed keeps the height it was assigned.
        if head_camera_z_schedule is not None and apply_head_camera_override is not None:
            ep_z = head_camera_z_schedule[min(succ_seed, len(head_camera_z_schedule) - 1)]
            print(f"[head_camera sweep] episode {succ_seed}: z={ep_z:.4f}")
            apply_head_camera_override(ep_z)

        # Expert check: only seeds whose scripted demo succeeds are evaluated.
        setup_ok = False
        try:
            seed_everything(now_seed)
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
            setup_ok = True
            consecutive_setup_errors = 0
            episode_info = TASK_ENV.play_once()
            TASK_ENV.close_env()
        except UnStableError:
            TASK_ENV.close_env()
            now_seed += 1
            args["render_freq"] = render_freq
            continue
        except Exception as e:
            print(f"Error: {e}")
            print(traceback.format_exc())
            TASK_ENV.close_env()
            now_seed += 1
            args["render_freq"] = render_freq
            # Expert failures inside play_once are normal: for some task/embodiment
            # pairs (e.g. ARX turn_switch) only ~1 seed in 1000 yields a valid demo.
            # setup_demo failing on every seed instead means the simulator itself is
            # broken (e.g. a planner that failed to build); stop instead of looping.
            if not setup_ok:
                consecutive_setup_errors += 1
                if consecutive_setup_errors >= MAX_CONSECUTIVE_SETUP_ERRORS:
                    raise RuntimeError(
                        f"setup_demo failed {consecutive_setup_errors} times in a row, last: {e}") from e
            continue

        if TASK_ENV.plan_success and TASK_ENV.check_success():
            succ_seed += 1
            suc_test_seed_list.append(now_seed)
        else:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        # Setup for rollout
        try:
            seed_everything(now_seed)
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        except Exception:
            succ_seed -= 1
            if suc_test_seed_list and suc_test_seed_list[-1] == now_seed:
                suc_test_seed_list.pop()
            TASK_ENV.close_env()
            now_seed += 1
            continue

        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
        instruction = np.random.choice(results[0][instruction_type])
        TASK_ENV.set_instruction(instruction=instruction)

        episode_frames = []
        model_video_frames = []
        succ = False
        model.reset()
        camera_params_all_steps = []
        episode_endposes = []  # [16] fake actions built from observation endpose, for video annotation

        pbar = tqdm(total=TASK_ENV.step_lim, desc=f"ep{now_id}", unit="step", dynamic_ncols=True)
        prev_cnt = 0

        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            need_obs = bool(model.should_request_observation())
            pbar.update(TASK_ENV.take_action_cnt - prev_cnt)
            prev_cnt = TASK_ENV.take_action_cnt

            observation = None
            if need_obs:
                observation = TASK_ENV.get_obs()

                # Save camera parameters
                if video_save_dir is not None:
                    camera_names = ["head_camera", "left_camera", "right_camera"]
                    step_params = {"step": TASK_ENV.take_action_cnt, "env1": {}}
                    for cam_name in camera_names:
                        cam_data = observation["observation"][cam_name]
                        step_params["env1"][cam_name] = {
                            "intrinsic_cv": cam_data["intrinsic_cv"].tolist() if hasattr(cam_data["intrinsic_cv"], "tolist") else cam_data["intrinsic_cv"],
                            "extrinsic_cv": cam_data["extrinsic_cv"].tolist() if hasattr(cam_data["extrinsic_cv"], "tolist") else cam_data["extrinsic_cv"],
                            "cam2world_gl": cam_data["cam2world_gl"].tolist() if hasattr(cam_data["cam2world_gl"], "tolist") else cam_data["cam2world_gl"],
                        }
                    camera_params_all_steps.append(step_params)
                    cam_params_path = Path(video_save_dir) / f"camera_params_seed-{now_seed}.json"
                    with open(cam_params_path, "w", encoding="utf-8") as f:
                        json.dump(camera_params_all_steps, f, indent=2, ensure_ascii=False)

                # Collect endpose as fake action for video annotation
                endpose_data = observation.get("endpose", {})
                if endpose_data:
                    left_ep = np.asarray(endpose_data.get("left_endpose", [0]*7), dtype=np.float32)
                    left_grip = float(endpose_data.get("left_gripper", 0))
                    right_ep = np.asarray(endpose_data.get("right_endpose", [0]*7), dtype=np.float32)
                    right_grip = float(endpose_data.get("right_gripper", 0))
                    fake_action = np.concatenate([left_ep, [left_grip], right_ep, [right_grip]])
                    episode_endposes.append(fake_action)

                # Build episode frame for video
                if video_save_dir is not None:
                    obs_dict = observation["observation"]
                    head_rgb = obs_dict["head_camera"]["rgb"]
                    left_rgb = obs_dict["left_camera"]["rgb"]
                    right_rgb = obs_dict["right_camera"]["rgb"]
                    third_rgb = observation.get("third_view_rgb")

                    cell_h, cell_w = head_rgb.shape[0], head_rgb.shape[1]

                    def _resize_to(img, h, w):
                        if img.shape[0] == h and img.shape[1] == w:
                            return img
                        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

                    third_cell = _resize_to(third_rgb, cell_h, cell_w) if third_rgb is not None \
                        else np.zeros((cell_h, cell_w, 3), dtype=head_rgb.dtype)
                    row0 = np.concatenate([head_rgb, third_cell], axis=1)
                    row1 = np.concatenate([
                        _resize_to(left_rgb, cell_h, cell_w),
                        _resize_to(right_rgb, cell_h, cell_w),
                    ], axis=1)
                    combined = np.concatenate([row0, row1], axis=0)

                    episode_frames.append(combined.copy())

            # Execute policy step
            model.step(TASK_ENV, observation)

            # Collect model video frames
            step_video = model._last_video_frames
            model._last_video_frames = None

            if step_video is not None:
                n_video_keep = model.replan_steps // 4 + 1
                trimmed_video = step_video[:n_video_keep]
                if len(model_video_frames) > 0:
                    kept = trimmed_video[1:]
                else:
                    kept = trimmed_video
                if kept:
                    first_frame = np.array(kept[0])
                    border = 3
                    first_frame[:border, :] = [255, 0, 0]
                    first_frame[-border:, :] = [255, 0, 0]
                    first_frame[:, :border] = [255, 0, 0]
                    first_frame[:, -border:] = [255, 0, 0]
                    kept[0] = Image.fromarray(first_frame)
                model_video_frames.extend(kept)

            if TASK_ENV.eval_success:
                succ = True
                pbar.update(TASK_ENV.take_action_cnt - prev_cnt)
                break

        pbar.update(TASK_ENV.take_action_cnt - prev_cnt)
        pbar.set_postfix(success=succ)
        pbar.close()

        # Save videos
        if video_save_dir is not None and episode_frames:
            is_randomized = "randomized" in str(args["task_config"]).lower()
            episode_idx = TASK_ENV.test_num
            video_path = (
                Path(video_save_dir)
                / f"episode{episode_idx}_seed-{now_seed}_randomized-{str(is_randomized).lower()}_success-{str(succ).lower()}.mp4"
            )
            imageio.mimsave(str(video_path), episode_frames, fps=30)

            if model_video_frames:
                model_video_path = (
                    Path(video_save_dir)
                    / f"episode{episode_idx}_seed-{now_seed}_randomized-{str(is_randomized).lower()}_success-{str(succ).lower()}-video.mp4"
                )
                model_frames_np = [np.array(f) for f in model_video_frames]
                # Annotate with gripper overlay (current pose, not action target)
                if episode_endposes and camera_params_all_steps:
                    head_cam = camera_params_all_steps[0]["env1"].get("head_camera", {})
                    _K = np.array(head_cam.get("intrinsic_cv"), dtype=np.float64) if "intrinsic_cv" in head_cam else None
                    _E = np.array(head_cam.get("extrinsic_cv"), dtype=np.float64) if "extrinsic_cv" in head_cam else None
                    if _K is not None and _E is not None:
                        model_frames_np = annotate_model_video_with_gripper(
                            model_frames_np,
                            all_executed_actions=episode_endposes,
                            camera_intrinsic=_K,
                            camera_extrinsic=_E,
                            camera_raw_size_wh=(320, 240),
                            action_video_freq_ratio=1,
                            arms=["left", "right"],
                        )
                imageio.mimsave(str(model_video_path), model_frames_np, fps=10)

            # Save action correction visualization
            if model._correction_vis_frames:
                correction_video_path = (
                    Path(video_save_dir)
                    / f"episode{episode_idx}_seed-{now_seed}_randomized-{str(is_randomized).lower()}_success-{str(succ).lower()}-correction.mp4"
                )
                imageio.mimsave(str(correction_video_path), model._correction_vis_frames, fps=10)

            # Save compare video: [predicted_head | obs_head_with_keypoints]
            if model.compare_frames:
                compare_video_path = (
                    Path(video_save_dir)
                    / f"episode{episode_idx}_seed-{now_seed}_randomized-{str(is_randomized).lower()}_success-{str(succ).lower()}-compare.mp4"
                )
                imageio.mimsave(str(compare_video_path), model.compare_frames, fps=10)

            # Save all executed actions as npy
            if model._episode_actions:
                actions_array = np.stack(model._episode_actions)  # [T, D]
                actions_path = (
                    Path(video_save_dir)
                    / f"episode{episode_idx}_seed-{now_seed}_actions.npy"
                )
                np.save(str(actions_path), actions_array)

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))
        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()
        TASK_ENV.test_num += 1

        print(
            f"\033[93m{task_name}\033[0m | "
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => "
            f"\033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, "
            f"current seed: \033[90m{now_seed}\033[0m\n"
        )
        now_seed += 1

    return now_seed, TASK_ENV.suc


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(cli_args):
    eval_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_name = cli_args.task_name
    task_config = cli_args.task_config
    instruction_type = cli_args.instruction_type
    eval_num_episodes = cli_args.eval_num_episodes

    args = _load_task_args(task_name, task_config)
    args["eval_video_log"] = False
    args["eval_video_save_dir"] = None

    # Per-episode head camera sweep (set below when --head_camera_z_begin is given)
    head_camera_z_schedule = None
    apply_head_camera_override = None

    # Override the head camera position/angle if --head_camera_z is given (otherwise the
    # task config's camera is used unchanged). The pitch is computed so the table far edge
    # sits at the top of the image, offset by the visible margin (positive = see further out).
    if cli_args.head_camera_z is not None:
        # Table geometry in eval env (RoboTwin create_table_and_wall / create_table):
        #   table surface z = 0.74, width (y) = 0.7 -> far edge at y = +0.35
        # These are fixed constants when random_table_height = 0 (demo_clean).
        TABLE_SURFACE_Z = 0.74
        TABLE_FAR_EDGE_Y = 0.35

        # Base head camera (demo_clean, aloha-agilex): position y=-0.45, z=1.35,
        # forward=[0,0.6,-0.8]. Its top-edge sightline hits the table at
        # y ~= 0.433, i.e. an equivalent margin of ~0.083. Used as the z=BASE_Z
        # anchor for --margin_linear blending so that z=BASE_Z reproduces base.
        BASE_Z = 1.35
        BASE_MARGIN = 0.083

        def compute_effective_margin(cam_z):
            """Effective visible margin, optionally blended via --margin_linear.

            When margin_linear > 0, the margin ramps with |cam_z - BASE_Z|:
              - |dz| < margin_linear: linearly from BASE_MARGIN (at z=BASE_Z, i.e.
                the base demo_clean framing) down to head_camera_visible_margin
                (reached at |dz| == margin_linear)
              - |dz| >= margin_linear: held at head_camera_visible_margin
            When margin_linear <= 0 (or cam_z is None), use the fixed value.
            """
            target = cli_args.head_camera_visible_margin
            if cli_args.margin_linear > 0 and cam_z is not None:
                dz = abs(cam_z - BASE_Z)
                if dz < cli_args.margin_linear:
                    frac = dz / cli_args.margin_linear  # 0 at z=BASE_Z, 1 at boundary
                    return BASE_MARGIN + frac * (target - BASE_MARGIN)
            return target

        # Head camera vertical FOV (full angle) from camera config
        with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as _f:
            _cam_cfg = yaml.load(_f.read(), Loader=yaml.FullLoader)
        _fovy = float(_cam_cfg[args["camera"]["head_camera_type"]]["fovy"])

        def compute_auto_pitch(cam_y, cam_z, margin):
            """Pitch (deg below horizontal) so that the operating plane out to
            (far_edge + margin) meters stays visible: the top edge of the image
            points at (y = far_edge + margin, z = table_surface). Larger margin
            means seeing further out, hence a smaller (less steep) pitch."""
            horiz = (TABLE_FAR_EDGE_Y + margin) - cam_y
            top_edge_angle = math.degrees(math.atan2(cam_z - TABLE_SURFACE_Z, horiz))
            return top_edge_angle + _fovy / 2.0

        # --- Auto camera pull-back (--head_camera_back) -----------------------
        # Slant range = distance from the camera to the table anchor point (the
        # spot the image top edge is aimed at). It governs how large objects
        # appear and how strong the perspective is, so holding it constant keeps
        # the framing scale. Lowering the camera shortens it, which is what makes
        # the visible area feel cramped; pulling the camera back restores it.
        BASE_CAM_Y = -0.45  # base head camera y in the embodiment config

        def slant_dist(cam_y, cam_z, margin):
            return math.hypot((TABLE_FAR_EDGE_Y + margin) - cam_y,
                              cam_z - TABLE_SURFACE_Z)

        # Reference range: from the base camera (y=-0.45, z=1.35) to the table far edge.
        _ref_dist = slant_dist(BASE_CAM_Y, BASE_Z, 0.0)

        def solve_back(cam_z, margin):
            """Meters to pull the camera back so the slant range matches the reference.

            Returns 0 when the range already meets or exceeds the reference, so the
            camera is never moved closer in. The test is on the actual distance
            rather than `cam_z < BASE_Z`, so it stays correct whatever the margin
            settings do to the anchor position.
            """
            cur = slant_dist(BASE_CAM_Y, cam_z, margin)
            if cur >= _ref_dist:
                return 0.0
            # Range grows monotonically with pull-back, so invert directly:
            #   hypot(anchor_y - (BASE_CAM_Y - back), cam_z - table_z) == _ref_dist
            dz = cam_z - TABLE_SURFACE_Z
            horiz_sq = _ref_dist ** 2 - dz ** 2
            if horiz_sq <= 0:
                return 0.0
            horiz_needed = math.sqrt(horiz_sq)
            horiz_cur = (TABLE_FAR_EDGE_Y + margin) - BASE_CAM_Y
            return max(0.0, horiz_needed - horiz_cur)

        _enable_back = parse_bool(cli_args.head_camera_back)

        # Native y of each head_camera, captured before any override so that
        # re-applying per episode stays idempotent (pull-back writes an absolute
        # y rather than subtracting from the previous episode's value).
        _native_cam_y = {}
        for config_key in ["left_embodiment_config", "right_embodiment_config"]:
            for cam in args[config_key]["static_camera_list"]:
                if cam["name"] == "head_camera":
                    _native_cam_y[id(cam)] = float(cam["position"][1])

        def apply_head_camera_override(cam_z):
            """Point every head_camera at the table for the given height.

            Safe to call once per episode: y is restored from the native value
            before the pull-back is re-applied, so repeated calls do not drift.
            Pass cam_z=None to keep each camera's own height.
            """
            margin = compute_effective_margin(
                cam_z if cam_z is not None else cli_args.head_camera_z)
            resolved_pitch = None
            resolved_y = None
            resolved_back = 0.0
            for config_key in ["left_embodiment_config", "right_embodiment_config"]:
                for cam in args[config_key]["static_camera_list"]:
                    if cam["name"] != "head_camera":
                        continue
                    if cam_z is not None:
                        cam["position"][2] = cam_z
                    cam["position"][1] = _native_cam_y[id(cam)]
                    # Pull back before solving the pitch, so compute_auto_pitch
                    # works from the new distance and the image top edge stays
                    # anchored at far_edge + margin.
                    if _enable_back:
                        resolved_back = solve_back(float(cam["position"][2]), margin)
                        cam["position"][1] -= resolved_back
                    pitch_deg = compute_auto_pitch(
                        float(cam["position"][1]), float(cam["position"][2]), margin)
                    pr = math.radians(pitch_deg)
                    cam["forward"] = [0, math.cos(pr), -math.sin(pr)]
                    resolved_pitch = pitch_deg
                    resolved_y = float(cam["position"][1])
            back_msg = (f"back={resolved_back:.4f} (y={resolved_y:.4f}, ref_dist={_ref_dist:.4f})"
                        if _enable_back else "back=off")
            print(f"[head_camera override] z={cam_z}, {back_msg}, "
                  f"margin={margin:.4f} "
                  f"(target={cli_args.head_camera_visible_margin}, "
                  f"linear={cli_args.margin_linear}), "
                  f"resolved_pitch={resolved_pitch:.4f} deg")
            return resolved_pitch

        # Sweep the camera height across episodes when --head_camera_z_begin is set:
        # episode i of N gets z = begin + (i+1)/N * (head_camera_z - begin), i.e. the
        # half-open range (begin, head_camera_z]. Applied per episode in eval_policy.
        if (cli_args.head_camera_z_begin is not None
                and cli_args.head_camera_z is not None):
            head_camera_z_schedule = [
                cli_args.head_camera_z_begin
                + (i + 1) / eval_num_episodes
                * (cli_args.head_camera_z - cli_args.head_camera_z_begin)
                for i in range(eval_num_episodes)
            ]
            print(f"[head_camera override] z sweep over {eval_num_episodes} episodes: "
                  f"({cli_args.head_camera_z_begin} -> {cli_args.head_camera_z}] = "
                  f"{[round(v, 4) for v in head_camera_z_schedule]}")
        else:
            head_camera_z_schedule = None
            apply_head_camera_override(cli_args.head_camera_z)

    # Determine save directory (resolve relative paths against PROJECT_ROOT, not RoboTwin cwd)
    if cli_args.eval_output_dir:
        save_dir = Path(cli_args.eval_output_dir)
        if not save_dir.is_absolute():
            save_dir = PROJECT_ROOT / save_dir
    else:
        save_dir = PROJECT_ROOT / f"eval_result/{task_name}/client/{task_config}/{eval_ts}"
    save_dir.mkdir(parents=True, exist_ok=True)

    seed = cli_args.seed
    seed_everything(seed)
    TASK_ENV = class_decorator(task_name)

    # Create remote policy
    model = WorldActionRobotWinPolicy(
        server_urls=cli_args.server_url.split(","),
        num_inference_steps=cli_args.num_inference_steps,
        seed=cli_args.seed,
        action_correction=parse_bool(cli_args.action_correction),
        action_correction_scale=cli_args.action_correction_scale,
        action_correction_threshold=cli_args.action_correction_threshold,
        action_correction_max_tilt=cli_args.action_correction_max_tilt,
        action_correction_scale_min=cli_args.action_correction_scale_min,
        action_correction_dist_thresh=cli_args.action_correction_dist_thresh,
        idm_server_url=cli_args.idm_server_url,
        idm_num_inference_steps=cli_args.idm_num_inference_steps,
    )

    st_seed = 100000 * (1 + seed)
    st_seed, suc_num = eval_policy(
        task_name, TASK_ENV, args, model, st_seed,
        test_num=eval_num_episodes,
        video_save_dir=save_dir,
        instruction_type=instruction_type,
        head_camera_z_schedule=head_camera_z_schedule,
        apply_head_camera_override=apply_head_camera_override,
    )

    # Save results
    result_suffix = _result_suffix_from_task_config(task_config)
    file_path = os.path.join(save_dir, f"_result_{result_suffix}.txt")
    with open(file_path, "w") as file:
        file.write(f"Timestamp: {eval_ts}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        file.write(str(suc_num / eval_num_episodes))

    results_root = Path(os.path.dirname(save_dir))
    perc_file = results_root / "perc.json"
    append_json_line({
        task_name: round(float(TASK_ENV.suc / TASK_ENV.test_num * 100), 4)
    }, perc_file)

    print(f"Results saved to {file_path} and {perc_file}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RoboTwin evaluation with the remote CrossWAM policy")
    parser.add_argument("--server_url", type=str, required=True,
                        help="URL(s) of the WAM inference server (comma-separated for multiple replicas)")
    parser.add_argument("--task_name", type=str, required=True,
                        help="RoboTwin task name (e.g. click_alarmclock)")
    parser.add_argument("--task_config", type=str, required=True,
                        help="RoboTwin task config name (e.g. demo_clean_aloha)")
    parser.add_argument("--robotwin_root", type=str, default=None,
                        help="RoboTwin checkout (default: $ROBOTWIN_ROOT)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Policy seed; the episode seeds start at 100000 * (1 + seed)")
    parser.add_argument("--eval_num_episodes", type=int, default=100)
    parser.add_argument("--instruction_type", type=str, default="unseen")
    parser.add_argument("--num_inference_steps", type=int, default=10,
                        help="Denoising steps of the WAM")
    parser.add_argument("--eval_output_dir", type=str, default=None,
                        help="Output directory (relative paths are resolved against the repository root)")
    parser.add_argument("--action_correction", type=str, default="false",
                        help="Correct the pending actions with the refiner server (true/false)")
    parser.add_argument("--action_correction_scale", type=float, default=1.0)
    parser.add_argument("--action_correction_threshold", type=float, default=0.05,
                        help="Skip correction if any xy delta exceeds this threshold (0=disabled)")
    parser.add_argument("--action_correction_max_tilt", type=float, default=30.0,
                        help="Only correct an arm whose gripper tilt from world-down is at "
                             "most this angle in degrees; skip correction when it exceeds it. "
                             "0 deg = pointing straight down, 90 deg = horizontal. tilt is in "
                             "[0, 180], so 360 disables the gate.")
    parser.add_argument("--action_correction_scale_min", type=float, default=0.2,
                        help="Adaptive correction: multiplier at zero head-camera offset.")
    parser.add_argument("--action_correction_dist_thresh", type=float, default=0.06,
                        help="Adaptive correction: head-camera offset (m) where the multiplier "
                             "reaches 1 and stays there. <=0 disables (fixed strength).")
    parser.add_argument("--idm_server_url", type=str, default=None,
                        help="URL(s) of the refiner (IDM) server (comma-separated for multiple replicas)")
    parser.add_argument("--idm_num_inference_steps", type=int, default=None,
                        help="Denoising steps for the IDM server. Defaults to --num_inference_steps.")
    parser.add_argument("--head_camera_z", type=float, default=None,
                        help="Override head camera Z position (height), e.g. 1.50")
    parser.add_argument("--head_camera_z_begin", type=float, default=None,
                        help="Sweep the head camera height across episodes instead of using a "
                             "single value: episode i of N gets z = begin + (i+1)/N * "
                             "(head_camera_z - begin), covering the half-open range "
                             "(head_camera_z_begin, head_camera_z]. E.g. begin=1.35, "
                             "head_camera_z=1.38, eval_num_episodes=10 gives 1.353 ... 1.38. "
                             "Requires head_camera_z; pitch and pull-back are re-solved per episode.")
    parser.add_argument("--head_camera_back", type=str, default="true",
                        help="Auto-pull the head camera backwards (away from the table) so the slant "
                             "range to the table anchor matches the one of the base camera (y=-0.45, "
                             "z=1.35) to the table far edge (y=0.35, z=0.74). Compensates the cramped "
                             "view you get when the camera is lowered. Never moves the camera closer "
                             "in: the pull-back is 0 whenever the range already meets the reference. "
                             "Pitch is re-solved for the new position. Only used with --head_camera_z.")
    parser.add_argument("--head_camera_visible_margin", type=float, default=0.0,
                        help="How far (meters) beyond the table far edge must stay visible. The image top "
                             "edge is aimed at y = far_edge + margin on the table plane, so a larger margin "
                             "sees further out and yields a smaller (less steep) pitch. Only used with "
                             "--head_camera_z.")
    parser.add_argument("--margin_linear", type=float, default=0.1,
                        help="If > 0, the effective visible margin is blended by |head_camera_z - 1.35|: "
                             "within this range (in meters) the margin ramps linearly from 0.083 (at "
                             "z=1.35, reproducing the base demo_clean framing) down to "
                             "head_camera_visible_margin, then stays at head_camera_visible_margin beyond "
                             "it. Requires head_camera_z.")
    cli_args = parser.parse_args()
    main(cli_args)
