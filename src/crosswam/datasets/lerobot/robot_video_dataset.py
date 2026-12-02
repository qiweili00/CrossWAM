import hashlib
import os
from typing import List, Optional

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from crosswam.utils import misc
from crosswam.utils.logging_config import get_logger
from ..dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import load_dataset_stats_from_json, save_dataset_stats_to_json

logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class RobotVideoDataset(torch.utils.data.Dataset):
    """RoboTwin LeRobot dataset -> WorldActionModel / Refiner training samples.

    Each sample holds `num_frames` consecutive frames; actions are taken at every frame and
    video frames every `action_video_freq_ratio` frames. Camera layout (`video`, [C, T, H, W] in
    [-1, 1]): with three cameras the head camera (256x320) is placed on top of the two wrist cameras
    (128x160 each, optionally center-cropped by `wrist_center_crop_ratio`); with one camera, the
    head camera alone. If `inpaint_image_subdir` is set, the inpainted head-camera video is
    returned as `inpaint_video` with the same layout. Actions/states are transformed and normalized
    by `processor`; the prompt embedding is read from `text_embedding_cache_dir`
    (see scripts/precompute_text_embeds.py).
    """

    def __init__(
        self,
        shape_meta,
        dataset_dirs: List[str],
        inpaint_image_subdir: Optional[str] = None,  # e.g. observation.inpaint_keypoint: also load <subdir>.<camera> videos
        num_frames=33,
        video_size=[384, 640],
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        override_instruction: Optional[str] = None,  # use this instruction for every sample
        wrist_center_crop_ratio: float = 1.0,  # center crop ratio for the left/right wrist cameras in (0, 1]; 1.0 means no crop
        wrist_center_crop_prob: float = 1.0,  # probability that a sample gets its wrist cameras center-cropped (when ratio < 1.0)
    ):
        self.is_training_set = is_training_set
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            inpaint_image_subdir=inpaint_image_subdir,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
        )
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio

        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"

        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.override_instruction = override_instruction
        assert 0.0 < wrist_center_crop_ratio <= 1.0, \
            f"wrist_center_crop_ratio must be in (0, 1], got {wrist_center_crop_ratio}"
        self.wrist_center_crop_ratio = wrist_center_crop_ratio
        assert 0.0 <= wrist_center_crop_prob <= 1.0, \
            f"wrist_center_crop_prob must be in [0, 1], got {wrist_center_crop_prob}"
        self.wrist_center_crop_prob = float(wrist_center_crop_prob)

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )

        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

    def __len__(self):
        return len(self.lerobot_dataset)

    @staticmethod
    def _resize(video: torch.Tensor, size) -> torch.Tensor:
        return transforms_F.resize(
            video,
            size=size,
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )

    def _get(self, idx):
        sample = self.lerobot_dataset[idx]

        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim], aligned with action

        image_is_pad = sample["image_is_pad"][self.video_sample_indices]

        video = sample["pixel_values"]  # [num_cameras, T, C, H, W] in [0, 1]
        video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
        num_cameras = video.shape[0]

        # Decide once per sample whether to center-crop the wrist cameras (and their inpainted
        # counterparts, so that both views of the sample stay aligned).
        do_wrist_crop = (
            self.wrist_center_crop_ratio < 1.0
            and (self.wrist_center_crop_prob >= 1.0
                 or torch.rand(()).item() < self.wrist_center_crop_prob)
        )

        # --- Camera tiling ---
        bottom = None
        cam_top = self._resize(video[0], [256, 320])  # [T_video, C, 256, 320]
        if num_cameras == 3:
            cam_left_raw = video[1]
            cam_right_raw = video[2]
            if do_wrist_crop:
                _, _, h, w = cam_left_raw.shape
                crop_h = max(1, int(round(h * self.wrist_center_crop_ratio)))
                crop_w = max(1, int(round(w * self.wrist_center_crop_ratio)))
                cam_left_raw = transforms_F.center_crop(cam_left_raw, [crop_h, crop_w])
                cam_right_raw = transforms_F.center_crop(cam_right_raw, [crop_h, crop_w])
            cam_left = self._resize(cam_left_raw, [128, 160])
            cam_right = self._resize(cam_right_raw, [128, 160])
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        else:
            assert num_cameras == 1, f"Expected 1 or 3 cameras, got {num_cameras}"
            video = cam_top  # [T_video, C, 256, 320]

        inpaint_video_out = None
        if "inpaint_pixel_values" in sample:
            # [num_inpaint_cameras, T, C, H, W] in [0, 1], cameras in shape_meta order. With one
            # inpainted camera (cam_high) the wrist row is taken from the original video.
            inp = sample["inpaint_pixel_values"][:, self.video_sample_indices, :, :, :]
            num_inp_cams = inp.shape[0]

            inpaint_cam_high = self._resize(inp[0], [256, 320])  # [T_video, C, 256, 320]
            if num_inp_cams >= 3:
                inpaint_left_raw = inp[1]
                inpaint_right_raw = inp[2]
                if do_wrist_crop:
                    _, _, h, w = inpaint_left_raw.shape
                    crop_h = max(1, int(round(h * self.wrist_center_crop_ratio)))
                    crop_w = max(1, int(round(w * self.wrist_center_crop_ratio)))
                    inpaint_left_raw = transforms_F.center_crop(inpaint_left_raw, [crop_h, crop_w])
                    inpaint_right_raw = transforms_F.center_crop(inpaint_right_raw, [crop_h, crop_w])
                inpaint_left = self._resize(inpaint_left_raw, [128, 160])
                inpaint_right = self._resize(inpaint_right_raw, [128, 160])
                inpaint_bottom = torch.cat([inpaint_left, inpaint_right], dim=-1)  # [T_video, C, 128, 320]
            else:
                inpaint_bottom = bottom

            if inpaint_bottom is not None:
                inpaint_video = torch.cat([inpaint_cam_high, inpaint_bottom], dim=-2)
            else:
                inpaint_video = inpaint_cam_high

            inpaint_video = self.resize_transform(inpaint_video)
            inpaint_video = self.crop_transform(inpaint_video)
            inpaint_video = self.normalize_transform(inpaint_video)  # [T_video, C, H, W]
            inpaint_video_out = inpaint_video.permute(1, 0, 2, 3)  # [C, T_video, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]
        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
            "load_img": torch.tensor(True),  # frames are always decoded; kept for batch-format compatibility
            # Path of the first configured camera's video (the refiner decodes its frames itself).
            "video_path": sample.get(
                f"{self.lerobot_dataset.image_meta[0]['lerobot_key']}_path", ""),
        }
        video_timestamps = []
        for k in sample:
            if k.endswith("_timesteps") and len(sample[k]) > len(video_timestamps):
                video_timestamps = sample[k]
        data["video_timestamps"] = video_timestamps

        if inpaint_video_out is not None:
            data["inpaint_video"] = inpaint_video_out

        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            logger.warning(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.", exc_info=True)
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data
