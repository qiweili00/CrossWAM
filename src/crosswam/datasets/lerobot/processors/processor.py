from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..utils.normalizer import LinearNormalizer, NormMode
from crosswam.utils.logging_config import get_logger

logger = get_logger(__name__)


class CrossWAMProcessor:
    """Turns a raw `BaseLerobotDataset` sample into model inputs.

    Images: per-camera transforms (`train_transforms` / `val_transforms`), stacked to
    `pixel_values` [num_cameras, T, C, H, W]; inpainted videos (if present) are processed the same
    way into `inpaint_pixel_values`. Actions/states: `action_state_transforms` (e.g. absolute ->
    relative xyz), zeroing of the delta dims of padded steps, normalization from dataset statistics,
    and concatenation of all action/state keys (`action_state_merger`).
    """

    def __init__(
        self,
        # keys
        shape_meta: Dict[str, Any],
        num_obs_steps: int,
        num_output_cameras: int,
        action_output_dim: int,
        proprio_output_dim: int,

        action_state_transforms: Optional[List[Any]],

        # action & state normalization
        use_stepwise_action_norm: bool,
        norm_default_mode: NormMode,
        norm_exception_mode: Dict[str, Dict[str, NormMode]],

        action_state_merger,

        # image transforms (list of callables applied to [T, C, H, W] uint8 frames)
        train_transforms: List[Any],
        val_transforms: List[Any],

        # per action key, which dims are deltas (zeroed on padded steps)
        delta_action_dim_mask: Optional[Dict[str, List[bool]]] = None,
    ):
        self.shape_meta = shape_meta
        self.num_obs_steps = num_obs_steps
        self.num_output_cameras = num_output_cameras
        self.action_output_dim = action_output_dim
        self.proprio_output_dim = proprio_output_dim

        # image
        self.train_transforms = train_transforms
        self.val_transforms = val_transforms

        self._is_train = None

        self.action_state_transforms = action_state_transforms
        self.action_state_merger = action_state_merger
        self.action_state_merger.set_shape_meta(self.shape_meta)

        self.use_stepwise_action_norm = use_stepwise_action_norm
        self.norm_default_mode = norm_default_mode
        self.norm_exception_mode = norm_exception_mode
        self._normalizer = None

        if delta_action_dim_mask is None:
            self.delta_action_dim_mask = None
        else:
            action_meta = self.shape_meta["action"]
            expected_keys = [m["key"] for m in action_meta]
            provided_keys = list(delta_action_dim_mask.keys())
            if set(provided_keys) != set(expected_keys):
                raise ValueError(
                    f"`delta_action_dim_mask` keys mismatch. Expected {expected_keys}, got {provided_keys}."
                )

            self.delta_action_dim_mask = {}
            for meta in action_meta:
                key = meta["key"]
                expected_dim = meta["shape"]
                mask = delta_action_dim_mask[key]
                if len(mask) != expected_dim:
                    raise ValueError(
                        f"`delta_action_dim_mask[{key}]` length must be {expected_dim}, got {len(mask)}."
                    )
                self.delta_action_dim_mask[key] = torch.as_tensor(mask, dtype=torch.bool)

    @property
    def is_train(self):
        if self._is_train is None:
            raise ValueError("is_train has not been set. Please call train() and eval() first.")
        return self._is_train

    @property
    def normalizer(self) -> LinearNormalizer:
        if self._normalizer is None:
            raise ValueError("normalizer has not been set. Please call set_normalizer_from_stats() first.")
        return self._normalizer

    def train(self):
        self._is_train = True
        return self

    def eval(self):
        self._is_train = False
        return self

    def set_normalizer_from_stats(self, dataset_stats: Dict[str, Any] = None):
        self._normalizer = LinearNormalizer(
            use_stepwise_action_norm=self.use_stepwise_action_norm,
            shape_meta=self.shape_meta,
            default_mode=self.norm_default_mode,
            exception_mode=self.norm_exception_mode,
            stats=dataset_stats,
        )

    def augment_instruction(self, data: Dict[str, Any]) -> str:
        """Return the task instruction of a lerobot sample."""
        # Unused draw, kept so that the numpy random stream (used by the data-loading retries)
        # stays identical to the one the released models were trained with.
        np.random.rand()
        return data["task"]

    def action_state_transform(self, batch):
        if "action" in batch:
            for meta in self.shape_meta["action"]:
                k, meta_shape = meta["key"], meta["raw_shape"]
                actual_shape = batch["action"][k].shape[-1]
                assert actual_shape == meta_shape, \
                    f"Action key {k} actual raw shape {actual_shape} mismatch with meta raw shape {meta_shape}."

        for meta in self.shape_meta["state"]:
            k, meta_shape = meta["key"], meta["raw_shape"]
            actual_shape = batch["state"][k].shape[-1]
            assert actual_shape == meta_shape, \
                f"State key {k} actual raw shape {actual_shape} mismatch with meta raw shape {meta_shape}."

        if self.action_state_transforms is not None:
            for trans in self.action_state_transforms:
                batch = trans.forward(batch)

        if "action" in batch:
            for meta in self.shape_meta["action"]:
                k, meta_shape = meta["key"], meta["shape"]
                actual_shape = batch["action"][k].shape[-1]
                assert actual_shape == meta_shape, \
                    f"Action key {k} actual transformed shape {actual_shape} mismatch with meta shape {meta_shape}."

        for meta in self.shape_meta["state"]:
            k, meta_shape = meta["key"], meta["shape"]
            actual_shape = batch["state"][k].shape[-1]
            assert actual_shape == meta_shape, \
                f"State key {k} actual transformed shape {actual_shape} mismatch with meta raw shape {meta_shape}."

        return batch

    def preprocess(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Preprocess a raw sample for the model.

        Args:
            data: Dict[str, Any], sample from `BaseLerobotDataset.__getitem__`:
                - "task": str, task instruction
                - "action": Dict[str, torch.Tensor] -> [action_horizon, action_dim]
                - "state": Dict[str, torch.Tensor] -> [num_obs_steps, state_dim]
                - "images": Dict[str, torch.Tensor] -> [num_obs_steps, C, H, W] (uint8)
                - "inpaint_pixel_values": Optional, Dict[str, torch.Tensor] -> [num_obs_steps, C, H, W] in [0, 1]
                - "action_is_pad": torch.Tensor -> [action_horizon,]
                - "state_is_pad": torch.Tensor -> [num_obs_steps,]
                - "image_is_pad": torch.Tensor -> [num_obs_steps,]
                - "idx": int, sample index

        Returns:
            Sample: Dict[str, Any]:
                - "instruction": str
                - "pixel_values": torch.Tensor -> [num_output_cameras, num_obs_steps, C, H, W]
                - "inpaint_pixel_values": Optional, torch.Tensor -> [num_inpaint_cameras, num_obs_steps, C, H, W]
                - "image_is_pad": torch.Tensor -> [num_obs_steps,]
                - "action": torch.Tensor -> [action_horizon, action_dim]
                - "action_is_pad": torch.Tensor -> [action_horizon,]
                - "action_dim_is_pad": torch.Tensor -> [action_dim,]
                - "proprio": torch.Tensor -> [num_obs_steps, proprio_dim]
                - "proprio_is_pad": torch.Tensor -> [num_obs_steps,]
                - "proprio_dim_is_pad": torch.Tensor -> [proprio_dim,]
                - "idx": int, sample index
        """
        sample = {}
        transforms = self.train_transforms if self.is_train else self.val_transforms

        # 1. instruction
        sample["instruction"] = self.augment_instruction(data)
        sample["image_is_pad"] = data["image_is_pad"]

        # 2. image
        processed_images = []
        for meta in self.shape_meta["images"]:
            key, shape = meta["key"], meta["shape"]
            image = data["images"][key]  # [num_obs_steps, C, H, W]
            assert image.ndim == 4, f"Expected 4 dimensions (num_obs_steps, C, H, W), got shape {image.shape}"

            for trans in transforms:
                image = trans(image)

            meta_shape = [self.num_obs_steps] + shape
            assert image.shape == meta_shape, \
                f"Expected shape {meta_shape}, got {image.shape} after transforms for key {key}"

            processed_images.append(image)
        pixel_values = torch.stack(processed_images, dim=0) # [num_input_cameras, T, C, H, W]

        # 2b. inpainted videos: stacked like pixel_values, cameras in shape_meta["images"] order;
        # cameras without an inpainted video are skipped (head-only inpaint -> [1, T, C, H, W]).
        if "inpaint_pixel_values" in data:
            inpaint_map = data["inpaint_pixel_values"]
            processed_inpaint = []
            for meta in self.shape_meta["images"]:
                key = meta["key"]
                inp_video = inpaint_map.get(key)
                if inp_video is None:
                    continue
                assert inp_video.ndim == 4, \
                    f"Expected inpaint 4 dims (num_obs_steps, C, H, W), got shape {inp_video.shape}"
                # Decoded frames are float in [0, 1]; convert to uint8 like the RGB frames
                # (BaseLerobotDataset._get_image) so the shared transforms apply identically.
                if inp_video.dtype != torch.uint8:
                    inp_video = (inp_video * 255).to(torch.uint8)
                for trans in transforms:
                    inp_video = trans(inp_video)
                processed_inpaint.append(inp_video)
            if len(processed_inpaint) > 0:
                sample["inpaint_pixel_values"] = torch.stack(processed_inpaint, dim=0)  # [num_inpaint_cameras, T, C, H, W]

        if self.num_output_cameras > pixel_values.shape[0]:
            out = torch.zeros((self.num_output_cameras,) + pixel_values.shape[1:], device=pixel_values.device, dtype=pixel_values.dtype)
            out[0: pixel_values.shape[0]] = pixel_values
            sample["pixel_values"] = out
        elif self.num_output_cameras < pixel_values.shape[0]:
            logger.warning(f"num_output_cameras {self.num_output_cameras} is less than the number of cameras in data {pixel_values.shape[0]}, "
                           f"truncating the input to the first {self.num_output_cameras} cameras.")
            sample["pixel_values"] = pixel_values[:self.num_output_cameras]
        else:
            sample["pixel_values"] = pixel_values

        # 3. action & state
        data = self.action_state_transform(data)
        # Zero out delta dimensions for padded timesteps (after transform so dims match)
        if "action" in data and self.delta_action_dim_mask is not None:
            action_is_pad = torch.as_tensor(data["action_is_pad"], dtype=torch.bool)
            if bool(action_is_pad.any().item()):
                for key, dim_mask in self.delta_action_dim_mask.items():
                    cur_action = data["action"][key]
                    cur_action_is_pad = action_is_pad.to(device=cur_action.device)
                    cur_dim_mask = dim_mask.to(device=cur_action.device)
                    pad_delta_mask = cur_action_is_pad.unsqueeze(1) & cur_dim_mask.unsqueeze(0)
                    cur_action[pad_delta_mask] = 0.0
        data = self.normalizer.forward(data)
        data = self.action_state_merger.forward(data)

        if "action" in data:
            sample["action"] = data["action"] # [action_horizon, action_dim]
            sample["action_is_pad"] = data["action_is_pad"] # [action_horizon,]
            sample["action_dim_is_pad"] = data["action_dim_is_pad"] # [action_dim,]
            assert sample["action"].shape[-1] == self.action_output_dim
            if "action_projection_invalid" in data:
                sample["action_projection_invalid"] = data["action_projection_invalid"]

        sample["proprio"] = data["state"] # [num_obs_steps, proprio_dim]
        sample["proprio_is_pad"] = data["state_is_pad"] # [num_obs_steps,]
        sample["proprio_dim_is_pad"] = data["state_dim_is_pad"] # [proprio_dim,]
        assert sample["proprio"].shape[-1] == self.proprio_output_dim

        sample["idx"] = data["idx"]

        return sample
