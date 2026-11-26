"""CrossWAM two-frame refiner: a latent inverse dynamics model (IDM).

The Wan2.2 video DiT is used as a feature extractor (timestep 0, no video denoising) on the
latents of two frames, frame t and frame t+k, concatenated along time. The ActionDiT, joined to
it by MoT attention, predicts the action that moves the robot from frame t to frame t+k with flow
matching. At evaluation, frame t is the observation with end-effector keypoints drawn and frame
t+k is a frame of the world-action model's predicted (inpainted-keypoint) video; the predicted
action is used to correct the world-action model's action chunk.
"""

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from crosswam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .wan_video_dit import WanVideoDiT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


def _swap_video_key(path: str, video_key: str) -> str:
    """Point a LeRobot video path at a different video key.

    The layout is ``videos/chunk-XXX/<video_key>/episode_YYYYYY.mp4``, so the key is the parent
    directory of the file.
    """
    parts = path.rsplit("/", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Cannot locate the video-key directory in {path!r}; expected "
            f".../<video_key>/episode_*.mp4")
    return_path = f"{parts[0]}/{video_key}/{parts[2]}"
    return return_path


class FastWAMLIDM(nn.Module):
    """Two-frame refiner (latent IDM) built from the world-action model's experts.

    - the VAE encodes frame t and frame t+k independently; the latents are concatenated along
      time -> [B, C, 2, H', W']
    - the video DiT runs as a feature extractor (timestep 0, full attention over both frames)
    - the action expert attends to all video tokens and predicts the action (flow matching on
      the action only; there is no video loss)
    """

    def __init__(
        self,
        video_expert: WanVideoDiT,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_action: float = 1.0,
        video_key_t: str = "observation.images_keypoint.cam_high",
        video_key_tk: str = "observation.inpaint_keypoint.cam_high",
        frame_gap: int = 4,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot
        self.video_key_t = video_key_t
        self.video_key_tk = video_key_tk
        self.frame_gap = frame_gap

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        # The refiner does not use proprioception; the encoder is kept (if proprio_dim is set) so
        # that parameter initialization and the checkpoint format match the released model.
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.device = device
        self.torch_dtype = torch_dtype
        self.loss_lambda_action = float(loss_lambda_action)
        # Data processor, set by the trainer (`set_processor`); its action normalizer is used to
        # build the reversed (frame t+k -> frame t) training targets in physical units.
        self._processor = None

        # Action scheduler (flow matching)
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            shift=float(action_train_shift),
            num_train_timesteps=int(action_num_train_timesteps),
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            shift=float(action_infer_shift),
            num_train_timesteps=int(action_num_train_timesteps),
        )

    def set_processor(self, processor):
        """Store the data processor (its action normalizer is used by `_build_reverse_action`)."""
        self._processor = processor

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        return self

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_action: float = 1.0,
        video_key_t: str = "observation.images_keypoint.cam_high",
        video_key_tk: str = "observation.inpaint_keypoint.cam_high",
        frame_gap: int = 4,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_action=loss_lambda_action,
            video_key_t=video_key_t,
            video_key_tk=video_key_tk,
            frame_gap=frame_gap,
        )
        return model

    def _build_mot_attention_mask(
        self, video_seq_len, action_seq_len, video_tokens_per_frame, device
    ):
        """Build attention mask for MoT: action attends to all video tokens."""
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)
        # video -> video (full attention, only 2 frames)
        mask[:video_seq_len, :video_seq_len] = True
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        # action -> all video (both frames)
        mask[video_seq_len:, :video_seq_len] = True
        return mask

    def build_inputs(self, sample, tiled: bool = False):
        """Build the frame-pair training batch.

        For each sample and each gap g in `range(0, T - 1, frame_gap)` (T = number of video
        timestamps), two pairs are created: forward (frame t at index 0 -> frame t+k at index g)
        and reverse (frame t at index g -> frame t+k at index 0), so the effective batch size is
        B * N_gaps * 2. Frame t is read from `video_key_t`, frame t+k from `video_key_tk`. The
        target is the single action step at index g (reversed for the reverse pair), repeated over
        the action horizon.
        """
        from crosswam.datasets.lerobot.lerobot.datasets.video_utils import decode_video_frames

        video_paths = sample.get("video_path", None)
        video_timestamps = sample.get("video_timestamps", None)
        if (video_paths is None or video_timestamps is None or len(video_paths) == 0
                or any(p == "" for p in video_paths)):
            raise ValueError("The refiner needs `video_path` and `video_timestamps` in the batch.")

        video_key_t = self.video_key_t
        video_key_tk = self.video_key_tk
        frame_gap = self.frame_gap

        num_timestamps = len(video_timestamps)
        gap_indices = list(range(0, num_timestamps - 1, frame_gap))
        N_gaps = len(gap_indices)

        all_latents_t = []
        all_latents_tk = []
        for i, path in enumerate(video_paths):
            path_t = _swap_video_key(path, video_key_t)
            path_tk = _swap_video_key(path, video_key_tk)
            for p in (path_t, path_tk):
                if not os.path.exists(p):
                    raise FileNotFoundError(
                        f"Refiner frame-pair video not found: {p}. Check "
                        f"model.video_key_t / model.video_key_tk.")

            # Timestamp of index 0
            ts_val_t = video_timestamps[0]
            if isinstance(ts_val_t, torch.Tensor):
                ts_0 = [float(ts_val_t[i].item())]
            else:
                ts_0 = [float(ts_val_t)]

            # Timestamps of all gap indices
            ts_gap_list = []
            for gap in gap_indices:
                raw_idx = min(gap, len(video_timestamps) - 1)
                ts_val = video_timestamps[raw_idx]
                if isinstance(ts_val, torch.Tensor):
                    ts_gap_list.append(float(ts_val[i].item()))
                else:
                    ts_gap_list.append(float(ts_val))

            # Decode all needed frames with one call per video: [ts_0] + ts_gap_list
            all_ts = ts_0 + ts_gap_list
            frames_t_all = decode_video_frames(path_t, all_ts, 1.0 / 15.0, "pyav")
            frames_tk_all = decode_video_frames(path_tk, all_ts, 1.0 / 15.0, "pyav")

            # Order: [path_t@0, path_tk@0, path_tk@gap_0..gap_n, path_t@gap_0..gap_n]
            all_frames_raw = [frames_t_all[0], frames_tk_all[0]] + list(frames_tk_all[1:]) + list(frames_t_all[1:])
            all_frames_resized = [TF.resize(fr, [256, 320]) * 2.0 - 1.0 for fr in all_frames_raw]

            # Batch VAE encode: [N, 3, 1, H, W] -> [N, C, 1, H', W']
            batch_input = torch.stack(all_frames_resized, dim=0).unsqueeze(2).to(
                device=self.device, dtype=self.torch_dtype
            )
            with torch.no_grad():
                batch_latents = self._encode_single_frame(batch_input)

            z_t_0 = batch_latents[0]
            z_tk_0 = batch_latents[1]
            z_tk_gaps = batch_latents[2:2 + N_gaps]
            z_t_gaps = batch_latents[2 + N_gaps:2 + 2 * N_gaps]

            for g_idx in range(N_gaps):
                # Forward pair: (path_t@0, path_tk@gap)
                all_latents_t.append(z_t_0)
                all_latents_tk.append(z_tk_gaps[g_idx])
                # Reverse pair: (path_t@gap, path_tk@0)
                all_latents_t.append(z_t_gaps[g_idx])
                all_latents_tk.append(z_tk_0)
        latent_t = torch.stack(all_latents_t, dim=0)
        latent_tk = torch.stack(all_latents_tk, dim=0)

        # Concatenate along temporal dim
        input_latents = torch.cat([latent_t, latent_tk], dim=2)  # [B*N_gaps*2, C, 2, H', W']

        # Context: replicate for each gap and direction (order: s0g0_fwd, s0g0_rev, s0g1_fwd, ...)
        context = sample["context"].to(device=self.device, dtype=self.torch_dtype)
        context_mask = sample["context_mask"].to(device=self.device)
        repeat_n = N_gaps * 2
        context = context.repeat_interleave(repeat_n, dim=0)  # [B*N_gaps*2, L, D]
        context_mask = context_mask.repeat_interleave(repeat_n, dim=0)  # [B*N_gaps*2, L]

        # Action targets per gap: forward = the action step at the gap index; reverse = negated
        # xyz delta with rotation/gripper from action[0] (see _build_reverse_action).
        action_raw = sample["action"].to(device=self.device, dtype=self.torch_dtype)  # [B, T_action, D]
        projection_invalid = sample.get("action_projection_invalid", None)  # [B, T] or None

        T_action = action_raw.shape[1]
        action_targets = []
        action_invalid = []
        B_action = action_raw.shape[0]

        # xyz dims (left / right arm) that are relative and are negated for the reverse pair
        xyz_dims = list(range(0, 3)) + list(range(8, 11))

        for b_idx in range(B_action):
            base_action = action_raw[b_idx, 0, :]  # action[0] for rot/grip (already normed)
            for gap in gap_indices:
                gap_step = min(gap, T_action - 1)
                forward_step = action_raw[b_idx, gap_step, :]  # [D] normed
                reverse_step = self._build_reverse_action(forward_step, base_action, xyz_dims)
                # Invalid projections (flagged by the data transform) are excluded from the loss
                if projection_invalid is not None:
                    is_invalid = bool(projection_invalid[b_idx, gap_step].item())
                else:
                    is_invalid = False
                for single_step in (forward_step, reverse_step):
                    repeated = single_step.unsqueeze(0).repeat(T_action, 1)  # [T_action, D]
                    action_targets.append(repeated)
                    action_invalid.append(is_invalid)
        action = torch.stack(action_targets, dim=0)  # [B*N_gaps*2, T_action, D]
        action_invalid_mask = torch.tensor(action_invalid, dtype=torch.bool, device=self.device)

        return {
            "input_latents": input_latents,
            "context": context,
            "context_mask": context_mask,
            "action": action,
            "action_invalid_mask": action_invalid_mask,
        }

    def _build_reverse_action(self, forward_normed: torch.Tensor, base_normed: torch.Tensor,
                              xyz_dims: list) -> torch.Tensor:
        """Construct the reverse action: unnormalize, negate the forward xyz, take rotation/gripper
        from the base action, renormalize.

        Args:
            forward_normed: [D] normed forward action at the gap step
            base_normed: [D] normed action[0] (provides rot/grip for reverse)
            xyz_dims: list of dim indices that are delta xyz (to negate)
        Returns:
            [D] normed reverse action
        """
        if self._processor is not None:
            normalizer = self._processor.normalizer
            action_key = next(iter(normalizer.normalizers["action"]))
            norm = normalizer.normalizers["action"][action_key]
            # Move norm scale/offset to same device, use float32 for precision
            device = forward_normed.device
            orig_dtype = forward_normed.dtype
            scale = norm.scale.to(device=device, dtype=torch.float32)
            offset = norm.offset.to(device=device, dtype=torch.float32)
            # Cast inputs to float32 for roundtrip precision
            fwd_f32 = forward_normed.to(torch.float32)
            base_f32 = base_normed.to(torch.float32)
            # unnorm both
            fwd_raw = (fwd_f32 - offset) / scale
            base_raw = (base_f32 - offset) / scale
            # build reverse in raw space: negate xyz, take rot/grip from base
            rev_raw = base_raw.clone()
            for d in xyz_dims:
                rev_raw[d] = -fwd_raw[d]
            # renorm
            result = rev_raw * scale + offset
            return result.to(orig_dtype)
        else:
            # No processor set (e.g. outside the trainer): negate in normalized space
            reverse_step = base_normed.clone()
            for d in xyz_dims:
                reverse_step[d] = -forward_normed[d]
            return reverse_step

    def training_loss(self, sample, tiled: bool = False):
        """Flow-matching loss on the action only; pairs with an invalid projection (flagged by the
        data transform) are excluded."""
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        B = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        # The video DiT is a feature extractor: clean latents at timestep 0.
        latents = input_latents
        timestep_video = torch.zeros(B, device=self.device, dtype=input_latents.dtype)

        invalid_mask = inputs.get("action_invalid_mask", None)  # [B] bool or None

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
        )

        # Action flow matching
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=action.shape[0], device=self.device, dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        # MoT forward
        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )

        tokens_out = self.mot(
            embeds_all={"video": video_tokens, "action": action_tokens},
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        # Action loss, excluding invalid samples
        if invalid_mask is not None and invalid_mask.any():
            valid_mask = ~invalid_mask
            if valid_mask.any():
                action_loss = F.mse_loss(pred_action[valid_mask].float(), target_action[valid_mask].float())
            else:
                action_loss = (pred_action * 0.0).sum()
        else:
            action_loss = F.mse_loss(pred_action.float(), target_action.float())

        total_loss = action_loss * self.loss_lambda_action

        loss_dict = {"action_loss": action_loss.item()}
        if invalid_mask is not None:
            loss_dict["invalid_ratio"] = float(invalid_mask.sum().item()) / B
        return total_loss, loss_dict

    def _encode_single_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """Encode a single frame [B, 3, 1, H, W] through VAE.

        Returns: [B, C, 1, H_l, W_l]
        """
        B = frame.shape[0]
        latents = []
        for i in range(B):
            img = frame[i]  # [3, 1, H, W]
            z = self.vae.encode([img], device=self.device)
            if isinstance(z, list):
                z = z[0]
            while z.dim() > 4:
                z = z.squeeze(0)
            latents.append(z)
        return torch.stack(latents, dim=0)  # [B, C, 1, H_l, W_l]

    @torch.no_grad()
    def infer_action(
        self,
        input_image_t: torch.Tensor,
        input_image_tk: torch.Tensor,
        action_horizon: int,
        prompt: Optional[str] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = 10,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Predict the (normalized) action from frame t to frame t+k.

        Args:
            input_image_t: [1, 3, H, W] in [-1, 1], frame at time t
            input_image_tk: [1, 3, H, W] in [-1, 1], frame at time t+k
            action_horizon: number of action steps to predict
            prompt / context, context_mask: text condition (one of the two)
            seed: seeds the action noise (generator on the model device)

        Returns:
            {"action": Tensor [action_horizon, D]}
        """
        # Encode frames
        frame_t = input_image_t.unsqueeze(2).to(dtype=self.torch_dtype)  # [1, 3, 1, H, W]
        frame_tk = input_image_tk.unsqueeze(2).to(dtype=self.torch_dtype)

        latent_t = self._encode_single_frame(frame_t)
        latent_tk = self._encode_single_frame(frame_tk)
        input_latents = torch.cat([latent_t, latent_tk], dim=2)  # [1, C, 2, H_l, W_l]

        # Text context
        if context is None and prompt is not None:
            context, context_mask = self._encode_text(prompt)
        if context is None:
            raise ValueError("Either `prompt` or `context/context_mask` must be provided.")

        context = context.to(device=self.device, dtype=self.torch_dtype)
        if context.ndim == 2:
            context = context.unsqueeze(0)
        context_mask = context_mask.to(device=self.device)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)

        # Video DiT feature extraction (timestep=0)
        timestep_video = torch.zeros(1, device=self.device, dtype=input_latents.dtype)
        video_pre = self.video_expert.pre_dit(
            x=input_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
        )

        # Action denoising loop
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None

        action_dim = self.action_expert.action_dim
        action = torch.randn(
            1, action_horizon, action_dim,
            device=self.device, dtype=self.torch_dtype,
            generator=generator,
        )

        timesteps, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps, device=self.device, dtype=self.torch_dtype,
        )

        for t, delta in zip(timesteps, deltas):
            t_batch = t.unsqueeze(0).to(dtype=action.dtype)

            action_pre = self.action_expert.pre_dit(
                action_tokens=action,
                timestep=t_batch,
                context=context,
                context_mask=context_mask,
            )

            video_tokens = video_pre["tokens"]
            action_tokens = action_pre["tokens"]

            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_tokens.shape[1],
                action_seq_len=action_tokens.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_tokens.device,
            )

            tokens_out = self.mot(
                embeds_all={"video": video_tokens, "action": action_tokens},
                attention_mask=attention_mask,
                freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
                context_all={
                    "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                    "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
                },
                t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
            )

            pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
            action = self.infer_action_scheduler.step(pred_action, delta, action)

        return {"action": action.squeeze(0)}  # [action_horizon, D]

    def _encode_text(self, prompt: str):
        """Encode text prompt to context embeddings."""
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError("Text encoder/tokenizer not loaded.")
        input_ids, attention_mask = self.tokenizer(
            prompt, return_mask=True, add_special_tokens=True,
        )
        input_ids = input_ids.unsqueeze(0).to(self.device)
        attention_mask = attention_mask.unsqueeze(0).to(self.device)
        context = self.text_encoder(input_ids, attention_mask)
        return context.squeeze(0), attention_mask.squeeze(0)

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload:
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
