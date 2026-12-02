"""CrossWAM world-action-model inference server (Flask, endpoint POST /infer).

Stateless: receives the preprocessed camera image and the raw end-effector state, normalizes the
state, runs the model, and returns the denormalized absolute action chunk (and, if requested,
the predicted video). Episode state, action queueing and image preprocessing live in the client
(experiments/robotwin/eval_policy_client.py).

Usage:
    python experiments/robotwin/policy/inference_server.py \
        --port 8150 \
        --ckpt_setting /path/to/wam_checkpoint.pt \
        --dataset_stats_path configs/stats/wam.json \
        --sim_task crosswam_wam [--compile]

Extra `--model.<key> <value>` / `--data.<key> <value>` arguments are applied as hydra overrides
of the composed configs/inference.yaml.
"""

import argparse
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from flask import Flask, Response, request
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

from crosswam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

app = Flask(__name__)

_model = None       # WorldActionModel on GPU
_processor = None   # For state normalize / action denormalize
_device = "cuda"
_model_dtype = torch.bfloat16
_cfg = None

# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def _serialize(obj) -> bytes:
    return zlib.compress(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _deserialize(data: bytes):
    return pickle.loads(zlib.decompress(data))


def _normalize_state(state: np.ndarray) -> torch.Tensor:
    """Normalize raw state vector using processor stats."""
    state_key = _processor.shape_meta["state"][0]["key"]
    state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
    state_batch = _processor.action_state_transform(state_batch)
    state_batch = _processor.normalizer.forward(state_batch)
    merged = _processor.action_state_merger.forward(state_batch)
    return merged["state"]


def _denormalize_action(action: torch.Tensor) -> np.ndarray:
    """Denormalize model output action to physical space."""
    if action.ndim == 2:
        action = action.unsqueeze(0)
    action_key = _processor.shape_meta["action"][0]["key"]
    normalizer = _processor.normalizer.normalizers["action"][action_key]
    return normalizer.backward(action.to(dtype=torch.float32, device="cpu")).numpy()


def _delta_to_absolute(action_chunk: np.ndarray, state_raw: np.ndarray) -> np.ndarray:
    """Undo action_state_transforms (delta xyz → absolute) using the current state."""
    if _processor.action_state_transforms is None or state_raw is None:
        return action_chunk
    action_key = _processor.shape_meta["action"][0]["key"]
    state_key = _processor.shape_meta["state"][0]["key"]
    state_batch = {"state": {state_key: torch.as_tensor(state_raw, dtype=torch.float32).unsqueeze(0)}}
    state_batch = _processor.action_state_transform(state_batch)
    batch = {
        "action": {action_key: torch.from_numpy(action_chunk).unsqueeze(0).float()},
        "state": {state_key: state_batch["state"][state_key].reshape(1, 1, -1).float()},
    }
    for trans in reversed(_processor.action_state_transforms):
        batch = trans.backward(batch)
    return batch["action"][action_key].squeeze(0).numpy()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.route("/infer", methods=["POST"])
def handle_infer():
    """
    Inference endpoint with state normalization and action denormalization.

    Input (pickle+zlib):
        {
            "input_image": np.ndarray [H,W,3] uint8 or [1,3,H,W] float32 in [-1,1],
            "state_eepose": np.ndarray [D] float32 (raw, unnormalized) or None,
            "prompt": str,
            "infer_kwargs": dict of model arguments (action_horizon, num_inference_steps, seed, ...),
            "return_video": bool (True: infer_joint, action + video; False: infer_action),
        }

    Output (pickle+zlib):
        {
            "action": np.ndarray [T,D] float32 (denormalized, absolute),
            "action_eepose": same as "action",
            "video": list[PIL.Image] | None,
        }
    """
    payload = _deserialize(request.data)

    prompt = payload.get("prompt", "")
    infer_kwargs = payload.get("infer_kwargs", {})
    return_video = payload.get("return_video", False)

    raw_image = payload["input_image"]
    if raw_image.dtype == np.uint8:
        # Raw uint8 from client: convert to [1,3,H,W] and normalize in model dtype.
        input_image = torch.from_numpy(raw_image).permute(2, 0, 1).unsqueeze(0).to(
            device=_device, dtype=_model_dtype
        )
        input_image = input_image * (2.0 / 255.0) - 1.0
    else:
        input_image = torch.from_numpy(raw_image).to(device=_device, dtype=_model_dtype)

    # Keep proprio as float32; the model handles the dtype internally.
    state_raw = payload.get("state_eepose")
    proprio = None
    if state_raw is not None:
        proprio = _normalize_state(state_raw).to(device=_device)

    call_kwargs = {
        "prompt": prompt,
        "input_image": input_image,
        "proprio": proprio,
        **infer_kwargs,
    }
    infer_method = _model.infer_joint if return_video else _model.infer_action

    with torch.no_grad():
        t0 = time.time()
        pred = infer_method(**call_kwargs)
        print(f"CrossWAM infer time {time.time() - t0:.3f}s")

    action_chunk = _denormalize_action(pred["action"])[0]  # [T, D]
    action_chunk = _delta_to_absolute(action_chunk, state_raw)

    result = {
        "action": action_chunk,
        "action_eepose": action_chunk,
        "video": pred.get("video"),
    }
    return Response(_serialize(result), content_type="application/octet-stream")


@app.route("/health", methods=["GET"])
def handle_health():
    return Response(
        _serialize({"status": "ok", "device": _device}),
        content_type="application/octet-stream",
    )


# ---------------------------------------------------------------------------
# Model loading & startup
# ---------------------------------------------------------------------------

# Options of the research code that the released model fixes. Older launchers pass them as
# overrides; they are accepted (and checked) but not forwarded to hydra. None = any value
# (action_cond_first_frame_only never affected the model).
_FIXED_MODEL_OPTIONS = {
    "model.inpaint_new_first": "false",
    "model.asynchronous_denoise": "true",
    "model.action_cond_first_frame_only": None,
}


def _drop_fixed_overrides(overrides: list[str]) -> list[str]:
    kept = []
    for ov in overrides:
        key, _, value = ov.partition("=")
        if key in _FIXED_MODEL_OPTIONS:
            required = _FIXED_MODEL_OPTIONS[key]
            if required is not None and value.strip().lower() != required:
                raise ValueError(f"`{ov}` is not supported by the released model ({key} is fixed to {required}).")
            continue
        kept.append(ov)
    return kept


def _compose_cfg(sim_task: str | None, extra_overrides: list | None = None):
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides = []
    if sim_task:
        overrides.append(f"task={sim_task}")
    if extra_overrides:
        overrides.extend(extra_overrides)
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        return compose(config_name="inference", overrides=overrides)


def _load_model(args, model_overrides: list[str]):
    global _model, _processor, _device, _model_dtype, _cfg

    cfg = _compose_cfg(sim_task=args.sim_task, extra_overrides=_drop_fixed_overrides(model_overrides))

    _device = args.device
    if _device.startswith("cuda") and not torch.cuda.is_available():
        _device = "cpu"
    _model_dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]

    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = True
    _model = instantiate(model_cfg, model_dtype=_model_dtype, device="cpu")
    _model.load_checkpoint(args.ckpt_setting)
    _model = _model.to(_device).eval()
    _model.device = torch.device(_device)
    _cfg = cfg

    # Processor handles state normalization + action denormalization.
    _processor = instantiate(cfg.data.train.processor).eval()
    _processor.set_normalizer_from_stats(load_dataset_stats_from_json(args.dataset_stats_path))

    print(f"[server] Model loaded: {type(_model).__name__}")
    print(f"[server] Processor loaded with stats from: {args.dataset_stats_path}")
    print(f"[server] Device: {_device}, dtype: {_model_dtype}")


def _apply_torch_compile(compile_mode: str = "reduce-overhead"):
    """Compile the per-step hot paths (video prefill, action denoise, MoT forward)."""
    global _model

    print(f"[server] torch.compile mode='{compile_mode}'")

    # Move freqs to GPU if needed
    if hasattr(_model.action_expert, "freqs") and _model.action_expert.freqs.device.type == "cpu":
        _model.action_expert.freqs = _model.action_expert.freqs.to(_model.device)
    if hasattr(_model.video_expert, "freqs"):
        freqs = _model.video_expert.freqs
        if isinstance(freqs, (tuple, list)):
            _model.video_expert.freqs = tuple(
                f.to(_model.device) if f.device.type == "cpu" else f for f in freqs
            )
        elif hasattr(freqs, "device") and freqs.device.type == "cpu":
            _model.video_expert.freqs = freqs.to(_model.device)

    # Clone wrapper for CUDA graph mode (output buffers are static)
    def _clone_out(x):
        if torch.is_tensor(x):
            return x.clone()
        if isinstance(x, dict):
            return {k: _clone_out(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(_clone_out(v) for v in x)
        return x

    def _clone_wrap(fn):
        def wrapped(*a, **kw):
            return _clone_out(fn(*a, **kw))
        return wrapped

    is_cudagraph = compile_mode in ("reduce-overhead", "max-autotune")
    wrap = _clone_wrap if is_cudagraph else (lambda f: f)

    _model.mot.prefill_video_cache = wrap(torch.compile(_model.mot.prefill_video_cache, mode=compile_mode))
    _model._predict_action_noise_with_cache = wrap(
        torch.compile(_model._predict_action_noise_with_cache, mode=compile_mode))
    _model.mot.forward = wrap(torch.compile(_model.mot.forward, mode=compile_mode))
    print("[server] Compiled: mot.prefill_video_cache, _predict_action_noise_with_cache, mot.forward")


def _warmup(num_steps: int = 5, compiled: bool = True):
    """Run dummy inferences to warm up CUDA kernels / torch.compile graph capture."""
    img_h, img_w = _cfg.data.train.video_size[0], _cfg.data.train.video_size[1]
    print(f"[server] Warming up ({num_steps} steps, image {img_h}x{img_w})...")
    input_image = torch.zeros((1, 3, img_h, img_w), device=_device, dtype=_model_dtype) - 1.0

    state_dim = _processor.shape_meta["state"][0].get("raw_shape", 16)
    if isinstance(state_dim, list):
        state_dim = state_dim[-1]
    proprio = _normalize_state(np.zeros(state_dim, dtype=np.float32)).to(device=_device)

    context, context_mask = _model.encode_prompt("do something")
    for i in range(num_steps):
        t0 = time.time()
        with torch.no_grad():
            _model.infer(
                prompt=None,
                input_image=input_image,
                action_horizon=32,
                proprio=proprio,
                context=context,
                num_frames=9,
                context_mask=context_mask,
                num_inference_steps=10,
                seed=42,
                rand_device="cpu",
            )
        print(f"CrossWAM compiled {compiled}: warmup step {i+1}/{num_steps}: {time.time() - t0:.3f}s")
    print("[server] Warmup complete.")


def _parse_model_overrides(args_list: list[str]) -> list[str]:
    """Turn trailing `--model.xxx value` / `--data.xxx value` pairs into hydra overrides."""
    overrides = []
    i = 0
    while i < len(args_list):
        key = args_list[i].lstrip("-")
        if i + 1 < len(args_list) and not args_list[i + 1].startswith("--"):
            value, i = args_list[i + 1], i + 2
        else:
            value, i = "true", i + 1
        if not (key.startswith("model.") or key.startswith("data.")):
            raise ValueError(f"Unknown argument --{key}; only --model.* / --data.* overrides are accepted.")
        overrides.append(f"{key}={value}")
    return overrides


def main():
    parser = argparse.ArgumentParser(description="CrossWAM world-action-model inference server")
    parser.add_argument("--port", type=int, default=8150)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--ckpt_setting", type=str, required=True)
    parser.add_argument("--dataset_stats_path", type=str, required=True)
    parser.add_argument("--sim_task", type=str, default="crosswam_wam",
                        help="Hydra task config (configs/task/<sim_task>.yaml)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--compile", action="store_true", default=False,
                        help="Enable torch.compile for acceleration")
    parser.add_argument("--compile_mode", type=str, default="reduce-overhead",
                        choices=["default", "reduce-overhead", "max-autotune"])
    parser.add_argument("--warmup_steps", type=int, default=5)
    args, remaining = parser.parse_known_args()
    model_overrides = _parse_model_overrides(remaining)
    if model_overrides:
        print(f"[server] Model overrides: {model_overrides}")

    t0 = time.time()
    _load_model(args, model_overrides)
    _warmup(num_steps=args.warmup_steps, compiled=False)
    if args.compile:
        _apply_torch_compile(compile_mode=args.compile_mode)
        _warmup(num_steps=args.warmup_steps, compiled=True)

    print(f"[server] Ready in {time.time() - t0:.1f}s — listening on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
