"""CrossWAM refiner inference server (Flask, endpoint POST /infer_idm).

Serves the two-frame refiner (latent inverse dynamics model) used for action correction: given
frame t (the observation with end-effector keypoints drawn) and frame t+k (a frame of the
world-action model's predicted video), it returns the denormalized action between them.
Prompts are wrapped with DEFAULT_PROMPT, as in training; their T5 embeddings are cached on disk.

Usage:
    python experiments/robotwin/policy/inference_server_idm.py \\
        --port 8170 \\
        --ckpt_setting /path/to/refiner_checkpoint.pt \\
        --dataset_stats_path configs/stats/refiner.json \\
        --sim_task crosswam_refiner [--compile]
"""

import argparse
import hashlib
import pickle
import re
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
from crosswam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

app = Flask(__name__)

_model = None
_processor = None
_device = "cuda"
_model_dtype = torch.bfloat16

# In-memory cache for text encoding: prompt_str -> (context, context_mask) on _device
_text_cache = {}

# On-disk cache directory for text embeddings (--text_cache_dir)
_text_cache_dir = (PROJECT_ROOT / "cache" / "text_embeds").resolve()


def _serialize(obj) -> bytes:
    return zlib.compress(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _deserialize(data: bytes):
    return pickle.loads(zlib.decompress(data))


def _img_to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """[H, W, 3] uint8 -> [1, 3, H, W] in [-1, 1] (model dtype, on device)."""
    t = torch.from_numpy(img_uint8).permute(2, 0, 1).unsqueeze(0).to(
        device=_device, dtype=_model_dtype
    )
    return t * (2.0 / 255.0) - 1.0


def _text_cache_path(prompt: str) -> Path:
    """Deterministic cache file path for a prompt (readable slug + hash suffix)."""
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", prompt).strip("_").lower()[:64] or "empty"
    digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]
    return _text_cache_dir / f"{slug}__{digest}.pt"


def _encode_text_cached(prompt: str):
    """Encode `prompt`, reusing an on-disk cache so T5 runs at most once per prompt.

    The prompt is wrapped with DEFAULT_PROMPT to match training (RobotVideoDataset applies
    `DEFAULT_PROMPT.format(task=...)`); the wrapped string is used as the cache key.
    Returns (context, context_mask) on `_device`.
    """
    prompt = DEFAULT_PROMPT.format(task=prompt if prompt else "")
    if prompt in _text_cache:
        return _text_cache[prompt]

    path = _text_cache_path(prompt)
    ctx = ctx_mask = None

    if path.exists():
        try:
            blob = torch.load(str(path), map_location="cpu")
            ctx, ctx_mask = blob["context"], blob["context_mask"]
            print(f"[refiner_server] Loaded text embedding from {path}")
        except Exception as e:  # corrupt / partially written cache -> recompute
            print(f"[refiner_server] Failed to load text cache {path} ({e}), recomputing")
            ctx = ctx_mask = None

    if ctx is None:
        ctx, ctx_mask = _model._encode_text(prompt)
        try:
            _text_cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + f".tmp{id(ctx)}")
            torch.save(
                {"prompt": prompt, "context": ctx.detach().cpu(),
                 "context_mask": ctx_mask.detach().cpu()},
                str(tmp),
            )
            tmp.replace(path)  # atomic, safe against concurrent servers
            print(f"[refiner_server] Saved text embedding to {path}")
        except Exception as e:
            print(f"[refiner_server] Failed to save text cache {path}: {e}")

    ctx = ctx.to(device=_device, dtype=_model_dtype)
    ctx_mask = ctx_mask.to(device=_device).bool()
    _text_cache[prompt] = (ctx, ctx_mask)
    return ctx, ctx_mask


@app.route("/infer_idm", methods=["POST"])
def handle_infer_idm():
    """
    Refiner inference: predict the action from frame t to frame t+k.

    Input (pickle+zlib):
        {
            "frame_t": np.ndarray [H, W, 3] uint8 (observation at time t, keypoints drawn),
            "frame_tk": np.ndarray [H, W, 3] uint8 (predicted frame at time t+k),
            "action_horizon": int,
            "num_inference_steps": int,
            "seed": int | None,
            "prompt": str,
        }

    Output (pickle+zlib):
        {
            "action": np.ndarray [action_horizon, D] float32 (denormalized),
        }
    """
    payload = _deserialize(request.data)

    action_horizon = payload.get("action_horizon", 32)
    num_inference_steps = payload.get("num_inference_steps", 5)
    seed = payload.get("seed", 42)
    prompt = payload["prompt"]

    input_image_t = _img_to_tensor(payload["frame_t"])
    input_image_tk = _img_to_tensor(payload["frame_tk"])

    # Text context (cached to avoid repeated encoding)
    context = None
    context_mask = None
    if prompt is not None:
        context, context_mask = _encode_text_cached(prompt)

    with torch.no_grad():
        t0 = time.time()
        result = _model.infer_action(
            input_image_t=input_image_t,
            input_image_tk=input_image_tk,
            action_horizon=action_horizon,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            seed=seed,
        )
        print(f"Refiner infer time {time.time() - t0:.3f}s")

    # Denormalize action
    pred_action = result["action"]  # [action_horizon, D]
    action_key = _processor.shape_meta["action"][0]["key"]
    normalizer = _processor.normalizer.normalizers["action"][action_key]
    pred_denorm = normalizer.backward(pred_action.unsqueeze(0).to(dtype=torch.float32, device="cpu"))
    action_np = pred_denorm[0].numpy()  # [action_horizon, D]

    return Response(
        _serialize({"action": action_np}),
        content_type="application/octet-stream",
    )


@app.route("/health", methods=["GET"])
def handle_health():
    return Response(
        _serialize({"status": "ok", "device": _device, "model": "refiner"}),
        content_type="application/octet-stream",
    )


def _load_model(usr_args: dict):
    """Load the refiner and its action normalizer.

    `usr_args` keys: ckpt_setting (required), sim_task, dataset_stats_path (default: the task's
    `data.train.pretrained_norm_stats`), device, model_overrides (hydra overrides).
    """
    global _model, _processor, _device

    sim_task = usr_args.get("sim_task", "crosswam_refiner")
    model_overrides = usr_args.get("model_overrides", [])

    configs_root = (PROJECT_ROOT / "configs").resolve()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    from crosswam.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()

    overrides = [f"task={sim_task}"]
    if model_overrides:
        overrides.extend(model_overrides)

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name="inference", overrides=overrides)

    _device = usr_args.get("device", "cuda")
    if _device.startswith("cuda") and not torch.cuda.is_available():
        _device = "cpu"

    ckpt_path = usr_args.get("ckpt_setting")
    if not ckpt_path:
        raise ValueError("--ckpt_setting is required")

    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    model_cfg.load_text_encoder = True
    _model = instantiate(model_cfg, model_dtype=_model_dtype, device="cpu")
    _model.load_checkpoint(ckpt_path)
    _model = _model.to(_device).eval()
    _model.device = torch.device(_device)

    # Processor for action denormalization
    stats_path = usr_args.get("dataset_stats_path")
    if not stats_path:
        stats_path = cfg.data.train.get("pretrained_norm_stats", None)
    _processor = instantiate(cfg.data.train.processor).eval()
    if stats_path:
        _processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))

    print(f"[refiner_server] Model loaded: {type(_model).__name__}")
    print(f"[refiner_server] Device: {_device}, dtype: {_model_dtype}")


def _apply_torch_compile(compile_mode: str = "reduce-overhead"):
    """Compile the refiner's inference hot paths (video feature extraction, MoT forward)."""
    global _model

    print(f"[refiner_server] torch.compile mode='{compile_mode}'")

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

    # video_expert.pre_dit runs once per request (encodes the two frames); mot.forward runs once
    # per denoising step.
    _model.video_expert.pre_dit = wrap(torch.compile(_model.video_expert.pre_dit, mode=compile_mode))
    _model.mot.forward = wrap(torch.compile(_model.mot.forward, mode=compile_mode))
    print("[refiner_server] Compiled: video_expert.pre_dit, mot.forward")


def _warmup(num_steps: int = 5, compiled: bool = True, idm_num_inference_steps: int = 10):
    """Run dummy requests to warm up CUDA kernels / torch.compile graph capture.

    `idm_num_inference_steps` should match what clients request; otherwise the compiled graph is
    re-captured on the first real request.
    """
    print(f"[refiner_server] Warming up ({num_steps} steps, "
          f"idm_num_inference_steps={idm_num_inference_steps})...")

    dummy_frame = np.zeros((256, 320, 3), dtype=np.uint8)
    input_t = _img_to_tensor(dummy_frame)
    input_tk = _img_to_tensor(dummy_frame)
    ctx, ctx_mask = _encode_text_cached("do something")

    for i in range(num_steps):
        t0 = time.time()
        with torch.no_grad():
            _model.infer_action(
                input_image_t=input_t,
                input_image_tk=input_tk,
                action_horizon=32,
                context=ctx,
                context_mask=ctx_mask,
                num_inference_steps=idm_num_inference_steps,
                seed=42,
            )
        print(f"Refiner compiled {compiled}: warmup step {i + 1}/{num_steps}: {time.time() - t0:.3f}s")
    print("[refiner_server] Warmup complete.")


def main():
    global _text_cache_dir

    parser = argparse.ArgumentParser(description="CrossWAM refiner inference server")
    parser.add_argument("--port", type=int, default=8170)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--ckpt_setting", type=str, required=True)
    parser.add_argument("--dataset_stats_path", type=str, default=None,
                        help="Normalization stats (default: the task's data.train.pretrained_norm_stats)")
    parser.add_argument("--sim_task", type=str, default="crosswam_refiner",
                        help="Hydra task config (configs/task/<sim_task>.yaml)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--compile", action="store_true", default=False,
                        help="Enable torch.compile for acceleration")
    parser.add_argument("--compile_mode", type=str, default="reduce-overhead",
                        choices=["default", "reduce-overhead", "max-autotune"])
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--idm_num_inference_steps", type=int, default=10,
                        help="Denoising steps used for warmup. Clients send their own value per "
                             "request; keeping these equal avoids re-capturing the compiled graph.")
    parser.add_argument("--model_overrides", type=str, nargs="*", default=[],
                        help="Hydra overrides (e.g. model.key=value)")
    parser.add_argument("--text_cache_dir", type=str, default=str(_text_cache_dir),
                        help="Directory for cached T5 text embeddings")
    parser.add_argument("--use_default_prompt_format", action="store_true",
                        help="Accepted for compatibility; prompts are always wrapped with DEFAULT_PROMPT.")
    args = parser.parse_args()

    _text_cache_dir = Path(args.text_cache_dir).resolve()
    print(f"[refiner_server] Text embedding cache dir: {_text_cache_dir}")

    t0 = time.time()
    _load_model(vars(args))
    _warmup(num_steps=args.warmup_steps, compiled=False,
            idm_num_inference_steps=args.idm_num_inference_steps)
    if args.compile:
        _apply_torch_compile(compile_mode=args.compile_mode)
        _warmup(num_steps=args.warmup_steps, compiled=True,
                idm_num_inference_steps=args.idm_num_inference_steps)

    print(f"[refiner_server] Ready in {time.time() - t0:.1f}s, listening on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
