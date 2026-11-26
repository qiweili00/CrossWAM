"""
CrossWAM inference client for the WAM server.

`RemoteInferenceModel` sends infer_joint requests to one or more inference_server.py
replicas over HTTP. State normalization and action denormalization happen on the server;
action correction, queueing and video saving stay on the client (eval_policy_client.py).

Usage:
    from inference_client import RemoteInferenceModel
    model = RemoteInferenceModel(["http://gpu:8150", "http://gpu:8151"])
    pred = model.infer_joint(prompt=..., input_image=..., state_eepose=..., action_horizon=32, ...)
"""

import pickle
import random
import time
import zlib
from typing import Any

import numpy as np
import requests


# ---------------------------------------------------------------------------
# Serialization (must match inference_server.py)
# ---------------------------------------------------------------------------

def _serialize(obj) -> bytes:
    return zlib.compress(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _deserialize(data: bytes):
    return pickle.loads(zlib.decompress(data))


# ---------------------------------------------------------------------------
# RemoteInferenceModel
# ---------------------------------------------------------------------------

class RemoteInferenceModel:
    """Client of the WAM server; every request goes to a random replica."""

    def __init__(self, server_urls: list[str], timeout: float = 600.0):
        self.server_urls = [u.rstrip("/") for u in server_urls]
        self.timeout = timeout
        self._session = requests.Session()

    def _call_server(self, payload: dict) -> dict:
        # Draws from the global `random`, which the eval loop reseeds every episode.
        url = random.choice(self.server_urls)
        t0 = time.time()
        resp = self._session.post(
            f"{url}/infer",
            data=_serialize(payload),
            headers={"Content-Type": "application/octet-stream"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        print(f"inference time {time.time() - t0:.3f}s for server {url}")
        return _deserialize(resp.content)

    def infer_joint(self, prompt: str, input_image: np.ndarray, state_eepose: np.ndarray,
                    **infer_kwargs) -> dict[str, Any]:
        """Predict actions and the future video for one observation.

        input_image: [H, W, 3] uint8 tiled camera image; state_eepose: [16] raw end-effector
        state; infer_kwargs (action_horizon, num_inference_steps, seed, ...) are passed to the
        model, None values are dropped.
        Returns {"action_eepose": np.ndarray [T, 16] absolute actions, "video": list[PIL.Image]}.
        """
        result = self._call_server({
            "input_image": np.asarray(input_image),
            "state_eepose": np.asarray(state_eepose, dtype=np.float32),
            "prompt": prompt or "",
            "infer_kwargs": {k: v for k, v in infer_kwargs.items() if v is not None},
            "return_video": True,
        })
        return {
            "action_eepose": result.get("action_eepose"),
            "video": result.get("video"),
        }
