"""Precompute the T5 (umT5-XXL) prompt embeddings used by RobotVideoDataset.

For each dataset node of the composed config (`data.*` entries with `dataset_dirs`), every task
of `<dataset_dir>/meta/tasks.jsonl` is wrapped in DEFAULT_PROMPT, encoded with the Wan2.2 text
encoder and saved to the node's `text_embedding_cache_dir` (default
`${paths.text_embeds}/robotwin`) as `<sha256(prompt)>.t5_len<context_len>.<model>.pt`. Nodes with
`override_instruction` (the refiner) only need that single prompt.

Usage (from the repository root):
    python scripts/precompute_text_embeds.py task=crosswam_wam
    python scripts/precompute_text_embeds.py task=crosswam_refiner
    # multi-GPU
    torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=crosswam_wam
    # re-encode prompts that are already cached
    python scripts/precompute_text_embeds.py task=crosswam_wam +overwrite=true
"""
import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm

from crosswam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from crosswam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from crosswam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from crosswam.utils.config_resolvers import register_default_resolvers
from crosswam.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)

DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_BATCH_SIZE = 16


def _init_distributed():
    """Distributed init when launched with torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, 0

    # LOCAL_RANK selects the GPU on this node; RANK is global and must not be used as device index.
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")

    return True, dist.get_rank(), dist.get_world_size(), local_rank


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _iter_dataset_nodes(node: Any, path: str = "data"):
    if isinstance(node, DictConfig):
        if "dataset_dirs" in node and node.get("dataset_dirs") is not None:
            yield path, node
        for key, value in node.items():
            yield from _iter_dataset_nodes(value, f"{path}.{key}")
    elif isinstance(node, ListConfig):
        for idx, value in enumerate(node):
            yield from _iter_dataset_nodes(value, f"{path}[{idx}]")


def _read_unique_prompts(dataset_dirs: list[str]) -> list[str]:
    prompts: list[str] = []
    seen = set()
    total_task_rows = 0

    for ds_dir in dataset_dirs:
        tasks_path = Path(ds_dir) / "meta" / "tasks.jsonl"
        if not tasks_path.exists():
            raise FileNotFoundError(f"Missing tasks file: {tasks_path}")

        with tasks_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "task" not in record:
                    raise KeyError(f"Missing `task` field at {tasks_path}:{line_idx}")
                prompt = DEFAULT_PROMPT.format(task=str(record["task"]))
                total_task_rows += 1
                if prompt not in seen:
                    seen.add(prompt)
                    prompts.append(prompt)

    logger.info(
        "Loaded %d task rows from %d datasets, deduplicated to %d prompts.",
        total_task_rows,
        len(dataset_dirs),
        len(prompts),
    )
    return prompts


def _collect_prompts(data_cfg: DictConfig):
    """Return {cache_dir: [prompts]} and the (single) context_len of all dataset nodes."""
    prompts_per_cache_dir: dict[Path, list[str]] = {}
    context_lens = set()

    for node_path, node in _iter_dataset_nodes(data_cfg, path="data"):
        cache_dir = node.get("text_embedding_cache_dir")
        if cache_dir is None or not str(cache_dir).strip():
            raise ValueError(
                f"Missing `text_embedding_cache_dir` for dataset node `{node_path}` "
                "(this node defines `dataset_dirs`)."
            )
        context_len = node.get("context_len")
        if context_len is not None:
            context_lens.add(int(context_len))

        override_instruction = node.get("override_instruction")
        if override_instruction is not None and str(override_instruction).strip():
            node_prompts = [DEFAULT_PROMPT.format(task=str(override_instruction).strip())]
            logger.info("Dataset node `%s` uses override_instruction: 1 prompt.", node_path)
        else:
            node_prompts = _read_unique_prompts([str(ds) for ds in node.get("dataset_dirs")])

        bucket = prompts_per_cache_dir.setdefault(Path(str(cache_dir)).expanduser(), [])
        for prompt in node_prompts:
            if prompt not in bucket:
                bucket.append(prompt)

    if len(context_lens) != 1:
        raise ValueError(
            f"Found context_len values {sorted(context_lens)} in the data config; expected exactly one."
        )
    return prompts_per_cache_dir, next(iter(context_lens))


def _model_id_to_enc_id(model_id: str) -> str:
    base = str(model_id).split("/")[-1]
    enc_id = re.sub(r"[^a-z0-9]+", "", base.lower())
    return enc_id or "textenc"


def _atomic_torch_save(payload: dict[str, torch.Tensor], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, output_path)


def _all_reduce_sum(values: list[int], device: str) -> list[int]:
    reduce_device = torch.device(device) if device.startswith("cuda") else torch.device("cpu")
    tensor = torch.tensor(values, device=reduce_device, dtype=torch.long)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return [int(v) for v in tensor.tolist()]


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)

    is_distributed, rank, world_size, local_rank = _init_distributed()
    if is_distributed and rank == 0:
        logger.info("Distributed enabled: world_size=%d", world_size)
    overwrite = _to_bool(cfg.get("overwrite", False))
    model_cfg = cfg.model
    if model_cfg is None or cfg.data is None:
        raise ValueError("`model` and `data` are required: pass task=<task>.")

    prompts_per_cache_dir, context_len = _collect_prompts(cfg.data)
    if not prompts_per_cache_dir:
        raise ValueError("No dataset node with `dataset_dirs` found under `data`.")

    if torch.cuda.is_available():
        device = f"cuda:{local_rank}" if is_distributed else "cuda"
    else:
        device = "cpu"
    torch_dtype = torch.bfloat16
    model_id = str(model_cfg.get("model_id", DEFAULT_MODEL_ID))
    tokenizer_model_id = str(model_cfg.get("tokenizer_model_id", DEFAULT_TOKENIZER_MODEL_ID))
    redirect_common_files = bool(model_cfg.get("redirect_common_files", True))
    enc_id = _model_id_to_enc_id(model_id)

    def cache_path_of(cache_dir: Path, prompt: str) -> Path:
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return cache_dir / f"{hashed}.t5_len{context_len}.{enc_id}.pt"

    # Work list {prompt: cache dirs missing it}; every rank builds the full list, then encodes its shard.
    todo: dict[str, list[Path]] = {}
    num_cached = 0
    for cache_dir, cache_prompts in prompts_per_cache_dir.items():
        for prompt in cache_prompts:
            if not overwrite and cache_path_of(cache_dir, prompt).exists():
                num_cached += 1
                continue
            todo.setdefault(prompt, []).append(cache_dir)
    prompts = list(todo)[rank::world_size]
    if rank == 0:
        logger.info(
            "Cache dirs: %s | already cached: %d | prompts to encode: %d (overwrite=%s)",
            [str(d) for d in prompts_per_cache_dir],
            num_cached,
            len(todo),
            overwrite,
        )
    if not todo:
        if is_distributed:
            dist.destroy_process_group()
        return

    logger.info(
        "Preparing text encoder with model_id=%s tokenizer_model_id=%s device=%s dtype=%s context_len=%d",
        model_id,
        tokenizer_model_id,
        device,
        torch_dtype,
        context_len,
    )
    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()

    text_encoder = _load_registered_model(
        text_config.path,
        "wan_video_text_encoder",
        torch_dtype=torch_dtype,
        device=device,
    ).eval()
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path,
        seq_len=context_len,
        clean="whitespace",
    )

    over_length_prompts = 0
    with tqdm(
        total=len(prompts),
        desc=f"Encoding prompts (rank {rank}/{world_size})" if is_distributed else "Encoding prompts",
        unit="prompt",
        dynamic_ncols=True,
        disable=is_distributed and rank != 0,
    ) as pbar:
        with torch.no_grad():
            for start in range(0, len(prompts), DEFAULT_BATCH_SIZE):
                batch_prompts = prompts[start : start + DEFAULT_BATCH_SIZE]
                ids, mask = tokenizer(batch_prompts, return_mask=True, add_special_tokens=True)
                ids = ids.to(device)
                mask = mask.to(device=device, dtype=torch.bool)
                over_length_prompts += int(mask.all(dim=1).sum().item())
                context = text_encoder(ids, mask)

                for i, prompt in enumerate(batch_prompts):
                    payload = {
                        "context": context[i].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                        "mask": mask[i].detach().to(device="cpu", dtype=torch.bool).contiguous(),
                    }
                    for cache_dir in todo[prompt]:
                        _atomic_torch_save(payload, cache_path_of(cache_dir, prompt))

                pbar.update(len(batch_prompts))

    if is_distributed:
        over_length_prompts, = _all_reduce_sum([over_length_prompts], device)
    if rank == 0:
        logger.info(
            "Finished. Over-length prompts (truncated to context_len=%d, no padding): %d/%d",
            context_len,
            over_length_prompts,
            len(todo),
        )

    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
