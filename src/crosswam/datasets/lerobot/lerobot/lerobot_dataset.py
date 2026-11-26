#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Read-only loader for local LeRobot v2.1 datasets, adapted from LeRobot's `LeRobotDataset`.

Differences from upstream: no Hugging Face Hub access and no global `datasets.Dataset`; the
per-episode parquet files are read on demand (with a small LRU cache), and when
`inpaint_image_subdir` is set the matching inpainted video of every camera
(`videos/.../<inpaint_image_subdir>.<camera>/episode_*.mp4`) is decoded at the same timestamps.
"""
import logging
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.utils

from .datasets.utils import (
    get_delta_indices,
    get_episode_data_index,
    load_episodes,
    load_info,
    load_tasks,
)
from .datasets.video_utils import decode_video_frames, get_safe_default_codec


class LeRobotDatasetMetadata:
    """meta/info.json, meta/tasks.jsonl and meta/episodes.jsonl of a local LeRobot v2.1 dataset."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.info = load_info(self.root)
        self.tasks, self.task_to_task_index = load_tasks(self.root)
        self.episodes = load_episodes(self.root)

    def get_data_file_path(self, ep_index: int) -> Path:
        ep_chunk = self.get_episode_chunk(ep_index)
        fpath = self.data_path.format(episode_chunk=ep_chunk, episode_index=ep_index)
        return Path(fpath)

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        ep_chunk = self.get_episode_chunk(ep_index)
        fpath = self.video_path.format(episode_chunk=ep_chunk, video_key=vid_key, episode_index=ep_index)
        return Path(fpath)

    def get_episode_chunk(self, ep_index: int) -> int:
        return ep_index // self.chunks_size

    @property
    def data_path(self) -> str:
        """Formattable string for the parquet files."""
        return self.info["data_path"]

    @property
    def video_path(self) -> str | None:
        """Formattable string for the video files."""
        return self.info["video_path"]

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.info["fps"]

    @property
    def features(self) -> dict[str, dict]:
        """All features contained in the dataset."""
        return self.info["features"]

    @property
    def video_keys(self) -> list[str]:
        """Keys to access visual modalities stored as videos."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def total_episodes(self) -> int:
        """Total number of episodes available."""
        return self.info["total_episodes"]

    @property
    def chunks_size(self) -> int:
        """Max number of episodes per chunk."""
        return self.info["chunks_size"]


class LeRobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str | Path,
        episodes: list[int] | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 1e-4,
        video_backend: str | None = None,
        inpaint_image_subdir: str | None = None,
    ):
        """
        Args:
            root: dataset directory (containing data/, meta/ and videos/).
            episodes: if given, only these episodes (by episode_index, in this order) are used.
            delta_timestamps: per-key offsets (in seconds) of the frames to load around each sample.
            tolerance_s: max deviation between a requested timestamp and the decoded video frame.
            video_backend: "torchcodec" (default when installed) or "pyav".
            inpaint_image_subdir: if set (e.g. "observation.inpaint_keypoint"), also decode the
                inpainted video of every `observation.images.<camera>` stream; they are returned
                in `item["inpaint_pixel_values"][<camera>]`.
        """
        super().__init__()
        self.root = Path(root)
        self.inpaint_image_subdir = inpaint_image_subdir
        self.delta_timestamps = delta_timestamps
        self.episodes = episodes
        self.tolerance_s = tolerance_s
        self.video_backend = video_backend if video_backend else get_safe_default_codec()
        self.delta_indices = None
        # LRU cache of per-episode pyarrow tables. Small, since the frames of a sampled
        # window all live in one episode's parquet.
        self._ep_table_cache: dict[int, "pa.Table"] = {}
        self._ep_table_cache_order: list[int] = []
        self._ep_table_cache_max = 8

        self.meta = LeRobotDatasetMetadata(self.root)
        self.episode_data_index = get_episode_data_index(self.meta.episodes, self.episodes)
        # Cumulative episode boundaries for global-idx -> (episode position, local frame).
        # Both follow the order of self.episodes.
        self._cum_to = self.episode_data_index["to"].numpy()
        self._ep_from = self.episode_data_index["from"].numpy()

        if self.delta_timestamps is not None:
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes."""
        return int(self.episode_data_index["to"][-1].item())

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return len(self.episodes) if self.episodes is not None else self.meta.total_episodes

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    def _get_query_timestamps(
        self,
        current_ts: float,
        idx: int,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        query_timestamps = {}
        for key in self.meta.video_keys:
            if query_indices is not None and key in query_indices:
                query_timestamps[key] = [
                    current_ts + (query_idx - idx) / self.fps for query_idx in query_indices[key]
                ]
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

    def _get_episode_table(self, ep_num: int) -> "pa.Table":
        """Read (and cache) the parquet table for a single episode, dropping video columns."""
        cached = self._ep_table_cache.get(ep_num)
        if cached is not None:
            # refresh LRU order
            self._ep_table_cache_order.remove(ep_num)
            self._ep_table_cache_order.append(ep_num)
            return cached

        fpath = str(self.root / self.meta.get_data_file_path(ep_num))
        table = pq.read_table(fpath)
        drop = [c for c in table.column_names if c in self.meta.video_keys]
        if drop:
            table = table.drop(drop)

        self._ep_table_cache[ep_num] = table
        self._ep_table_cache_order.append(ep_num)
        if len(self._ep_table_cache_order) > self._ep_table_cache_max:
            evict = self._ep_table_cache_order.pop(0)
            self._ep_table_cache.pop(evict, None)
        return table

    def _query_episode_table_local(self, table: "pa.Table", local_indices: dict[str, list[int]]) -> dict:
        """Fetch numeric columns from a single-episode table using episode-local indices."""
        result = {}
        for key, l_idx in local_indices.items():
            if key in self.meta.video_keys:
                continue
            if len(l_idx) == 0:
                result[key] = torch.empty(0)
                continue
            col = table.column(key)
            # local indices are contiguous ascending then clamped-repeat at the tail
            unique_end = 1
            while unique_end < len(l_idx) and l_idx[unique_end] == l_idx[unique_end - 1] + 1:
                unique_end += 1
            if l_idx[0] + unique_end <= len(col) and all(v == l_idx[unique_end - 1] for v in l_idx[unique_end:]):
                values = col.slice(l_idx[0], unique_end).to_pylist()
                values.extend([values[-1]] * (len(l_idx) - unique_end))
            else:
                values = pc.take(col, pa.array(l_idx, type=pa.int64())).to_pylist()
            result[key] = torch.as_tensor(values)
        return result

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)

            # Inpainted video of the same camera, decoded at the same timestamps. Stored per camera
            # (item["inpaint_pixel_values"][<camera>]) so head/wrist frames don't overwrite each other.
            if self.inpaint_image_subdir is not None and "observation.images." in vid_key:
                inpaint_video_path = Path(str(video_path).replace(
                    "observation.images.", f"{self.inpaint_image_subdir}."
                ))
                cam_name = vid_key.replace("observation.images.", "")
                if inpaint_video_path.exists():
                    try:
                        inpaint_frames = decode_video_frames(inpaint_video_path, query_ts, self.tolerance_s, self.video_backend)
                        item.setdefault("inpaint_pixel_values", {})[cam_name] = inpaint_frames.squeeze(0)
                    except Exception as e:
                        logging.warning(f"Inpaint video decode failed for {inpaint_video_path}: {e}")

            frames = decode_video_frames(video_path, query_ts, self.tolerance_s, self.video_backend)
            item[vid_key] = frames.squeeze(0)
            item[f"{vid_key}_path"] = str(video_path)
            item[f"{vid_key}_timesteps"] = query_ts

        return item

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx) -> dict:
        query_indices = None
        # Map global idx -> (episode position in self.episodes, local frame index).
        current_ep_idx = int(np.searchsorted(self._cum_to, idx, side="right"))
        ep_num = self.episodes[current_ep_idx] if self.episodes is not None else current_ep_idx
        ep_start = int(self._ep_from[current_ep_idx])
        ep_len = int(self._cum_to[current_ep_idx]) - ep_start
        local = idx - ep_start

        table = self._get_episode_table(ep_num)
        # current-frame row: one value per non-video column
        item = {}
        for col_name in table.column_names:
            val = table.column(col_name)[local].as_py()
            item[col_name] = val if isinstance(val, str) else torch.tensor(val)
        ep_idx = int(item["episode_index"]) if "episode_index" in item else ep_num

        if self.delta_indices is not None:
            # Episode-local query indices (clamped within [0, ep_len-1]) and padding flags.
            local_indices = {
                key: [max(0, min(ep_len - 1, local + d)) for d in delta_idx]
                for key, delta_idx in self.delta_indices.items()
            }
            padding = {
                f"{key}_is_pad": torch.BoolTensor(
                    [(local + d < 0) or (local + d >= ep_len) for d in delta_idx]
                )
                for key, delta_idx in self.delta_indices.items()
            }
            # Global query indices (for video timestamp computation downstream).
            query_indices = {
                key: [ep_start + li for li in l_idx] for key, l_idx in local_indices.items()
            }
            query_result = self._query_episode_table_local(table, local_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        if len(self.meta.video_keys) > 0:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, idx=idx, query_indices=query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}

        # Add task as a string
        task_idx = item["task_index"].item()
        item["task"] = self.meta.tasks[task_idx]
        return item

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Root: '{self.root}',\n"
            f"    Number of selected episodes: '{self.num_episodes}',\n"
            f"    Number of selected samples: '{self.num_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )


class MultiLeRobotDataset(torch.utils.data.Dataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`s.

    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        dataset_dirs: list[str],
        episodes: dict | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        inpaint_image_subdir: str | None = None,
    ):
        super().__init__()
        self.ds_names = list(dataset_dirs)
        self._datasets = [
            LeRobotDataset(
                root=ds_name,
                episodes=episodes[ds_name] if episodes else None,
                delta_timestamps=delta_timestamps,
                inpaint_image_subdir=inpaint_image_subdir,
            )
            for ds_name in self.ds_names
        ]

        # Disable any data keys that are not common across all of the datasets. Note: we may relax this
        # restriction in future iterations of this class. For now, this is necessary at least for being able
        # to use PyTorch's default DataLoader collate function.
        self.disabled_features = set()
        intersection_features = set(self._datasets[0].features)
        for ds in self._datasets:
            intersection_features.intersection_update(ds.features)
        if len(intersection_features) == 0:
            raise RuntimeError(
                "Multiple datasets were provided but they had no keys common to all of them. "
                "The multi-dataset functionality currently only keeps common keys."
            )
        for ds_name, ds in zip(self.ds_names, self._datasets, strict=True):
            extra_keys = set(ds.features).difference(intersection_features)
            if extra_keys:
                logging.warning(
                    f"keys {extra_keys} of {ds_name} were disabled as they are not contained in all the "
                    "other datasets."
                )
            self.disabled_features.update(extra_keys)

        self.delta_timestamps = delta_timestamps

    @property
    def num_frames(self) -> int:
        """Number of samples/frames."""
        return sum(d.num_frames for d in self._datasets)

    @property
    def num_episodes(self) -> int:
        """Number of episodes."""
        return sum(d.num_episodes for d in self._datasets)

    def get_episode_data(self, episode_idx: int) -> dict:
        """All non-video columns of one episode (index over the concatenated selected episodes)."""
        for dataset in self._datasets:
            if episode_idx < dataset.num_episodes:
                file = str(dataset.root / dataset.meta.get_data_file_path(dataset.episodes[episode_idx]))
                table = pq.read_table(str(file))

                result_dict = {}
                for col_name in table.column_names:
                    col = table[col_name]
                    try:
                        np_arr = col.to_numpy(zero_copy_only=True)
                    except Exception:
                        raw = col.to_numpy()
                        np_arr = np.stack(raw) if raw.dtype == object else raw
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="The given NumPy array is not writable",
                            category=UserWarning,
                        )
                        # deal with string in parquet file
                        if np_arr.dtype == 'O':
                            result_dict[col_name] = np_arr
                        else:
                            result_dict[col_name] = torch.from_numpy(np_arr)
                return result_dict
            else:
                episode_idx -= dataset.num_episodes
        raise IndexError(f"Episode index {episode_idx} out of bounds.")

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        # Determine which dataset to get an item from based on the index.
        start_idx = 0
        dataset_idx = 0
        for dataset in self._datasets:
            if idx >= start_idx + dataset.num_frames:
                start_idx += dataset.num_frames
                dataset_idx += 1
                continue
            break
        else:
            raise AssertionError("We expect the loop to break out as long as the index is within bounds.")
        item = self._datasets[dataset_idx][idx - start_idx]
        item["dataset_index"] = torch.tensor(dataset_idx)
        for data_key in self.disabled_features:
            if data_key in item:
                del item[data_key]
        return item

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  Dataset Names: '{self.ds_names}',\n"
            f"  Number of Samples: {self.num_frames},\n"
            f"  Number of Episodes: {self.num_episodes},\n"
            f")"
        )
