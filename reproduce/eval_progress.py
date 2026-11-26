"""Remaining episodes of RoboTwin eval configs, counted from the result files.

For every (run, task) of each config, counts the finished episodes
(<output_root>/<run>/<task>/episode*_success-*.mp4) against the run's eval_num_episodes.

Usage:
  python reproduce/eval_progress.py <eval_config.yaml> [<eval_config.yaml> ...] [--ignore task@z ...]
e.g. python reproduce/eval_progress.py experiments/robotwin/configs/*.yaml
Exit code 0 when every (run, task) has all its episodes (ignored ones excluded), else 1.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_eval_configs import TASKS, tasks_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EP = re.compile(r"^episode\d+_seed-\d+_randomized-\w+_success-(true|false)\.mp4$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="eval configs (experiments/robotwin/configs/*.yaml)")
    ap.add_argument("--ignore", nargs="*", default=[], help="task@z entries to skip, e.g. blocks_ranking_rgb@1.35")
    args = ap.parse_args()
    ignore = set(args.ignore)

    total_left = 0
    for f in args.configs:
        with open(f) as fh:
            cfg = yaml.safe_load(fh)
        output_root = Path(cfg.get("output_root", "evaluate_results"))
        if not output_root.is_absolute():
            output_root = ROOT / output_root
        defaults = cfg.get("defaults", {})
        left = []
        for run in cfg["eval_runs"]:
            params = {**defaults, **run.get("params", {})}
            z, eps = params["head_camera_z"], params["eval_num_episodes"]
            runnable = tasks_for(str(params.get("task_config", "")))
            for task in run.get("tasks", defaults.get("tasks", TASKS)):
                if task not in runnable or f"{task}@{z:.2f}" in ignore:
                    continue
                d = output_root / run["name"] / task
                n = sum(1 for p in os.listdir(d) if EP.match(p)) if d.is_dir() else 0
                if n < eps:
                    left.append((f"{task}@{z:.2f}", n, eps))
        n_left = sum(eps - n for _, n, eps in left)
        total_left += n_left
        print(f"{Path(f).name}: {n_left} episodes left in {len(left)} tasks "
              f"{[f'{k}:{n}/{eps}' for k, n, eps in left[:4]]}")
    print(f"total episodes left: {total_left}")
    sys.exit(0 if total_left == 0 else 1)


if __name__ == "__main__":
    main()
