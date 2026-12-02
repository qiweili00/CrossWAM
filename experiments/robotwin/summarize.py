"""Success rates of a RoboTwin evaluation: per task and overall.

Usage:
  python experiments/robotwin/summarize.py <results_dir>
e.g.
  python experiments/robotwin/summarize.py evaluate_results/aloha_clean

results_dir is the output_root of an eval config (one column per run: default, raised, lowered)
or a single run directory in it. A task's success rate is read from its episode videos
<run>/<task>/episode*_success-<true|false>.mp4. The overall success rate is the mean over all
tasks of the config; tasks skipped for the embodiment (run_client.skipped_tasks) count as 0%.
A rate marked with * is not final: the task (or, for the overall rate, some task) has not finished
all its episodes yet.
"""

import argparse
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_client import DEFAULT_TASKS, skipped_tasks  # noqa: E402

EPISODE = re.compile(r"^episode\d+_seed-\d+_randomized-\w+_success-(true|false)\.mp4$")


def run_config(run_dir: Path):
    """(tasks, task_config, episodes per task) of a run, from the eval_config.yaml that
    run_client.py copies into it; None if the run has no config."""
    try:
        with open(run_dir / "eval_config.yaml") as f:
            cfg = yaml.safe_load(f)
        run = next(r for r in cfg["eval_runs"] if r["name"] == run_dir.name)
    except (OSError, KeyError, TypeError, StopIteration):
        return None
    defaults = cfg.get("defaults", {})
    params = {**defaults, **run.get("params", {})}
    tasks = run.get("tasks", defaults.get("tasks", DEFAULT_TASKS))
    return tasks, str(params.get("task_config", "")), int(params.get("eval_num_episodes", 100))


def summarize_run(run_dir: Path):
    """({task: (rate or None, final, skipped)}, overall rate or None, overall final)."""
    tasks, task_config, need = run_config(run_dir)
    skipped = skipped_tasks(task_config)
    per_task = {}
    for task in tasks:
        if task in skipped:
            per_task[task] = (0.0, True, True)
            continue
        task_dir = run_dir / task
        results = [m.group(1) == "true" for p in (task_dir.iterdir() if task_dir.is_dir() else [])
                   for m in [EPISODE.match(p.name)] if m]
        rate = 100.0 * sum(results) / len(results) if results else None
        per_task[task] = (rate, len(results) >= need, False)
    rates = [r for r, _, _ in per_task.values() if r is not None]
    overall = sum(rates) / len(rates) if rates else None
    return per_task, overall, all(final for _, final, _ in per_task.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", type=Path)
    root = ap.parse_args().results_dir

    if (root / "eval_config.yaml").is_file():  # a single run
        runs = [root]
    else:
        runs = [d for d in sorted(root.iterdir()) if (d / "eval_config.yaml").is_file()] if root.is_dir() else []
        if runs:  # order of the eval config
            with open(runs[0] / "eval_config.yaml") as f:
                order = [r["name"] for r in yaml.safe_load(f).get("eval_runs", [])]
            runs.sort(key=lambda d: order.index(d.name) if d.name in order else len(order))
    if not runs:
        sys.exit(f"No runs found in {root} (a run directory has the eval_config.yaml written by run_client.py)")

    summaries = {d.name: summarize_run(d) for d in runs}
    tasks = list(dict.fromkeys(t for per_task, _, _ in summaries.values() for t in per_task))

    def cell(rate, final, skipped=False):
        if skipped:
            return "0.0 (skipped)"
        return "-" if rate is None else f"{rate:.1f}{'' if final else '*'}"

    width = max(len(d.name) for d in runs) + 2
    print(f"{'task':28}" + "".join(f"{d.name:>{max(width, 15)}}" for d in runs))
    for task in tasks:
        cells = [cell(*summaries[d.name][0][task]) if task in summaries[d.name][0] else "" for d in runs]
        print(f"{task:28}" + "".join(f"{c:>{max(width, 15)}}" for c in cells))
    print("-" * (28 + max(width, 15) * len(runs)))
    print(f"{f'overall ({len(tasks)} tasks)':28}"
          + "".join(f"{cell(summaries[d.name][1], summaries[d.name][2]):>{max(width, 15)}}" for d in runs))
    skipped = [t for t in tasks if any(summaries[d.name][0].get(t, (0, 0, False))[2] for d in runs)]
    if skipped:
        print("skipped tasks count as 0%: RoboTwin's expert success check fails for them on this embodiment")
    if not all(summaries[d.name][2] for d in runs):
        print("* not final: not all episodes have finished")


if __name__ == "__main__":
    main()
