"""Success rates of RoboTwin eval results, per run (default / lowered / raised head camera).

Reads every <results_dir>/<run>/<task>/episode*_success-*.mp4 (one per finished episode) and
prints, for each run, the mean of the per-task success rates with the number of episodes and
tasks, one column per results directory.

Usage:
  python reproduce/summarize.py name=results_dir [name=results_dir ...] [--num_tasks N] [--csv out.csv]
e.g.
  python reproduce/summarize.py refiner=evaluate_results/aloha_clean \\
      wam_only=evaluate_results/aloha_clean_wam_only
results_dir is the output_root of an eval config (runs z1.35, z1.20_from1.35, z1.50_from1.35).
The mean over the three runs is printed once every run has all its tasks; the expected task
count is read from the eval_config.yaml that run_client.py copies into each run, else taken from
--num_tasks.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_eval_configs import DEFAULT_Z, LOWERED_Z, RAISED_Z, TASKS, run_name, tasks_for  # noqa: E402

# (row label, run name)
RUNS = [("default", run_name(DEFAULT_Z, DEFAULT_Z)), ("lowered", run_name(LOWERED_Z, DEFAULT_Z)),
        ("raised", run_name(RAISED_Z, DEFAULT_Z))]
EPISODE = re.compile(r"^episode\d+_seed-\d+_randomized-\w+_success-(true|false)\.mp4$")


def run_stats(run_dir: Path):
    """(success rate %, episodes, tasks) over the tasks in run_dir; None if nothing finished.

    The rate is the mean of per-task success rates, so partially finished runs (where quick
    tasks have more episodes done) are not skewed toward those tasks. With equal episodes
    per task it equals the pooled rate.
    """
    rates, n = [], 0
    if not run_dir.is_dir():
        return None
    for task_dir in run_dir.iterdir():
        if not task_dir.is_dir():
            continue
        results = [EPISODE.match(p.name) for p in task_dir.iterdir()]
        results = [m.group(1) == "true" for m in results if m]
        if results:
            rates.append(100.0 * sum(results) / len(results))
            n += len(results)
    return (sum(rates) / len(rates), n, len(rates)) if rates else None


def expected_tasks(run_dir: Path):
    """Number of tasks of the run, from its eval_config.yaml; None if unknown."""
    try:
        with open(run_dir / "eval_config.yaml") as f:
            cfg = yaml.safe_load(f)
        run = next(r for r in cfg["eval_runs"] if r["name"] == run_dir.name)
    except (OSError, KeyError, TypeError, StopIteration):
        return None
    defaults = cfg.get("defaults", {})
    task_config = {**defaults, **run.get("params", {})}.get("task_config", "")
    runnable = tasks_for(str(task_config))
    return sum(1 for t in run.get("tasks", defaults.get("tasks", TASKS)) if t in runnable)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="name=results_dir")
    ap.add_argument("--num_tasks", type=int, default=50,
                    help="tasks per run when a run has no eval_config.yaml (Franka: 46, ARX random: 48)")
    ap.add_argument("--csv")
    args = ap.parse_args()
    columns = []
    for r in args.roots:
        name, path = r.split("=", 1)
        columns.append((name, Path(path)))

    rows = []
    for label, run in RUNS:
        row = {"run": label}
        for name, root in columns:
            d = root / run
            row[name] = run_stats(d)
            row[name + "/expected"] = (expected_tasks(d) if d.is_dir() else None) or args.num_tasks
        rows.append(row)

    names = [n for n, _ in columns]
    fmt = lambda s: "-" if s is None else f"{s[0]:5.1f} ({s[1]:4d} ep/{s[2]:2d} t)"
    print(f"{'run':>7}  " + "  ".join(f"{n:>24}" for n in names))
    for row in rows:
        print(f"{row['run']:>7}  " + "  ".join(f"{fmt(row[n]):>24}" for n in names))
    means = {}
    for n in names:
        # Only report a mean once every run has all tasks; partial runs are biased
        # toward whichever tasks the clients happened to run first.
        complete = all(r[n] and r[n][2] >= r[n + "/expected"] for r in rows)
        means[n] = sum(r[n][0] for r in rows) / len(rows) if complete else None
    print(f"{'mean':>7}  " + "  ".join(f"{'-' if means[n] is None else f'{means[n]:5.1f}':>24}" for n in names))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run"] + [f"{n}_{k}" for n in names for k in ("success_rate", "episodes", "tasks")])
            for row in rows:
                w.writerow([row["run"]] + [v for n in names for v in (row[n] or (None, None, None))])


if __name__ == "__main__":
    main()
