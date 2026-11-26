"""Compare RoboTwin eval results with the CrossWAM paper numbers (Tables 1 and 4).

Settings (runs of make_eval_configs.py):
  * Default = run z1.35; Raised / Lowered = runs z1.50_from1.35 / z1.20_from1.35, which sweep
    the head camera from 1.35 to 1.50 / 1.20 over their episodes (the paper ran each sweep as
    five runs of 20 episodes; same height per episode, other scenes);
  * the success rate is over all 50 tasks, so for Franka (46 runnable tasks) and ARX random (48)
    the tasks RoboTwin can't run count as 0: paper value = mean over runnable tasks * n / 50.
    E.g. per-task means of 35.3 / 29.2 / 30.5 on Franka give 32.5 / 26.9 / 28.1.
A task counts once it has all its episodes (--episodes_default for Default, --episodes_shifted
for Raised / Lowered, as in make_eval_configs.py). A cell is final once every task has finished;
"(n/N)" marks a partial mean over the n finished tasks.

Usage:
  python reproduce/paper_compare.py [results_root] [--episodes_default 100] [--episodes_shifted 100] [--csv out.csv]
results_root (default ./evaluate_results) holds one results directory per eval config, i.e. the
output_root of experiments/robotwin/configs/<scene>.yaml and <scene>_wam_only.yaml
(aloha_clean, aloha_clean_wam_only, ..., franka_random_wam_only).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_eval_configs import DEFAULT_Z, LOWERED_Z, RAISED_Z, SCENES, run_name, tasks_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EP = re.compile(r"_success-(true|false)\.mp4$")
# setting -> run name
GROUPS = {"default": run_name(DEFAULT_Z, DEFAULT_Z), "raised": run_name(RAISED_Z, DEFAULT_Z),
          "lowered": run_name(LOWERED_Z, DEFAULT_Z)}
# (default, raised, lowered); Table 4 = clean scenes, Table 1 = randomized scenes.
PAPER = {
    "aloha_clean": (92.0, 81.4, 68.3), "arx_clean": (73.4, 62.2, 53.7), "franka_clean": (32.5, 26.9, 28.1),
    "aloha_random": (91.5, 81.1, 72.0), "arx_random": (71.2, 60.7, 56.7), "franka_random": (33.0, 26.4, 28.5),
}


def task_rates(run_dir: Path, need: int):
    """Success rate of every task in run_dir that has at least `need` episodes."""
    rates = []
    for t in sorted(run_dir.iterdir()) if run_dir.is_dir() else []:
        if t.is_dir():
            r = [m.group(1) == "true" for p in t.iterdir() for m in [EP.search(p.name)] if m]
            if len(r) >= need:
                rates.append(100.0 * sum(r) / len(r))
    return rates


def cell(results_dir: Path, ntask: int, run: str, need: int):
    """(value on the paper's 50-task scale, finished tasks, total tasks)."""
    rates = task_rates(results_dir / run, need)
    if not rates:
        return None, 0, ntask
    return sum(rates) / len(rates) * ntask / 50, len(rates), ntask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_root", nargs="?", default=str(ROOT / "evaluate_results"))
    ap.add_argument("--episodes_default", type=int, default=100, help="episodes per task at z=1.35")
    ap.add_argument("--episodes_shifted", type=int, default=100, help="episodes per task in the raised / lowered sweeps")
    ap.add_argument("--csv")
    args = ap.parse_args()
    results_root = Path(args.results_root)

    rows = []
    fmt = lambda c: "-" if c[0] is None else (f"{c[0]:.1f}" if c[1] == c[2] else f"{c[0]:.1f} ({c[1]}/{c[2]})")
    print(f"{'scene':14} {'setting':8} {'paper':>6} {'WAM+refiner':>20} {'diff':>6} {'WAM only':>20}")
    for scene, task_config in SCENES.items():
        ntask = len(tasks_for(task_config))
        for gi, (g, run) in enumerate(GROUPS.items()):
            paper = PAPER[scene][gi]
            need = args.episodes_default if g == "default" else args.episodes_shifted
            ref = cell(results_root / scene, ntask, run, need)
            wo = cell(results_root / f"{scene}_wam_only", ntask, run, need)
            diff = f"{ref[0] - paper:+.1f}" if ref[0] is not None and ref[1] == ref[2] else ""
            print(f"{scene:14} {g:8} {paper:6.1f} {fmt(ref):>20} {diff:>6} {fmt(wo):>20}")
            rows.append([scene, g, paper, ref[0], ref[1], ref[2], wo[0], wo[1], wo[2]])
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene", "setting", "paper", "refine", "refine_done", "refine_total",
                        "wam_only", "wam_only_done", "wam_only_total"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
