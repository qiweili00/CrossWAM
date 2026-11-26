"""Compare a training log against the loss curve of the paper run.

Usage:
  python reproduce/compare_curves.py reproduce/reference_curves/wam.csv <train.log> [--bin 1000]
  python reproduce/compare_curves.py reproduce/reference_curves/refiner.csv <train.log> [--bin 1000]
reference_curves/ holds the loss curves of the paper runs (task=crosswam_wam / crosswam_refiner),
in the CSV format of parse_loss.py. Prints the mean of each loss column over consecutive step
bins, reference vs this run, over the steps logged in both.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_loss import parse  # noqa: E402


def binned(rows, key, width):
    out = {}
    for r in rows:
        if key in r:
            out.setdefault(r["step"] // width, []).append(r[key])
    return {b: sum(v) / len(v) for b, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference_csv")
    ap.add_argument("train_log")
    ap.add_argument("--bin", type=int, default=1000)
    args = ap.parse_args()

    with open(args.reference_csv) as f:
        ref = [{k: (int(v) if k in ("epoch", "step") else float(v)) for k, v in r.items() if v != ""}
               for r in csv.DictReader(f)]
    repro = parse(args.train_log)
    # Only compare logged steps present in both runs, so a partially filled last bin of a
    # still-running job is not averaged against a full bin of the reference.
    common = {r["step"] for r in repro} & {r["step"] for r in ref}
    ref = [r for r in ref if r["step"] in common]
    repro = [r for r in repro if r["step"] in common]
    keys = [k for k in ref[0] if k not in ("epoch", "step", "lr")]
    print(f"{'steps':>13}  " + "  ".join(f"{k + ' ref/this':>30}" for k in keys))
    bins = sorted(set(r["step"] // args.bin for r in repro))
    tables = {k: (binned(ref, k, args.bin), binned(repro, k, args.bin)) for k in keys}
    for b in bins:
        cells = []
        for k in keys:
            o, r = tables[k][0].get(b), tables[k][1].get(b)
            cells.append(f"{'-' if o is None else f'{o:.4f}':>14} / {'-' if r is None else f'{r:.4f}':<13}")
        print(f"{b * args.bin:>6}-{(b + 1) * args.bin - 1:<6}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
