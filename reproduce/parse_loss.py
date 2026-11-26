"""Parse the step/loss lines of a training log (scripts/train.py output, rich-wrapped) into a CSV.

Usage:
  python reproduce/parse_loss.py <train.log> <out.csv>
Writes one row per logged step with epoch, step, lr and every loss* / action_loss value.
"""
import csv
import re
import sys

STEP = re.compile(r"epoch=(\d+) step=(\d+)/(\d+)")
KV = re.compile(r"\b(loss(?:_[a-z_]+)?|action_loss|lr)=([-+0-9.eE]+)")


def parse(path):
    rows, cur = [], None
    for line in open(path, errors="replace"):
        m = STEP.search(line)
        if m:
            if cur:
                rows.append(cur)
            cur = {"epoch": int(m.group(1)), "step": int(m.group(2))}
        if cur is not None:
            for k, v in KV.findall(line):
                cur.setdefault(k, float(v))
    if cur:
        rows.append(cur)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"Usage: python {sys.argv[0]} <train.log> <out.csv>")
    rows = parse(sys.argv[1])
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("epoch", "step"), k))
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {sys.argv[2]}")
