"""Stage-2 A/B for the hit cut (scripts/train_s2_ab.ps1, scripts/run_s2_ab.sh), read-only.

Training (runs/salt_s2ab_{ctrl,cut}/episodes.csv), per half hour of training: episodes, success % (stage 2 cleared
within the 1-hit budget, i.e. not dead), hits per episode, hits per minute in stage 2, rule-shield interventions per
episode, median seconds of a cleared episode. Returns are not compared: the two arms pay different rewards.
Note: 20% of training episodes start 10 s into the stage and the shield steps in with chance 0.2, so training success
is higher than in the eval.

Eval (runs/ab_{start,ctrl,cut}_N/episodes.csv from runs/jobs_s2_ab_eval.txt), per network and shield arm: episodes,
cleared % +- standard error, hits/min +- standard error (per episode), mean seconds of a cleared episode.

    .venv/Scripts/python.exe -I scripts/s2_ab_report.py [--bin-min 30]
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("ctrl", "cut")


def rows(path: Path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def training(bin_min: float) -> None:
    for arm in ARMS:
        rs = rows(ROOT / "runs" / f"salt_s2ab_{arm}" / "episodes.csv")
        print(f"\n=== training {arm}: {len(rs)} episodes"
              + (f", {int(rs[-1]['global_step']):,} steps, {float(rs[-1]['wall_s']) / 3600:.2f} h" if rs else ""))
        if not rs:
            continue
        print(f"{'hours':>11} {'eps':>5} {'success':>8} {'hits/ep':>8} {'hits/min':>9} {'shield/ep':>10} {'clear s':>8}")
        wall = np.array([float(r["wall_s"]) for r in rs])
        ok = np.array([int(r["max_phase"]) > int(r["start_stage"]) for r in rs])
        hits = np.array([float(r["hits"]) for r in rs])
        mins = np.array([int(r["length"]) / 900.0 for r in rs])  # one step = 4 frames at 60 fps
        sh = np.array([float(r.get("shielded") or 0) for r in rs])
        b = (wall // (bin_min * 60)).astype(int)
        for k in range(b.max() + 1):
            m = b == k
            if not m.any():
                continue
            secs = np.median(mins[m & ok]) * 60 if (m & ok).any() else float("nan")
            print(f"{k * bin_min / 60:5.1f}-{(k + 1) * bin_min / 60:<5.1f} {m.sum():5d} {ok[m].mean():8.1%} "
                  f"{hits[m].mean():8.2f} {hits[m].sum() / max(mins[m].sum(), 1e-9):9.2f} {sh[m].mean():10.2f} {secs:8.0f}")


def evaluation() -> None:
    nets = ("start", "ctrl", "cut")
    found = {n: sorted(glob.glob(str(ROOT / "runs" / f"ab_{n}_*" / "episodes.csv"))) for n in nets}
    if not any(found.values()):
        print("\n(no eval yet: runs/ab_*/episodes.csv)")
        return
    print(f"\n=== eval on stage 2, HP 2 (plain = no shield, s2 = rule shield on every doomed step)")
    print(f"{'net':6s} {'arm':5s} {'eps':>4} {'cleared':>14} {'hits/min':>14} {'clear s':>8}  jobs")
    for n in nets:
        rs = [r for p in found[n] for r in rows(Path(p))]
        for arm in ("plain", "s2"):
            a = [r for r in rs if r["arm"] == arm]
            if not a:
                continue
            c = np.array([r["cleared"] == "True" for r in a], float)
            hpm = np.array([float(r["hits_per_min"]) for r in a])
            secs = [float(r["stage1_minutes"]) * 60 for r in a if r["cleared"] == "True"]
            se_c = np.sqrt(c.mean() * (1 - c.mean()) / len(c))
            se_h = hpm.std(ddof=1) / np.sqrt(len(hpm)) if len(hpm) > 1 else 0.0
            print(f"{n:6s} {arm:5s} {len(a):4d} {c.mean():7.1%} +-{se_c:5.1%} {hpm.mean():7.2f} +-{se_h:5.2f} "
                  f"{np.mean(secs) if secs else float('nan'):8.1f}  {len(found[n])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-min", type=float, default=30.0)
    a = ap.parse_args()
    training(a.bin_min)
    evaluation()


if __name__ == "__main__":
    main()
