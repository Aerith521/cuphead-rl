"""Hourly report of an overnight full-fight run (salt_full_v1) from its per-episode data (data/<run>/*.npz).

Per hour of wall time: stage-1 hits/min and time for episodes that start at stage 1 (compare v6: 3.0-3.2 hits/min,
~40 s), the HP left on entering stage 4, and the shield / speed figures from the training log.

    .venv/Scripts/python.exe scripts/full_run_report.py salt_full_v1
"""
import glob
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cuphead_rl import protocol as P  # noqa: E402

STEP_S = 4 / 60.0   # frame_skip 4 at 60 fps


def episode_stats(path):
    z = np.load(path, allow_pickle=True)
    raw = z["raw"]
    stage = raw[:, P.I_STAGE_ORD].astype(int)
    hp = raw[:, P.I_P_HP]
    out = {"t": os.path.getmtime(path), "start": int(max(stage[0], 0)), "hp0": float(hp[0])}
    if out["start"] == 0:
        s1 = np.flatnonzero(stage == 0)
        left = np.flatnonzero(stage >= 1)
        out["s1_done"] = left.size > 0
        out["s1_s"] = (s1[-1] + 1) * STEP_S if s1.size else 0.0
        end = left[0] if left.size else len(hp) - 1
        out["s1_hits"] = float(np.clip(-np.diff(hp[:end + 1]), 0, None).sum())
    s4 = np.flatnonzero(stage >= 3)
    out["hp_s4"] = float(hp[s4[0]]) if s4.size else None
    return out


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "salt_full_v1"
    eps = [episode_stats(f) for f in sorted(glob.glob(f"data/{run}/*.npz"))]
    if not eps:
        print("no episodes yet")
        return
    by_hour = defaultdict(list)
    for e in eps:
        by_hour[time.strftime("%m-%d %H:00", time.localtime(e["t"]))].append(e)
    # training log: steps/s (2048 / (collect + update)) and shield % per hour of the log's updates
    log = open(f"runs/{run}.log", encoding="utf-8", errors="replace").read().splitlines()
    print(f"{run}: {len(eps)} episodes")
    print(f"{'hour':12s} {'eps':>4s} {'s1 eps':>6s} {'s1 hits/min':>11s} {'s1 time med':>11s} {'s1 cleared':>10s} "
          f"{'to s4':>6s} {'HP entering s4 (stage-1 starts): mean | 1 2 3 4 5 6 7 8 9':40s}")
    for h in sorted(by_hour):
        es = by_hour[h]
        s1 = [e for e in es if e["start"] == 0]
        s1_min = sum(e["s1_s"] for e in s1) / 60
        hpm = sum(e["s1_hits"] for e in s1) / s1_min if s1_min else float("nan")
        done = [e for e in s1 if e["s1_done"]]
        med = np.median([e["s1_s"] for e in done]) if done else float("nan")
        s4 = [e["hp_s4"] for e in s1 if e["hp_s4"] is not None]   # whole fights from 9 HP, as in real fights
        hist = " ".join(f"{sum(1 for v in s4 if round(v) == k):d}" for k in range(1, 10))
        print(f"{h:12s} {len(es):4d} {len(s1):6d} {hpm:11.2f} {med:10.1f}s {100 * len(done) / max(len(s1), 1):9.0f}% "
              f"{100 * len(s4) / max(len(s1), 1):5.0f}% {np.mean(s4) if s4 else float('nan'):5.2f} | {hist}")
    upd = [l for l in log if l.startswith("upd ")]
    tail = upd[-50:]
    sps = [2048 / (float(m.group(1)) + float(m.group(2))) for l in tail
           if (m := re.search(r"collect +([\d.]+)s .*update +([\d.]+)s", l))]
    sh = [float(m.group(1)) for l in tail if (m := re.search(r"shield +([\d.]+)%", l))]
    if upd:
        print(f"last update: {upd[-1][:40].strip()} | last {len(tail)} updates: {np.median(sps):.0f} steps/s overall "
              f"(median), shield {np.mean(sh):.1f}% (mean)")
    snaps = sorted(glob.glob(f"runs/{run}/snap_*.pt"))
    print("snapshots:", ", ".join(os.path.basename(s) for s in snaps) or "none yet")


if __name__ == "__main__":
    main()
