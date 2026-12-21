"""Progress of the four per-stage Saltbaker runs (salt_stage{1..4}_v1), read-only.

Each run starts its stage with its hit budget + 1 HP, so an episode either clears the stage within budget or dies.
Success = cleared (stages 1-3: max_phase > start_stage) or won (stage 4).
Prints per 0.5M-step bin: episodes, success %, hits/episode, median time of successful episodes, shielded/episode;
the last hour; the success trend over the last 4 bins; the lr now / at a given step; newest episode file per port.

    .venv/Scripts/python.exe scripts/per_stage_report.py [--runs 1,2,3,4] [--bin 500000]
"""
import argparse
import csv
import os
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PORTS = {1: (50556, 50557), 2: (50558, 50559), 3: (50560, 50561), 4: (50562, 50563)}
BUDGET = {1: 1, 2: 1, 3: 0, 4: 1}  # hits allowed in that stage (start HP = budget + 1)
PASS = {1: 90, 2: 90, 3: 70, 4: 70}  # success % in the last hour that counts as passing (agreed 12-16 00:30)


def load(stage: int):
    path = ROOT / "runs" / f"salt_stage{stage}_v1" / "episodes.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    col = lambda k: np.array([float(r[k]) for r in rows])
    d = {k: col(k) for k in ("global_step", "wall_s", "length", "won", "hits", "max_phase", "start_stage", "shielded")}
    d["ok"] = d["won"] > 0 if stage == 4 else d["max_phase"] > d["start_stage"]
    d["mtime"] = path.stat().st_mtime
    return d


def summarize(d, m):
    ok = d["ok"][m]
    n = int(m.sum())
    if n == 0:
        return n, float("nan"), float("nan"), float("nan"), float("nan")
    t_ok = d["length"][m][ok] / 15.0
    return (n, 100.0 * ok.mean(), d["hits"][m].mean(), float(np.median(t_ok)) if len(t_ok) else float("nan"),
            d["shielded"][m].mean())


def lr_info(stage: int, step: float) -> str:
    log = ROOT / "runs" / f"salt_stage{stage}_v1.log"
    txt = log.read_text(errors="replace") if log.exists() else ""
    m = re.findall(r"lr ([0-9.e-]+) x max\(1 - step/(\d+), 0\.05\)", txt)
    if not m:
        return "lr ?"
    lr, anneal = float(m[-1][0]), int(m[-1][1])
    return f"lr now {lr * max(1 - step / anneal, 0.05):.3g} (floor {0.05 * lr:.2g} from step {0.95 * anneal / 1e6:.2f}M)"


def newest_per_port(stage: int) -> str:
    d = ROOT / "data" / f"salt_stage{stage}_v1"
    out = []
    now = time.time()
    for p in PORTS[stage]:
        best = 0.0
        if d.exists():
            with os.scandir(d) as it:
                for e in it:
                    if f"_p{p}_" in e.name:
                        best = max(best, e.stat().st_mtime)
        out.append(f"{p}: " + (f"{(now - best) / 60:.0f} min ago" if best else "none"))
    return ", ".join(out)


def log_info(stage: int) -> tuple[float, int, int]:
    """Median entropy of the last 50 updates, 'lost the game' and Traceback counts in runs/salt_stageN_v1.log."""
    log = ROOT / "runs" / f"salt_stage{stage}_v1.log"
    txt = log.read_text(errors="replace") if log.exists() else ""
    ents = [float(x) for x in re.findall(r"^upd .*? ent ([0-9.]+)", txt, re.M)[-50:]]
    return (float(np.median(ents)) if ents else float("nan")), txt.count("lost the game"), txt.count("Traceback")


def trend(d, bin_steps: int, t_abs, nbins: int = 6):
    """OLS of success % on time (hours) over the last nbins step bins with >= 30 episodes: slope, its SE."""
    step = d["global_step"]
    pts = []
    for lo in np.arange(0, step[-1] + bin_steps, bin_steps):
        m = (step >= lo) & (step < lo + bin_steps)
        if m.sum() >= 30:
            pts.append((t_abs[m].mean() / 3600.0, 100.0 * d["ok"][m].mean()))
    if len(pts) < 3:
        return None
    x, y = np.array(pts[-nbins:]).T
    xc = x - x.mean()
    slope = float((xc * (y - y.mean())).sum() / (xc ** 2).sum())
    resid = y - (y.mean() + slope * xc)
    se = float(np.sqrt((resid ** 2).sum() / max(len(x) - 2, 1) / (xc ** 2).sum()))
    return slope, se, len(x), x[-1] - x[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="1,2,3,4")
    ap.add_argument("--bin", type=int, default=500_000)
    a = ap.parse_args()
    print(time.strftime("%m-%d %H:%M:%S"))
    for s in [int(x) for x in a.runs.split(",")]:
        d = load(s)
        print(f"\n=== stage {s} (budget {BUDGET[s]} hit{'s' if BUDGET[s] != 1 else ''}, pass line {PASS[s]}%) ===")
        if d is None:
            print("  no episodes yet")
            continue
        step, wall = d["global_step"], d["wall_s"]
        if np.any(np.diff(wall) < 0):  # resumed: wall_s restarted; keep the time axis of the last segment only
            print("  (wall_s restarts after a resume: hourly windows use the last segment only)")
        t_abs = d["mtime"] - wall[-1] + wall  # unix time of each episode's end (exact for the last segment)
        ent, lost, tb = log_info(s)
        print(f"  {len(step)} episodes, step {step[-1] / 1e6:.2f}M, {lr_info(s, step[-1])}")
        print(f"  entropy (median of last 50 updates) {ent:.2f}; 'lost the game' x{lost}, Traceback x{tb}")
        print(f"  newest episode file: {newest_per_port(s)}; episodes.csv written "
              f"{(time.time() - d['mtime']) / 60:.0f} min ago")
        print("     steps          eps  success%  hits/ep  t_clear_s  shielded/ep")
        ref4 = None
        for lo in np.arange(0, step[-1] + a.bin, a.bin):
            m = (step >= lo) & (step < lo + a.bin)
            n, sr, h, t, sh = summarize(d, m)
            if n:
                if lo == 4_000_000:
                    ref4 = sr
                print(f"  {lo / 1e6:5.2f}-{(lo + a.bin) / 1e6:5.2f}M {n:5d}  {sr:7.1f}  {h:7.2f}  {t:9.1f}  {sh:9.1f}")
        # hourly windows ending at each snapshot (snap_MMDD_HHMM.pt is the policy at the end of its window)
        run_dir = ROOT / "runs" / f"salt_stage{s}_v1"
        snaps = sorted(run_dir.glob("snap_*.pt"), key=lambda f: f.stat().st_mtime)
        edges = [t_abs[0] - 1] + [f.stat().st_mtime for f in snaps] + [time.time()]
        names = [f.name for f in snaps] + ["latest.pt (still training)"]
        print("  window ending   eps  success%  hits/ep  shielded/ep  steps            policy")
        wins = []
        for lo, hi, name in zip(edges[:-1], edges[1:], names):
            m = (t_abs > lo) & (t_abs <= hi)
            n, sr, h, t, sh = summarize(d, m)
            if n:
                wins.append((name, n, sr, step[m].min()))
                print(f"  {time.strftime('%H:%M', time.localtime(hi))}        {n:5d}  {sr:7.1f}  {h:7.2f}  {sh:9.1f}"
                      f"    {step[m].min() / 1e6:.2f}-{step[m].max() / 1e6:.2f}M  {name}")
        m = t_abs >= t_abs[-1] - 3600
        n, sr_last, h, t, sh = summarize(d, m)
        print(f"  last hour: {n} eps, success {sr_last:.1f}% -> {'PASS' if sr_last >= PASS[s] else 'below'} "
              f"the {PASS[s]}% line")
        tr = trend(d, a.bin, t_abs)
        if tr:
            slope, se, k, span = tr
            rising = slope >= 2.0 and slope > 2 * se
            print(f"  trend, last {k} bins ({span:.1f} h): {slope:+.1f} +- {se:.1f} points/h -> "
                  f"{'RISING' if rising else 'not rising'} (needs >= +2 and > 2 SE)")
        late = [w for w in wins if w[3] >= 6_000_000 and w[1] >= 30 and not w[0].startswith("latest")]
        if late:
            best = max(late, key=lambda w: w[2])
            flag = sr_last < best[2] - 5
            print(f"  best hour after 6M: {best[2]:.1f}% ({best[1]} eps) -> {best[0]}"
                  + ("; last hour is >5 points lower: evaluate that snapshot" if flag else "; last hour within 5"))
        if ref4 is not None:
            print(f"  reference 4.0-4.5M bin: {ref4:.1f}% (06:00 rule: 2 h in a row >10 points below it is a problem)")


if __name__ == "__main__":
    main()
