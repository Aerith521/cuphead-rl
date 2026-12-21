"""Training progress of a Saltbaker run, per start stage (reads runs/<run>/episodes.csv only).

    uv run python scripts/salt_report.py runs/salt_ppo_v1
    uv run python scripts/salt_report.py runs/salt_ppo_v1 --window 100000 --csv out.csv

For each window of training steps and each start stage: how many episodes started there, how often the
start stage was cleared (the run reached the next stage, or won), how many stages the runs cleared on
average, and the wins. "HP" is the player HP the curriculum asked for at the window's middle step
(from --hp-start/--hp-end/--hp-anneal-steps, the salt_ppo_v1 settings by default). Runs that log each
episode's start HP (salt_ppo_v2 on, --hp-adaptive) show the mean start HP per stage next to its clear rate.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

N_STAGES = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="runs/<name> (or its episodes.csv)")
    ap.add_argument("--window", type=int, default=250_000, help="training steps per row")
    ap.add_argument("--hp-start", type=int, default=9)
    ap.add_argument("--hp-end", type=int, default=4)
    ap.add_argument("--hp-anneal-steps", type=int, default=1_500_000)
    ap.add_argument("--csv", type=Path, default=None, help="also write the table here (for charts)")
    args = ap.parse_args()

    path = args.run if args.run.suffix == ".csv" else args.run / "episodes.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    if not rows or "start_stage" not in rows[0]:
        raise SystemExit(f"{path}: no episodes, or not a Saltbaker run (no start_stage column)")
    step = np.array([int(r["global_step"]) for r in rows])
    start = np.array([int(r["start_stage"]) for r in rows])
    reach = np.array([int(r["max_phase"]) for r in rows])
    won = np.array([int(r["won"]) for r in rows])
    hits = np.array([int(r["hits"]) for r in rows])
    length = np.array([int(r["length"]) for r in rows]) * 4 / 60  # frame_skip 4 -> seconds
    cleared = reach - start + won  # stages finished in the episode
    has_hp = "start_hp" in rows[0] and rows[0]["start_hp"] not in ("", None)
    shp = np.array([int(r["start_hp"] or 0) for r in rows]) if has_hp else None

    def hp_at(s: float) -> int:
        if args.hp_anneal_steps <= 0:
            return args.hp_start
        f = min(s / args.hp_anneal_steps, 1.0)
        return int(round(args.hp_start + (args.hp_end - args.hp_start) * f))

    hdr = f"{'steps':>17s} {'HP':>3s} {'eps':>5s} {'len':>5s}"
    for k in range(N_STAGES):
        hdr += f" | {'from ' + str(k + 1) + (': clear @HP (n)' if has_hp else ': clear (n)'):>17s}"
    hdr += f" | {'stages/ep':>9s} {'wins':>5s}"
    print(f"{path}  ({len(rows)} episodes, {step[-1]:,} steps, {float(rows[-1]['wall_s']) / 3600:.1f} h)")
    print(hdr)
    out = []
    for lo in range(0, int(step[-1]) + 1, args.window):
        hi = lo + args.window
        m = (step > lo) & (step <= hi)
        if not m.any():
            continue
        hp_col = f"{'adp':>3s}" if has_hp else f"{hp_at((lo + hi) / 2):3d}"
        line = f"{lo:>8,}-{min(hi, int(step[-1])):<8,} {hp_col} {m.sum():5d} {length[m].mean():4.0f}s"
        rec = {"step_from": lo, "step_to": hi, "hp": hp_at((lo + hi) / 2), "episodes": int(m.sum())}
        for k in range(N_STAGES):
            mk = m & (start == k)
            if mk.any():
                rate = float((cleared[mk] > 0).mean())
                if has_hp:
                    line += f" | {rate:4.0%} @{shp[mk].mean():4.1f} ({mk.sum():4d})"
                    rec[f"hp_from_{k + 1}"] = round(float(shp[mk].mean()), 2)
                else:
                    line += f" | {rate:9.0%} ({mk.sum():4d})"
                rec[f"clear_from_{k + 1}"] = round(rate, 4)
            else:
                line += f" | {'-':>9s} ({0:4d})"
                rec[f"clear_from_{k + 1}"] = ""
                if has_hp:
                    rec[f"hp_from_{k + 1}"] = ""
            rec[f"n_from_{k + 1}"] = int(mk.sum())
        line += f" | {cleared[m].mean():9.2f} {won[m].sum():5d}"
        rec.update(stages_per_episode=round(float(cleared[m].mean()), 4), wins=int(won[m].sum()),
                   hits=round(float(hits[m].mean()), 2))
        print(line)
        out.append(rec)

    # the furthest any run got, and wins by start stage
    print("\nfurthest stage reached / wins, by start stage (whole run):")
    for k in range(N_STAGES):
        mk = start == k
        if mk.any():
            dist = np.bincount(reach[mk], minlength=N_STAGES)[k:]
            parts = ", ".join(f"stage {k + 1 + i}: {n}" for i, n in enumerate(dist))
            print(f"  from {k + 1}: {mk.sum()} episodes, ended in {parts}; wins {won[mk].sum()}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        print(f"table written to {args.csv}")


if __name__ == "__main__":
    main()
