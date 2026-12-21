"""Summarize saved episode data, one line per folder plus a total.

    uv run python scripts/data_stats.py                 # every folder under data/ and demos/
    uv run python scripts/data_stats.py data/goopy_ppo_v2 demos --check
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.dataset import check_episode, episode_files, load_episode

ROOT = Path(__file__).resolve().parent.parent


def summarize(files: list[Path], check: bool) -> dict:
    s = {"episodes": 0, "steps": 0, "mb": 0.0, "wins": 0, "end_hp": [], "phases": Counter(),
         "sources": Counter(), "bad": 0}
    for f in files:
        try:
            ep = load_episode(f)
            if check:
                check_episode(ep)
        except Exception as e:  # noqa: BLE001
            s["bad"] += 1
            print(f"  bad file {f.name}: {e}")
            continue
        s["episodes"] += 1
        s["steps"] += len(ep["actions"])
        s["mb"] += f.stat().st_size / 1e6
        s["wins"] += ep["won"]
        s["sources"][ep["source"]] += 1
        if "raw" in ep:
            raw = ep["raw"]
            s["end_hp"].append(float(raw[-1, P.I_BOSS_HP]) / max(float(raw[-1, P.I_BOSS_HP_MAX]), 1.0))
            s["phases"][int(raw[:, P.I_BOSS_PHASE].max())] += 1
    return s


def line(label: str, s: dict) -> str:
    hp = f"{np.mean(s['end_hp']):.0%}" if s["end_hp"] else "-"
    phases = " ".join(f"p{k}:{v}" for k, v in sorted(s["phases"].items()))
    src = " ".join(f"{k}:{v}" for k, v in s["sources"].most_common())
    bad = f"  BAD {s['bad']}" if s["bad"] else ""
    return (f"{label:28s} {s['episodes']:6d} ep {s['steps']:9d} steps {s['mb']:8.1f} MB  wins {s['wins']:3d}  "
            f"boss hp at end {hp:>4s}  furthest phase {phases}  [{src}]{bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", type=Path)
    ap.add_argument("--check", action="store_true", help="also check that every file's arrays line up")
    args = ap.parse_args()
    dirs = args.dirs or [d for base in (ROOT / "data", ROOT / "demos") if base.is_dir()
                         for d in ([base] if any(base.glob("*.npz")) else sorted(p for p in base.iterdir() if p.is_dir()))]
    if not dirs:
        raise SystemExit("no data yet (data/ and demos/ are empty)")
    total = None
    for d in dirs:
        s = summarize(episode_files(d), args.check)
        print(line(d.name, s))
        if total is None:
            total = s
        else:
            for k in ("episodes", "steps", "mb", "wins", "bad"):
                total[k] += s[k]
            total["end_hp"] += s["end_hp"]
            total["phases"] += s["phases"]
            total["sources"] += s["sources"]
    if len(dirs) > 1:
        print(line("total", total))
    print("phase numbers: 0 small slime, 1 big slime, 2 tombstone")


if __name__ == "__main__":
    main()
