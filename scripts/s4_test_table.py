"""Table of eval_shield results from runs/<name>.log (one row per test): wins, hits per win, hits/min, pit falls.

    uv run python scripts/s4_test_table.py cmp_s4_spec2c_hp4_live dr_s4h_live ...
    uv run python scripts/s4_test_table.py --best v2n_snap_1214_2136 v2n_snap_1214_2236 ...
        (--best: prints the prefix whose <prefix>_hp4_settled + <prefix>_hp4_live wins are highest)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stats(name: str) -> dict | None:
    p = ROOT / "runs" / f"{name}.log"
    if not p.exists():
        return None
    L = [l for l in p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.startswith("ep ")]
    if not L:
        return None
    won = [("WON" in l) for l in L]
    hits = [int(re.search(r",\s+(\d+) hits", l).group(1)) for l in L]
    secs = [float(re.search(r"(\d+)s in stage", l).group(1)) for l in L]
    pits = [int(re.search(r"(\d+) pit falls", l).group(1)) for l in L]
    hw = [h for h, w in zip(hits, won) if w]
    return {"n": len(L), "wins": sum(won), "hits_win": float(np.median(hw)) if hw else float("nan"),
            "hits_min": 60 * sum(hits) / max(sum(secs), 1), "pit_min": 60 * sum(pits) / max(sum(secs), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--best", action="store_true")
    a = ap.parse_args()
    if a.best:
        score = {}
        for pre in a.names:
            s, l = stats(f"{pre}_hp4_settled"), stats(f"{pre}_hp4_live")
            if s and l:
                score[pre] = (s["wins"] + l["wins"], l["wins"])
        best = max(score, key=lambda k: (score[k], a.names.index(k)))   # ties -> the later checkpoint
        print(best)
        return
    print(f"| test | wins | hits per win (median) | hits/min | pit falls/min |\n|---|---|---|---|---|")
    for n in a.names:
        s = stats(n)
        if s is None:
            print(f"| {n} | (missing) | | | |")
        else:
            print(f"| {n} | {s['wins']}/{s['n']} | {s['hits_win']:.1f} | {s['hits_min']:.1f} | {s['pit_min']:.2f} |")


if __name__ == "__main__":
    main()
