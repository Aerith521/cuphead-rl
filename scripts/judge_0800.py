"""The 08:00 check of 2026-12-17 (the user's rule, 2026-12-16 18:30), from the training logs (runs/<run>/episodes.csv):

- stages 1 and 3 "as good as stage 2": the last 1000 training episodes clear their stage >= 90%. Stage 2's final network
  (runs/salt_s2ab_ctrl, same training conditions: the shield steps in on doomed steps with chance 0.2) cleared 91.4%
  of its last 1000 and 90.5% of its last 2000; 90% is also stage 1's target in runs/plan_per_stage_20261216.md.
- stage 4 "passed": the HP curriculum is down to 2 (the 1-hit budget) and the last 300 episodes at 2 HP win >= 70%
  (stage 4's target in the same table).

Prints one JSON line: {"s1": {...}, "s3": {...}, "s4": {...}}; each has the rate, the episodes counted and the verdict.

    python scripts/judge_0800.py [--s1 salt_stage1_v2] [--s3 salt_stage3_v2] [--s4 salt_stage4_v2]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CLEAR_AT, CLEAR_N = 0.90, 1000
WIN_AT, WIN_N, BUDGET_HP = 0.70, 300, 2


def rows(run: str) -> list[dict]:
    p = Path("runs") / run / "episodes.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def clear_check(run: str) -> dict:
    r = rows(run)[-CLEAR_N:]
    rate = sum(int(e["max_phase"]) > int(e["start_stage"]) for e in r) / len(r) if r else 0.0
    return {"run": run, "episodes": len(r), "clear_rate": round(rate, 4),
            "reached": len(r) >= CLEAR_N and rate >= CLEAR_AT}


def win_check(run: str) -> dict:
    r = [e for e in rows(run) if int(e["start_hp"]) == BUDGET_HP][-WIN_N:]
    rate = sum(int(e["won"]) for e in r) / len(r) if r else 0.0
    return {"run": run, "episodes_at_2hp": len(r), "win_rate": round(rate, 4),
            "passed": len(r) >= WIN_N and rate >= WIN_AT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", default="salt_stage1_v2")
    ap.add_argument("--s3", default="salt_stage3_v2")
    ap.add_argument("--s4", default="salt_stage4_v2")
    a = ap.parse_args()
    print(json.dumps({"s1": clear_check(a.s1), "s3": clear_check(a.s3), "s4": win_check(a.s4)}))


if __name__ == "__main__":
    main()
