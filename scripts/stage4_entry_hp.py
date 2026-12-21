"""How much HP is left when a full Saltbaker fight reaches stage 4, and how many fights end in stages 1-3?

Sources:
  * recorded training episodes (data/<run>/*.npz) that start at stage 1: raw[:, I_STAGE_ORD] and raw[:, I_P_HP]
    give the player's HP on entering stages 2/3/4 (the stochastic training policy, with its shield);
  * full-fight evals (runs/<name>/episodes.csv with "reached" / "won"; newer ones also have hp_enter_s2..s4).
Also estimates the stage-4 win rate needed at each entry HP from the stage-4 tests at fixed HP.

    uv run python scripts/stage4_entry_hp.py --data salt_ppo_v6 --evals cmp_full_switch2c_a cmp_full_switch2c_b
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import Counter
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P

ROOT = Path(__file__).resolve().parents[1]


def from_recordings(run: str, last: int) -> list[dict]:
    files = sorted(glob.glob(str(ROOT / "data" / run / "*.npz")))[-last:]
    out = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        raw = z["raw"]
        if raw.shape[1] <= P.I_STAGE_ORD:
            continue
        st, hp = raw[:, P.I_STAGE_ORD].astype(int), raw[:, P.I_P_HP]
        if st[0] != 0:
            continue
        row = {"start_hp": float(hp[0]), "won": bool(z["won"]), "reached": int(st.max()) + 1,
               "truncated": bool(z["truncated"])}
        for k in (1, 2, 3):
            i = np.flatnonzero(st == k)
            row[f"hp_enter_s{k + 1}"] = float(hp[i[0]]) if len(i) else None
        out.append(row)
    return out


def from_evals(names: list[str]) -> list[dict]:
    out = []
    for n in names:
        for r in csv.DictReader(open(ROOT / "runs" / n / "episodes.csv", encoding="utf-8")):
            row = {"name": n, "won": r["won"] == "True", "reached": int(r["reached"]), "hits_total": int(r["hits_total"])}
            for k in (2, 3, 4):
                v = r.get(f"hp_enter_s{k}", "")
                row[f"hp_enter_s{k}"] = float(v) if v not in ("", None) else None
            out.append(row)
    return out


def report(rows: list[dict], title: str) -> None:
    n = len(rows)
    if not n:
        print(f"\n== {title}: no fights")
        return
    reach = Counter(r["reached"] for r in rows)
    lost_early = sum(1 for r in rows if r["reached"] < 4 and not r["won"])
    print(f"\n== {title}: {n} fights, won {sum(r['won'] for r in rows)}")
    print(f"   ended in stage 1/2/3/4: {reach[1]}/{reach[2]}/{reach[3]}/{reach[4]}  -> lost before stage 4: "
          f"{lost_early}/{n} = {lost_early / n:.0%}")
    for k in (2, 3, 4):
        v = [r[f"hp_enter_s{k}"] for r in rows if r.get(f"hp_enter_s{k}") is not None]
        if v:
            c = Counter(int(x) for x in v)
            print(f"   HP on entering stage {k} ({len(v)} fights): mean {np.mean(v):.2f}, median {np.median(v):.0f}, "
                  f"dist {dict(sorted(c.items()))}")
    v4 = [r for r in rows if r.get("hp_enter_s4") is not None]
    if v4:
        for h in sorted({int(r['hp_enter_s4']) for r in v4}):
            g = [r for r in v4 if int(r["hp_enter_s4"]) == h]
            print(f"     entered stage 4 with {h} HP: {len(g):3d} fights, won {sum(r['won'] for r in g)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=["salt_ppo_v6"])
    ap.add_argument("--last", type=int, default=100000, help="only the last N recordings of each run")
    ap.add_argument("--evals", nargs="*", default=[])
    a = ap.parse_args()
    for run in a.data:
        rows = from_recordings(run, a.last)
        by_hp = Counter(int(r["start_hp"]) for r in rows)
        print(f"\n### training recordings {run}: {len(rows)} fights from stage 1, start HP {dict(sorted(by_hp.items()))}")
        for h in sorted(by_hp):
            report([r for r in rows if int(r["start_hp"]) == h], f"{run}, start {h} HP")
    if a.evals:
        report(from_evals(a.evals), "full-fight evals " + ", ".join(a.evals))


if __name__ == "__main__":
    main()
