"""In-game check of fast resets (plugin >= 0.3.4): the same resets with reset_speed 1 and k, side by side.

    uv run python scripts/check_fast_reset.py              # k = 4, 4 resets per start stage and speed
    uv run python scripts/check_fast_reset.py --k 6 --reps 6

Needs the Saltbaker fight loaded and no trainer connected. For every start stage it reports how long a
reset takes, whether it reached the stage, the player's state right after it, and what happens in the
next 3 s of game time while only shooting (HP lost, deaths, pit falls). Fast resets are fine when these
match the reset_speed 1 rows apart from the time.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.client import CupheadClient

PIT_Y = -430.0


def one(client: CupheadClient, stage: int, hp: int, steps: int) -> dict:
    t0 = time.perf_counter()
    o = client.reset(stage=stage, hp=hp)
    dt = time.perf_counter() - t0
    r = {"secs": dt, "ord": int(o[P.I_STAGE_ORD]), "skip_failed": int(o[P.I_SKIP_FAILED]),
         "hp": float(o[P.I_P_HP]), "grounded": float(o[P.I_P_GROUNDED]), "x": float(o[P.I_P_X]),
         "y": float(o[P.I_P_Y]), "boss": float(o[P.I_BOSS_HP]) / max(float(o[P.I_BOSS_HP_MAX]), 1.0),
         "input": float(o[P.I_P_INPUT]), "level_t": float(o[P.I_LEVEL_TIME])}
    hp0, min_y, dead = r["hp"], r["y"], 0
    for _ in range(steps):
        o = client.step(P.A_SHOOT, 4)
        min_y = min(min_y, float(o[P.I_P_Y]))
        if o[P.I_DEAD] > 0 or o[P.I_ENDING] > 0:
            dead = int(o[P.I_DEAD] > 0)
            break
    r.update(hp_lost=hp0 - float(o[P.I_P_HP]), dead=dead, pit=int(min_y < PIT_Y),
             boss_after=float(o[P.I_BOSS_HP]) / max(float(o[P.I_BOSS_HP_MAX]), 1.0))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="fast reset speed to compare with 1")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--hp", type=int, default=9)
    ap.add_argument("--seconds", type=float, default=3.0, help="game time to play after each reset")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    args = ap.parse_args()

    client = CupheadClient(port=args.port)
    steps = int(args.seconds * 15)
    res: dict[tuple[int, int], list[dict]] = {}
    for rep in range(args.reps):
        for stage in range(4):
            for k in (1, args.k):  # interleaved, so both speeds see the same machine state
                client.configure(render=False, mute=True, hide_ui=True, reset_speed=k)
                res.setdefault((stage, k), []).append(one(client, stage, args.hp, steps))
        print(f"rep {rep + 1}/{args.reps} done", flush=True)
    client.configure(render=True, mute=False)

    cols = ["secs", "ord", "skip_failed", "hp", "grounded", "y", "boss", "input", "level_t", "hp_lost", "dead",
            "pit", "boss_after"]
    print(f"\nmeans over {args.reps} resets each (hp {args.hp}, then {args.seconds:.0f} s of shooting only)")
    print(f"{'stage':>5} {'speed':>5} " + " ".join(f"{c:>11}" for c in cols))
    for (stage, k), rs in sorted(res.items()):
        vals = [np.mean([r[c] for r in rs]) for c in cols]
        print(f"{stage + 1:>5} {k:>5} " + " ".join(f"{v:>11.3f}" for v in vals))
    for stage in range(4):
        a, b = res[(stage, 1)], res[(stage, args.k)]
        ok = all(r["ord"] == stage and r["skip_failed"] == 0 for r in b)
        print(f"stage {stage + 1}: reset {np.mean([r['secs'] for r in a]):.2f} s -> "
              f"{np.mean([r['secs'] for r in b]):.2f} s at speed {args.k}; reached the stage every time: {ok}")


if __name__ == "__main__":
    main()
