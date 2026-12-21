"""Checks plugin 0.3 in whatever boss fight the game is showing (made for Saltbaker as Ms. Chalice).

Enter the fight first (the plugin restarts the level that is loaded), then:
    uv run python scripts/probe_level.py                    # reset, watch 6 s of the fight with no input
    uv run python scripts/probe_level.py --stage 2 --hp 9   # start at the third stage with 9 HP
    uv run python scripts/probe_level.py --all-stages       # try every start stage, report what happened
    uv run python scripts/probe_level.py --dump             # also write every collider to BepInEx/LogOutput.log
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from cuphead_rl import CupheadClient, describe
from cuphead_rl import protocol as P

SOLID_NAMES = {1: "ground", 2: "wall", 3: "ceiling", 4: "platform", 5: "drop-platform"}


def boxes(o: np.ndarray, start: int, count_idx: int, maxn: int, dim: int) -> list[tuple]:
    n = min(int(o[count_idx]), maxn)
    return [tuple(float(v) for v in o[start + k * dim: start + (k + 1) * dim]) for k in range(n)]


def summary(o: np.ndarray) -> str:
    sol = boxes(o, P.SOLID0, P.I_N_SOLID, P.MAX_SOLID, P.SOLID_DIM)
    tgt = boxes(o, P.TARGET0, P.I_N_TARGET, P.MAX_TARGET, P.TARGET_DIM)
    s = ", ".join(f"{SOLID_NAMES.get(int(b[4]), b[4])}@({b[0]:.0f},{b[1]:.0f}) {b[2]:.0f}x{b[3]:.0f}" for b in sol[:4])
    t = ", ".join(f"({b[0]:.0f},{b[1]:.0f}) {b[2]:.0f}x{b[3]:.0f}" for b in tgt[:4])
    return (f"t={o[P.I_LEVEL_TIME]:6.2f} stage={o[P.I_STAGE_ORD]:.0f} boss hp={o[P.I_BOSS_HP]:.0f}/{o[P.I_BOSS_HP_MAX]:.0f} "
            f"state={o[P.I_BOSS_STATE]:.0f} at ({o[P.I_BOSS_X]:.0f},{o[P.I_BOSS_Y]:.0f}) | "
            f"P hp={o[P.I_P_HP]:.0f}/{o[P.I_P_HP_MAX]:.0f} at ({o[P.I_P_X]:.0f},{o[P.I_P_Y]:.0f}) gnd={o[P.I_P_GROUNDED]:.0f} "
            f"vuln={o[P.I_P_VULNERABLE]:.0f} input={o[P.I_P_INPUT]:.0f} | haz={o[P.I_N_HAZ]:.0f}\n"
            f"    solids {int(o[P.I_N_SOLID])}: {s}\n    targets {int(o[P.I_N_TARGET])}: {t}")


def watch(c: CupheadClient, seconds: float, every: float = 1.0) -> np.ndarray:
    o = c.observe()
    frames = int(seconds * 60)
    step = 4
    for f in range(0, frames, step):
        o = c.step(0, step)
        if f % int(every * 60) == 0:
            print(summary(o))
        if o[P.I_ENDING] > 0:
            print("fight ended (dead or won)")
            break
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--render", type=int, default=1)
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--hp", type=int, default=0)
    ap.add_argument("--settle", type=float, default=0.0, help="seconds per stage transition (0 = plugin default 4)")
    ap.add_argument("--seconds", type=float, default=6.0, help="watch this long after the reset (no input)")
    ap.add_argument("--all-stages", action="store_true")
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()

    with CupheadClient(port=args.port) as c:
        o = c.configure(render=bool(args.render), mute=True)
        if len(o) < P.OBS_LEN_V03:
            raise SystemExit(f"plugin sent {len(o)} floats, expected {P.OBS_LEN}: install plugin 0.3 and restart the game")
        print("connected:", describe(o))
        stages = range(int(max(o[P.I_N_STAGES], 1))) if args.all_stages else [args.stage]
        for k in stages:
            t0 = time.perf_counter()
            o = c.reset(stage=k, hp=args.hp, settle=args.settle)
            dt = time.perf_counter() - t0
            print(f"\n=== reset stage={k} hp={args.hp}: {dt:.1f} s real")
            print(describe(o))
            print(summary(o))
            if o[P.I_SKIP_FAILED] > 0 or (k > 0 and o[P.I_STAGE_ORD] != k):
                print(f"!! asked for stage {k}, fight is at stage {o[P.I_STAGE_ORD]:.0f}")
            if args.hp and o[P.I_P_HP] != args.hp:
                print(f"!! asked for {args.hp} HP, player has {o[P.I_P_HP]:.0f}")
            hp0 = o[P.I_P_HP]
            o = watch(c, args.seconds)
            print(f"player HP {hp0:.0f} -> {o[P.I_P_HP]:.0f} over {args.seconds:.0f} s standing still (hits are expected: not invincible)")
        if args.dump:
            c.dump_colliders()
            print("collider dump written to BepInEx/LogOutput.log")


if __name__ == "__main__":
    main()
