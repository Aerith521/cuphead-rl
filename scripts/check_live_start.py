"""Checks the live stage start (plugin >= 0.3.11) against the old settled start, in Saltbaker.

Start the fight (Ms. Chalice), then:
    uv run python scripts/check_live_start.py --port 50556
Each reset starts stage 4 (index 3); the player stands still for --seconds while this prints, every
half second, whether the stage-1-3 floor is still there, how many sinking platforms there are, whether
the heart is out and where the player's feet are. With the live start the floor should still be there
at first and collapse about 3 s later; with the settled start it is already gone.
"""
from __future__ import annotations

import argparse

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.salt_env import CupheadSaltbakerEnv


def solids(o):
    n = min(int(o[P.I_N_SOLID]), P.MAX_SOLID)
    return o[P.SOLID0:P.SOLID0 + n * P.SOLID_DIM].reshape(n, P.SOLID_DIM)


def floor_pieces(o):  # stage 1-3 floor: wide solids centred at y -425
    s = solids(o)
    return int(((np.abs(s[:, 1] + 425) < 3) & (s[:, 3] > 150)).sum())


def platforms(o):  # stage-4 platforms: 160-305 wide, thin
    s = solids(o)
    return int(((s[:, 2] >= 160) & (s[:, 2] <= 305) & (s[:, 3] < 100)).sum())


def heart(o):
    n = min(int(o[P.I_N_HAZ]), P.MAX_HAZ)
    h = o[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    return int(((h[:, 4] == 1) & (h[:, 5] > 0) & (np.abs(h[:, 2] - 110) < 30)).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--hp", type=int, default=20)
    ap.add_argument("--modes", default="live,settled")
    args = ap.parse_args()
    env = CupheadSaltbakerEnv(port=args.port, render_game=True, stage_probs=(0, 0, 0, 1), start_hp=args.hp)
    try:
        for mode in args.modes.split(","):
            env.reset(options={"live": mode == "live"})
            raw = env._raw
            print(f"--- {mode} start: stage ord {int(raw[P.I_STAGE_ORD])}, HP {raw[P.I_P_HP]:.0f}")
            gone = None
            for t in range(int(args.seconds * 15) + 1):
                if t:
                    env.step(np.zeros(len(env.action_space.nvec), dtype=np.int64))
                o = env._raw
                fl = floor_pieces(o)
                if gone is None and fl == 0:
                    gone = t
                if t % 8 == 0:
                    print(f"  {t / 15:4.1f}s floor pieces {fl} platforms {platforms(o)} heart {heart(o)} "
                          f"feet {o[P.I_P_Y] - 57:5.0f} grounded {int(o[P.I_P_GROUNDED])} HP {o[P.I_P_HP]:.0f}")
            print(f"  floor gone after {'-' if gone is None else f'{gone / 15:.1f}s'}"
                  f"{' (already gone at the start)' if gone == 0 else ''}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
