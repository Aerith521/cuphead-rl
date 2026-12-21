"""Checks that the bridge works end to end: reset, each control, and boss damage.

Start Cuphead first (the plugin listens on 127.0.0.1:50555), then:
    uv run python scripts/check_controls.py
"""
from __future__ import annotations

import argparse
import time

from cuphead_rl import CupheadClient, describe
from cuphead_rl import protocol as P


def hold(c: CupheadClient, mask: int, frames: int, chunk: int = 2):
    """Holds an action for `frames` frames; returns the list of observations seen."""
    seen = []
    left = frames
    while left > 0:
        n = min(chunk, left)
        seen.append(c.step(mask, n))
        left -= n
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--render", type=int, default=1)
    ap.add_argument("--transport", default="auto", choices=["auto", "shm", "tcp"])
    args = ap.parse_args()

    results = []

    def check(name, ok, detail):
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    with CupheadClient(port=args.port, transport=args.transport) as c:
        print("connected:", describe(c.configure(render=bool(args.render), mute=True)))

        t0 = time.perf_counter()
        o = c.reset()
        check("reset", o[P.I_STARTED] == 1 and o[P.I_BOSS_HP] == o[P.I_BOSS_HP_MAX],
              f"{time.perf_counter() - t0:.2f}s wall, {describe(o)}")
        c.dump_colliders()

        # Let the player land after the intro.
        o = hold(c, 0, 20)[-1]

        x0 = o[P.I_P_X]
        o = hold(c, P.A_RIGHT, 30)[-1]
        check("move right", o[P.I_P_X] - x0 > 40, f"x {x0:.0f} -> {o[P.I_P_X]:.0f}")

        x0 = o[P.I_P_X]
        o = hold(c, P.A_LEFT, 30)[-1]
        check("move left", x0 - o[P.I_P_X] > 40, f"x {x0:.0f} -> {o[P.I_P_X]:.0f}")

        o = hold(c, 0, 10)[-1]
        y0 = o[P.I_P_Y]
        seen = hold(c, P.A_JUMP, 8) + hold(c, 0, 30)
        ymax = max(s[P.I_P_Y] for s in seen)
        airborne = any(s[P.I_P_GROUNDED] == 0 for s in seen)
        check("jump", airborne and ymax - y0 > 40, f"y0={y0:.0f} max y={ymax:.0f} airborne={airborne}")

        hold(c, 0, 30)
        seen = hold(c, P.A_DOWN, 12)
        check("duck", any(s[P.I_P_DUCKING] == 1 for s in seen), f"ducking frames={sum(s[P.I_P_DUCKING] for s in seen):.0f}")

        hold(c, 0, 10)
        seen = hold(c, P.A_DASH, 4) + hold(c, 0, 20)
        check("dash", any(s[P.I_P_DASHING] == 1 for s in seen), f"dashing frames={sum(s[P.I_P_DASHING] for s in seen):.0f}")

        # Face the boss and shoot for 3 seconds of game time.
        o = c.observe()
        face = P.A_RIGHT if o[P.I_BOSS_X] > o[P.I_P_X] else P.A_LEFT
        hold(c, face, 2)
        hp0 = o[P.I_BOSS_HP]
        o = hold(c, P.A_SHOOT, 180, chunk=4)[-1]
        check("shoot damages boss", o[P.I_BOSS_HP] < hp0, f"boss hp {hp0:.0f} -> {o[P.I_BOSS_HP]:.0f}")
        print("final:", describe(o))

        t0 = time.perf_counter()
        o = c.reset()
        check("second reset", o[P.I_BOSS_HP] == o[P.I_BOSS_HP_MAX] and o[P.I_FRAME] == 0,
              f"{time.perf_counter() - t0:.2f}s wall")

    n_ok = sum(ok for _, ok, _ in results)
    print(f"\n{n_ok}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
