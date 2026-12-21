"""Round-trip latency and repeatability of the player's movement.

1. Latency: 500 OBSERVE calls (no frames advance) -> transport + observation cost per call.
2. Repeatability: for render on and off, several fresh fights; in each, measure
   a short jump (jump held 8 frames), a full jump (held 30 frames) and a 30-frame run.
   If the numbers differ between trials of the same setting, the variation comes from the game
   itself (e.g. frame/physics-step alignment), not from rendering or speed settings.

    uv run python scripts/diag_dynamics.py
"""
from __future__ import annotations

import argparse
import statistics
import time

from cuphead_rl import CupheadClient
from cuphead_rl import protocol as P


def run(c, mask, frames, chunk=2):
    o = None
    while frames > 0:
        n = min(chunk, frames)
        o = c.step(mask, n)
        frames -= n
    return o


def jump_apex(c, hold_frames, total_frames=70, chunk=2):
    o = run(c, 0, 40)  # make sure we are standing
    y0 = o[P.I_P_Y]
    ys = []
    f = 0
    while f < total_frames:
        mask = P.A_JUMP if f < hold_frames else 0
        ys.append(c.step(mask, chunk)[P.I_P_Y])
        f += chunk
    return max(ys) - y0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--trials", type=int, default=4)
    args = ap.parse_args()

    with CupheadClient(port=args.port) as c:
        c.configure(render=True, mute=True)
        c.reset()
        lat = []
        for _ in range(500):
            t0 = time.perf_counter()
            c.observe()
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        print(f"OBSERVE round trip: median={statistics.median(lat):.3f} ms  p90={lat[int(0.9 * len(lat))]:.3f} ms  "
              f"max={lat[-1]:.3f} ms", flush=True)

        for render in (True, False):
            c.configure(render=render, mute=True)
            for t in range(args.trials):
                c.reset()
                tap = jump_apex(c, hold_frames=8)
                full = jump_apex(c, hold_frames=30)
                o = run(c, 0, 40)
                x0 = o[P.I_P_X]
                o = run(c, P.A_RIGHT, 30)
                dx = o[P.I_P_X] - x0
                print(f"render={int(render)} trial={t}: short jump={tap:6.1f}  full jump={full:6.1f}  run30={dx:6.1f}  "
                      f"(player hp={o[P.I_P_HP]:.0f})", flush=True)


if __name__ == "__main__":
    main()
