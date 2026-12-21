"""Finds what limits simulation speed and checks that game dynamics do not change with speed.

For each setting it measures:
  - raw frames/s: one STEP of 300 frames (no Python round trips in between)
  - steps/s with frame_skip=4 random actions (includes the Python round trip every 4 frames)
  - game seconds per real second (Level.LevelTime advance / wall time)
  - dynamics probes: x distance after running right 30 frames, jump apex height
    (these must match the speed=1 row, otherwise the speed-up changes the game)

    uv run python scripts/diag_speed.py
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from cuphead_rl import CupheadClient
from cuphead_rl import protocol as P

CONFIGS = [
    ("speed=1 render (v0.2 default)", dict(speed=1.0, render=True)),
    ("realtime, fixed step off", dict(speed=0.0, render=True)),
    ("speed=2 render", dict(speed=2.0, render=True)),
    ("speed=4 render", dict(speed=4.0, render=True)),
    ("speed=4 no render", dict(speed=4.0, render=False)),
    ("speed=10 no render", dict(speed=10.0, render=False)),
    ("speed=30 no render", dict(speed=30.0, render=False)),
]


def run_frames(c, mask, frames, chunk):
    o = None
    left = frames
    while left > 0:
        n = min(chunk, left)
        o = c.step(mask, n)
        left -= n
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []

    with CupheadClient(port=args.port) as c:
        for name, cfg in CONFIGS:
            c.configure(mute=True, **cfg)

            t0 = time.perf_counter()
            o = c.reset()
            reset_s = time.perf_counter() - t0

            # Dynamics probes from a fresh fight start.
            o = run_frames(c, 0, 20, 2)
            x0 = o[P.I_P_X]
            o = run_frames(c, P.A_RIGHT, 30, 2)
            run_dx = o[P.I_P_X] - x0
            o = run_frames(c, 0, 10, 2)
            y0 = o[P.I_P_Y]
            ys = []
            for _ in range(25):
                ys.append(c.step(P.A_JUMP if len(ys) < 4 else 0, 2)[P.I_P_Y])
            jump_h = max(ys) - y0

            # Raw frame rate: a single 300-frame step.
            lt0 = c.observe()[P.I_LEVEL_TIME]
            t0 = time.perf_counter()
            o = c.step(P.A_SHOOT, 300)
            raw_wall = time.perf_counter() - t0
            raw_fps = 300 / raw_wall
            game_rate = (o[P.I_LEVEL_TIME] - lt0) / raw_wall

            # Agent-style stepping: frame_skip=4, random action bits.
            t0 = time.perf_counter()
            n_steps = 150
            for _ in range(n_steps):
                c.step(int(rng.integers(0, 256)), 4)
            sps = n_steps / (time.perf_counter() - t0)

            rows.append((name, reset_s, raw_fps, game_rate, sps, run_dx, jump_h))
            print(f"{name:32s} reset={reset_s:5.2f}s raw={raw_fps:6.0f} fps game-s/real-s={game_rate:5.2f} "
                  f"steps/s(fs=4)={sps:6.1f} run_dx={run_dx:6.1f} jump_h={jump_h:6.1f}", flush=True)

    print("\nsummary (dynamics columns must match the first row):")
    print(f"{'setting':32s} {'reset s':>8s} {'raw fps':>8s} {'game x':>7s} {'steps/s':>8s} {'run_dx':>7s} {'jump_h':>7s}")
    for name, reset_s, raw_fps, game_rate, sps, run_dx, jump_h in rows:
        print(f"{name:32s} {reset_s:8.2f} {raw_fps:8.0f} {game_rate:7.2f} {sps:8.1f} {run_dx:7.1f} {jump_h:7.1f}")


if __name__ == "__main__":
    main()
