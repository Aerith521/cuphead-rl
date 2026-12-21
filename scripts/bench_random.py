"""Throughput benchmark: random actions through the Gymnasium env.

    uv run python scripts/bench_random.py --steps 3000 --render 1
    uv run python scripts/bench_random.py --steps 3000 --render 0
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from cuphead_rl import CupheadGoopyEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50555)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--render", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    env = CupheadGoopyEnv(port=args.port, frame_skip=args.frame_skip, render_game=bool(args.render),
                          speed=args.speed)
    env.action_space.seed(args.seed)
    obs, info = env.reset(seed=args.seed)
    assert obs.shape == env.observation_space.shape, obs.shape

    ep_ret, ep_len, episodes = 0.0, 0, []
    resets_time = 0.0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        ep_ret += r
        ep_len += 1
        if term or trunc:
            episodes.append((ep_ret, ep_len, info["boss_hp_frac"], info["won"]))
            tr = time.perf_counter()
            obs, info = env.reset()
            resets_time += time.perf_counter() - tr
            ep_ret, ep_len = 0.0, 0
    wall = time.perf_counter() - t0
    env.close()

    sps = args.steps / wall
    fps = sps * args.frame_skip
    print(f"render={args.render} frame_skip={args.frame_skip} speed={args.speed}")
    print(f"{args.steps} steps in {wall:.1f}s -> {sps:.0f} steps/s, {fps:.0f} game frames/s "
          f"= {fps / 60:.2f}x realtime (incl. {resets_time:.1f}s in {len(episodes)} resets)")
    if episodes:
        rets, lens, hp, won = map(np.array, zip(*episodes))
        print(f"episodes={len(episodes)} mean return={rets.mean():.2f} mean len={lens.mean():.0f} steps "
              f"mean boss hp left={hp.mean():.2f} wins={int(won.sum())}")


if __name__ == "__main__":
    main()
