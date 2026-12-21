"""Watch a trained policy fight Goopy (or Saltbaker: --env saltbaker) with the game drawn on screen.

    uv run python scripts/play_policy.py runs/goopy_ppo_v1/best.pt --episodes 3
    uv run python scripts/play_policy.py runs/goopy_ppo_v1/best.pt --realtime   # normal game speed
    uv run python scripts/play_policy.py runs/dreamer_v1/agent.pt                # a Dreamer agent
    uv run python scripts/play_policy.py runs/salt_ppo_v1/latest.pt --env saltbaker --realtime
    uv run python scripts/play_policy.py runs/salt_ppo_v1/latest.pt --env saltbaker --realtime --boxes  # demo: outlines
    uv run python scripts/play_policy.py runs/salt_ppo_v1/latest.pt --env saltbaker --stage 3 --hp 9
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cuphead_rl import CupheadGoopyEnv
from cuphead_rl.dreamer import load_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--port", type=int, default=50555)
    ap.add_argument("--greedy", action="store_true", help="take the most likely action instead of sampling")
    ap.add_argument("--realtime", action="store_true", help="cap at 60 fps so it plays at normal speed")
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--env", choices=["game", "saltbaker"], default="game", help="game = Goopy")
    ap.add_argument("--stage", type=int, default=0, help="Saltbaker: start stage (0 = the real fight)")
    ap.add_argument("--hp", type=int, default=0, help="Saltbaker: player HP (0 = the game's own)")
    ap.add_argument("--boxes", action="store_true",
                    help="outline what the policy observes: hazards, platforms, targets (plugin >= 0.3.3)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)  # one observation at a time: extra threads only spin

    policy = load_policy(args.checkpoint)
    rng = np.random.default_rng()
    if args.env == "saltbaker":
        from cuphead_rl.salt_env import N_STAGES, CupheadSaltbakerEnv, button_rules_for
        rules = button_rules_for(args.checkpoint)
        env = CupheadSaltbakerEnv(port=args.port, frame_skip=args.frame_skip, render_game=True, mute=False,
                                  stage_probs=[1.0 if k == args.stage else 0.0 for k in range(N_STAGES)],
                                  start_hp=args.hp, **rules)
        print(f"button rules from the run's args.json: {rules}")
    else:
        env = CupheadGoopyEnv(port=args.port, frame_skip=args.frame_skip, render_game=True, mute=False)
    if args.realtime or args.boxes:
        env.client.configure(render=True, mute=False, fps_cap=60 if args.realtime else 0, boxes=args.boxes)
    try:
        for ep in range(args.episodes):
            obs, info = env.reset()
            policy.reset()
            ret, steps, done = 0.0, 0, False
            while not done:
                a = policy.act(obs, rng, args.greedy, raw=getattr(env.unwrapped, "_raw", None))
                obs, r, term, trunc, info = env.step(a)
                ret += r
                steps += 1
                done = term or trunc
            print(f"episode {ep + 1}: return {ret:.2f}, {steps} steps, boss hp left {info['boss_hp_frac']:.1%}, "
                  f"won={info['won']}, player hp {info['player_hp']:.0f}, reached phase/stage {info['phase']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
