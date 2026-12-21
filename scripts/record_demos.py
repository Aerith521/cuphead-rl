"""Record your own Goopy or Saltbaker fights as demonstrations for imitation learning (needs plugin 0.2.4+).

Saltbaker (Ms. Chalice), starting at a given stage with practice HP, e.g. stage 4 with 9 HP:
    uv run python scripts/record_demos.py --env saltbaker --stage 3 --hp 9 --episodes 20 --out data/human_s4

Start Cuphead, enter the Goopy fight, then:
    uv run python scripts/record_demos.py --episodes 10
click the game window and play normally (keyboard or gamepad, normal speed, sound on). Each fight is
saved to demos/ when it ends (win or death); the next one restarts by itself after a short pause.
Ctrl+C stops; the unfinished fight is discarded. The files use the format in cuphead_rl/dataset.py
(source "human"). Pausing the game is fine: paused steps are kept but
can be filtered out (level time does not advance).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from cuphead_rl import CupheadGoopyEnv
from cuphead_rl import protocol as P
from cuphead_rl.dataset import EpisodeRecorder

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--out", type=Path, default=ROOT / "demos")
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--pause", type=float, default=1.5, help="seconds the last frame stays up before the restart")
    ap.add_argument("--env", choices=["goopy", "saltbaker"], default="goopy")
    ap.add_argument("--stage", type=int, default=0, help="Saltbaker: start stage 0-3 (3 = the last one)")
    ap.add_argument("--hp", type=int, default=0, help="Saltbaker: starting HP (0 = the game's own)")
    ap.add_argument("--live", action="store_true",
                    help="Saltbaker: start the moment --stage begins (stage 3: before the floor collapses; plugin >= 0.3.11)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.env == "saltbaker":
        from cuphead_rl.salt_env import CupheadSaltbakerEnv
        env = CupheadSaltbakerEnv(port=args.port, frame_skip=args.frame_skip, max_seconds=900, render_game=True,
                                  mute=False, stage_probs=tuple(int(i == args.stage) for i in range(4)),
                                  start_hp=args.hp, live_starts=float(args.live))
    else:
        env = CupheadGoopyEnv(port=args.port, frame_skip=args.frame_skip, max_seconds=900,
                              render_game=True, mute=False)
    env.client.configure(render=True, mute=False, fps_cap=60)  # normal speed, so it is playable
    env = EpisodeRecorder(env, args.out, source="human",
                          meta={"player": "human", "env": args.env, "stage": args.stage, "hp": args.hp, "live": args.live})
    print("click the game window; the fight restarts now")
    wins = 0
    try:
        for ep in range(args.episodes):
            obs, info = env.reset()
            done, ret, hits, steps = False, 0.0, 0.0, 0
            hp = float(env._raw[P.I_P_HP]) if args.env == "saltbaker" else None
            while not done:
                obs, r, term, trunc, info = env.step_human()
                ret += r
                if hp is None:
                    hits += info["hits_taken"]
                else:
                    now = float(env._raw[P.I_P_HP])
                    hits += max(0.0, hp - now)
                    hp = now
                steps += 1
                done = term or trunc
            won = bool(info["won"])
            wins += won
            print(f"fight {ep + 1}/{args.episodes}: {'WON' if won else 'lost'} in {steps * args.frame_skip / 60:.0f}s, "
                  f"boss hp left {info['boss_hp_frac']:.0%}, hits taken {hits:.0f}, return {ret:.2f} "
                  f"-> {env.last_path.name}", flush=True)
            if ep + 1 < args.episodes:
                time.sleep(args.pause)
    except KeyboardInterrupt:
        print("stopped; the unfinished fight was not saved")
    finally:
        env.close()
    print(f"recorded fights saved in {args.out} ({wins} wins)")


if __name__ == "__main__":
    main()
