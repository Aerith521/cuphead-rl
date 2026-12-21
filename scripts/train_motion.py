"""Trains the player motion model (cuphead_rl/motion.py) on Saltbaker recordings.

    uv run python scripts/train_motion.py --data data/salt_ppo_v3 data/salt_ppo_v4
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["data/salt_ppo_v3", "data/salt_ppo_v4"])
    ap.add_argument("--run-name", default="motion_v1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--horizon-steps", type=int, default=6, help="steps ahead (15 = 1 s, for the planner)")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from cuphead_rl import motion as M

    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    tr, va = M.load([str(ROOT / d) if not Path(d).is_absolute() else d for d in args.data],
                    max_episodes=args.max_episodes, workers=args.workers, steps=args.horizon_steps)
    print(f"{len(tr['state'])} train / {len(va['state'])} val start steps, loaded in {time.perf_counter() - t0:.0f}s", flush=True)
    model = M.train(tr, va, run, M.MotionConfig(args.hidden, args.layers, args.horizon_steps), steps=args.steps, batch=args.batch,
                    lr=args.lr, log=lambda m: print(m, flush=True))
    res = M.evaluate(model, va)
    (run / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    txt = M.report(res)
    (run / "eval.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
