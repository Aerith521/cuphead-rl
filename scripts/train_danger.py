"""Trains the supervised danger model (cuphead_rl/danger.py) on recorded Saltbaker episodes.

    uv run python scripts/train_danger.py --run-name danger_v1 --data data/salt_ppo_v3 data/salt_ppo_v4
    # on the server: bash scripts/remote_train.sh 3 danger_v1 train_danger.py --data data/salt_ppo_v3 data/salt_ppo_v4

Labels come from the recordings themselves (did the player lose HP within h steps); every val_every-th
episode of each folder is held out. Writes runs/<name>/danger.pt, eval.json, eval.txt, args.json.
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
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--stack", type=int, default=2)
    ap.add_argument("--k-plan", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from cuphead_rl.danger import DangerConfig, DangerData, report, train
    from cuphead_rl.dataset import load_specs

    name = args.run_name or f"danger_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")
    dev = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"

    t0 = time.perf_counter()
    tr, va, n = load_specs(args.data, args.max_episodes, args.val_every, features="env2", keep_raw=True)
    cfg = DangerConfig(hidden=args.hidden, layers=args.layers, stack=args.stack, k_plan=args.k_plan)
    train_data, val_data = DangerData(tr, cfg, dev), DangerData(va, cfg, dev)
    print(f"{n} episodes ({len(tr)} train, {len(va)} val), {len(train_data)} / {len(val_data)} samples, "
          f"loaded in {time.perf_counter() - t0:.0f}s on {dev}; config {cfg}", flush=True)
    res = train(train_data, val_data, cfg, run_dir, steps=args.steps, batch=args.batch, lr=args.lr,
                eval_every=args.eval_every, seed=args.seed, log=lambda m: print(m, flush=True))
    (run_dir / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    txt = report(res)
    (run_dir / "eval.txt").write_text(txt + "\n", encoding="utf-8")
    print("=== final\n" + txt, flush=True)


if __name__ == "__main__":
    main()
