"""Trains the Transformer danger heatmap (cuphead_rl/danger_map.py) on recorded Saltbaker episodes.

    uv run python scripts/train_danger_map.py --run-name dmap_v1 --data data/salt_ppo_v3 data/salt_ppo_v4
    # on the server: bash scripts/remote_train.sh 2 dmap_v1 train_danger_map.py --workers 16

Labels are the hazard boxes the plugin reported k steps later; every val_every-th episode of each folder
is held out. Writes runs/<name>/danger_map.pt, eval.json, eval.txt, heatmaps.png, args.json.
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
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256, help="states per step")
    ap.add_argument("--queries", type=int, default=128, help="points asked about per state")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--enc-layers", type=int, default=3)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0, help="processes for turning episodes into tokens")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--horizons", type=int, nargs="+", default=None,
                    help="steps ahead it answers for (default 1 2 4 6 8; the planner uses up to 15 = 1 s)")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from cuphead_rl.danger_map import MapConfig, MapData, load_episodes, plot_heatmaps, report, train

    name = args.run_name or f"dmap_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")
    dev = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"

    t0 = time.perf_counter()
    tr, va = load_episodes(args.data, args.val_every, args.max_episodes, args.workers)
    train_data, val_data = MapData(tr, dev), MapData(va, dev)
    del tr, va
    cfg = MapConfig(d_model=args.d_model, heads=args.heads, enc_layers=args.enc_layers, dec_layers=args.dec_layers)
    if args.horizons:
        cfg.horizons = tuple(args.horizons)
    print(f"{train_data.n_episodes} train / {val_data.n_episodes} val episodes, {len(train_data)} / {len(val_data)} "
          f"states, loaded in {time.perf_counter() - t0:.0f}s on {dev}; {cfg}", flush=True)
    res = train(train_data, val_data, cfg, run_dir, steps=args.steps, batch=args.batch, n_q=args.queries,
                lr=args.lr, eval_every=args.eval_every, seed=args.seed, log=lambda m: print(m, flush=True))
    (run_dir / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    txt = report(res)
    (run_dir / "eval.txt").write_text(txt + "\n", encoding="utf-8")
    print("=== final\n" + txt, flush=True)
    from cuphead_rl.danger_map import load
    try:
        plot_heatmaps(load(run_dir / "danger_map.pt", dev), val_data, run_dir / "heatmaps.png")
        print(f"pictures: {run_dir / 'heatmaps.png'}", flush=True)
    except ImportError:
        print("no matplotlib: no pictures", flush=True)


if __name__ == "__main__":
    main()
