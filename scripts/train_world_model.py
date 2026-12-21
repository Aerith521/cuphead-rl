"""Train the world model on recorded episodes (stage A: learn the fight's dynamics, check predictions).

    # on the server (GPU2/3 are ours):
    CUDA_VISIBLE_DEVICES=2 python scripts/train_world_model.py --data data/goopy_ppo_v1 --run-name wm_v1
    # quick check on the laptop with toy data:
    uv run python scripts/train_world_model.py --data data/toy_test --run-name wm_toy --steps 300 --device cpu

Every 10th episode is held out for validation. Output in runs/<run-name>/: TensorBoard logs,
wm.pt (latest), wm_best.pt (lowest validation loss), eval.txt / eval.json (prediction quality vs.
the "nothing changes" baseline) and predictions.png (real vs. imagined traces; needs matplotlib).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cuphead_rl.dataset import load_specs
from cuphead_rl.layouts import for_obs_dim
from cuphead_rl.world_model import SequenceData, WMConfig, WorldModel
from cuphead_rl.wm_eval import evaluate, plot, report

ROOT = Path(__file__).resolve().parent.parent


def load_split(specs, every: int, max_episodes: int | None, device, features: str = "env",
               half: bool = False, workers: int = 1):
    train, val, n = load_specs(specs, max_episodes, every, features, half=half, workers=workers)
    if not train or not val:
        raise SystemExit(f"need at least 2 episodes, found {n} in {specs}")
    hit = for_obs_dim(train[0]["obs"].shape[1]).hit_hp
    return SequenceData(train, device, hit, half), SequenceData(val, device, hit, half), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True,
                    help="episode folders; 'folder@N' repeats that folder's training episodes N times")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from this world model (wm_best.pt) instead of from scratch; size args are ignored")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch", type=int, default=None,
                    help="sequences per step (default 256 on a GPU, where it costs about as much as 32; 32 on CPU)")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=100.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--no-compile", action="store_true", help="skip torch.compile of the time step (GPU only)")
    ap.add_argument("--val-every", type=int, default=10, help="every n-th episode goes to validation")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--features", choices=["env", "track", "grid", "ego"], default="env",
                    help="Saltbaker hazard encoding: env (slots by distance), track (a slot per hazard), grid, "
                         "ego (grid + player-centred map + attack timing)")
    ap.add_argument("--half", action="store_true",
                    help="keep observations as float16 (default for grid and ego: they are large)")
    ap.add_argument("--workers", type=int, default=1, help="processes that read and convert the episodes")
    ap.add_argument("--no-hit-head", action="store_true",
                    help="no direct hit prediction (models before 2026-12-13 evening had none)")
    ap.add_argument("--no-split-reward", action="store_true",
                    help="the reward head also learns the hit penalties (instead of hit_penalty * p_hit)")
    ap.add_argument("--hit-penalty", type=float, default=3.0, help="reward per hit charged in imagination")
    ap.add_argument("--hit-weight", type=float, default=WMConfig.hit_weight)
    ap.add_argument("--overshoot", type=int, default=15,
                    help="steps imagined with the real actions from posterior states in each window (0 = off)")
    ap.add_argument("--overshoot-stride", type=int, default=4)
    ap.add_argument("--overshoot-weight", type=float, default=1.0)
    ap.add_argument("--eval-windows", type=int, default=2048, help="open-loop windows per evaluation")
    ap.add_argument("--final-windows", type=int, default=4096, help="open-loop windows of the final evaluation")
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    d = WMConfig()
    for name in ("deter", "stoch", "classes", "hidden", "layers"):
        ap.add_argument("--" + name, type=int, default=getattr(d, name))
    ap.add_argument("--key-weight", type=float, default=d.key_weight,
                    help="loss weight of HP and phase features (1 = no extra weight)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(args.device)
    if args.batch is None:
        args.batch = 256 if dev.type == "cuda" else 32
    name = args.run_name or f"wm_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.features in ("grid", "ego"):
        args.half = True
    train_data, val_data, n_files = load_split(args.data, args.val_every, args.max_episodes, dev, args.features,
                                               args.half, args.workers)
    print(f"{n_files} episodes: train {len(train_data.lengths)} incl. repeats ({train_data.n} steps), "
          f"val {len(val_data.lengths)} ({val_data.n} steps), loaded in {time.perf_counter() - t0:.0f}s "
          f"onto {dev}", flush=True)

    lay = for_obs_dim(train_data.obs.shape[1])
    if args.init:
        wm, _ = WorldModel.load(args.init, dev)
        cfg = wm.cfg
        print(f"continuing from {args.init}", flush=True)
    else:
        cfg = WMConfig.from_dict(vars(args))
        cfg.key_features = list(lay.key_features)
        if lay.group_weights:
            cfg.group_weights = [list(g) for g in lay.group_weights]
        elif lay.hazard_weight != 1.0:
            cfg.group_weights = [[lay.hazards.start, lay.hazards.stop, lay.hazard_weight]]
        if not args.no_hit_head:
            cfg.hit_feature = lay.hit_hp
            cfg.split_hit_reward = not args.no_split_reward
        wm = WorldModel(train_data.obs.shape[1], lay.nvec, cfg).to(dev)
        print(f"{lay.name} features: {lay.obs_dim}, actions {list(lay.nvec)}, key features {cfg.key_features}, "
              f"hit head on feature {cfg.hit_feature}, overshoot {cfg.overshoot}", flush=True)
    rate = train_data.hit.float().mean().item()
    pens = train_data.hitpen[train_data.hit > 0]
    print(f"hits: {rate:.2%} of steps; hit penalty read from the rewards: "
          f"{sorted(set(pens.cpu().numpy().round(1).tolist()))}", flush=True)
    n_params = sum(p.numel() for p in wm.parameters())
    print(f"world model: {n_params / 1e6:.1f}M parameters, batch {args.batch}x{args.seq_len}, "
          f"config {asdict(cfg)}", flush=True)
    if dev.type == "cuda" and not args.no_compile:
        wm.compile_step()
    opt = torch.optim.Adam(wm.parameters(), lr=args.lr, eps=1e-8)
    (run_dir / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                   for k, v in vars(args).items()}, indent=2, default=str))

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run_dir))
    gen = torch.Generator().manual_seed(args.seed)
    best = float("inf")
    meta = {"data": [str(p) for p in args.data], "steps": 0}
    t_last, agg = time.perf_counter(), {}

    for step in range(1, args.steps + 1):
        batch = train_data.sample(args.batch, args.seq_len, gen)
        loss, m = wm.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(wm.parameters(), args.clip).item()
        opt.step()
        m["grad_norm"] = gnorm
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v

        if step % 100 == 0:
            for k, v in agg.items():
                tb.add_scalar(f"train/{k}", v / 100, step)
            dt = time.perf_counter() - t_last
            tb.add_scalar("time/steps_per_s", 100 / dt, step)
            if step % 200 == 0:
                extra = "".join(f" {k} {agg[k] / 100:6.3f}" for k in ("hit", "os_obs", "os_hit") if k in agg)
                print(f"step {step:6d} | loss {agg['loss'] / 100:8.3f} obs {agg['obs'] / 100:7.3f} "
                      f"rew {agg['reward'] / 100:6.3f} cont {agg['cont'] / 100:6.4f} kl {agg['kl'] / 100:6.2f}"
                      f"{extra} | {100 / dt:5.1f} steps/s", flush=True)
            agg, t_last = {}, time.perf_counter()

        if step % args.eval_every == 0 or step == args.steps:
            wm.eval()
            with torch.no_grad():
                vl = [wm.loss(val_data.sample(args.batch, args.seq_len, gen))[1] for _ in range(8)]
            val = {k: float(np.mean([x[k] for x in vl])) for k in vl[0]}
            for k, v in val.items():
                tb.add_scalar(f"val/{k}", v, step)
            ev = evaluate(wm, val_data, args.context, args.horizon, count=args.eval_windows)
            for k, v in ev.items():
                tb.add_scalar(f"openloop/{k}", v, step)
            wm.train()
            meta["steps"] = step
            wm.save(run_dir / "wm.pt", {"meta": meta})
            if val["loss"] < best:
                best = val["loss"]
                wm.save(run_dir / "wm_best.pt", {"meta": meta, "val": val})
            print(f"--- step {step}: val loss {val['loss']:.3f} (best {best:.3f})\n{report(ev)}", flush=True)
            t_last = time.perf_counter()

    # final report with the best checkpoint
    wm, _ = WorldModel.load(run_dir / "wm_best.pt", dev)
    ev = evaluate(wm, val_data, args.context, args.horizon, count=args.final_windows, seed=123)
    (run_dir / "eval.json").write_text(json.dumps(ev, indent=2))
    (run_dir / "eval.txt").write_text(report(ev) + "\n", encoding="utf-8")
    print(f"=== final (best checkpoint, {args.final_windows} held-out windows) ===\n" + report(ev), flush=True)
    try:
        plot(wm, val_data, run_dir / "predictions.png", args.context, args.horizon)
        print(f"plot: {run_dir / 'predictions.png'}")
    except ImportError:
        print("matplotlib not installed: no plot")
    tb.close()


if __name__ == "__main__":
    main()
