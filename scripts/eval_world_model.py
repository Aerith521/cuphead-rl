"""How well does a world model predict hits on recordings it never saw? Acceptance test for the
Saltbaker world models: open-loop imagination from real states with the real actions, compared with
what happened, optionally next to a danger model (danger.py MLP) on exactly the same states.

    # on the server, v5 recordings are held out from every model trained before round 5
    python scripts/eval_world_model.py --wm runs/wm_salt_hit_ego/wm_best.pt --data data/salt_ppo_v5 \
        --danger runs/danger_v1/danger.pt --out runs/wm_salt_hit_ego/eval_v5.txt

Prints the usual open-loop table (model vs "nothing changes"), then: AUC / AP / recall at precision 0.5
of "HP lost within 0.4 s / 0.8 s", predicted vs real hits per step (calibration: 1.00x is right; a
world model that imagines too few hits teaches Dreamer to be reckless), and the AUC per boss stage.
Old models without a hit head are scored through their reward head (P(reward <= -1)).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cuphead_rl.dataset import episode_files, load_episode, prepare
from cuphead_rl.hazard_repr import convert_episode
from cuphead_rl.layouts import for_obs_dim
from cuphead_rl.wm_eval import (HIT_HORIZONS, auc, average_precision, evaluate, hit_metrics, live_windows,
                                real_hits, recall_at_precision, report, rollouts, window_stage)
from cuphead_rl.world_model import SequenceData, WorldModel


def _load(args):
    f, features, danger = args
    ep = prepare(load_episode(f))
    if "raw" not in ep:
        return None
    out = {"actions": ep["actions"], "rewards": ep["rewards"], "terminated": ep["terminated"],
           "obs": convert_episode(ep["obs"], ep["raw"], features)}
    if danger:
        out["obs_env2"] = convert_episode(ep["obs"], ep["raw"], "env2")
        out["raw"] = ep["raw"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", type=Path, required=True)
    ap.add_argument("--data", nargs="+", required=True, help="episode folders (recordings with raw observations)")
    ap.add_argument("--danger", type=Path, default=None, help="also score this danger model on the same states")
    ap.add_argument("--windows", type=int, default=4096)
    ap.add_argument("--context", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None, help="write the report here (and the numbers as .json)")
    args = ap.parse_args()
    dev = torch.device(args.device)

    wm, _ = WorldModel.load(args.wm, dev)
    wm.eval()
    lay = for_obs_dim(wm.obs_dim)
    files = episode_files(*args.data)[:args.max_episodes]
    jobs = [(f, lay.features, args.danger is not None) for f in files]
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as ex:
            eps = list(ex.map(_load, jobs, chunksize=8))
    else:
        eps = [_load(j) for j in jobs]
    eps = [e for e in eps if e is not None]
    half = wm.obs_dim > 1000
    data = SequenceData(eps, dev, lay.hit_hp, half)
    print(f"{args.wm}: {lay.name} ({wm.obs_dim} features), hit head: {wm.hit_head is not None}; "
          f"{len(eps)} episodes, {data.n} steps", flush=True)

    torch.manual_seed(args.seed)
    ev = evaluate(wm, data, args.context, args.horizon, count=args.windows, seed=args.seed)
    lines = [report(ev)]

    if args.danger is not None:
        from cuphead_rl import danger as D
        dm = D.load(args.danger, dev)
        dd = D.DangerData([{"obs": e["obs_env2"], "raw": e["raw"], "actions": e["actions"],
                            "terminated": e["terminated"]} for e in eps], dm.cfg, dev)
        # the same windows as evaluate() (same seed): the state where imagination starts
        r = rollouts(wm, data, args.context, args.horizon, args.windows, args.seed)
        now = (r["pos"] + args.context - 1).cpu().numpy()
        pd = D.predict(dm, dd, now, n_given=min(4, dm.cfg.k_plan))
        live = live_windows(r, lay).cpu().numpy()
        real = real_hits(r, lay).cpu()
        stage = window_stage(r, lay)
        wm_m = hit_metrics(r, lay)
        lines.append(f"\nsame live states, danger model {args.danger} (next {min(4, dm.cfg.k_plan)} real actions given):")
        for h in HIT_HORIZONS:
            if h not in dm.cfg.horizons:
                continue
            y = (real[:, :h].sum(1) > 0).numpy()[live]
            sc = pd[live, list(dm.cfg.horizons).index(h)]
            ev[f"danger_auc@{h}"] = auc(y, sc)
            per_stage = []
            for s in range(4):
                sel = stage[live] == s
                if sel.sum() and y[sel].sum() >= 5:
                    ev[f"danger_auc@{h}_stage{s + 1}"] = auc(y[sel], sc[sel])
                    per_stage.append(f"{s + 1}: {ev[f'danger_auc@{h}_stage{s + 1}']:.3f}")
            lines.append(f"  {h / 15:.1f} s: world model AUC {wm_m[f'hit_auc@{h}']:.3f} | danger AUC "
                         f"{ev[f'danger_auc@{h}']:.3f} AP {average_precision(y, sc):.3f} recall@prec0.5 "
                         f"{recall_at_precision(y, sc):.2f}; danger by stage {', '.join(per_stage)}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(ev, indent=2))


if __name__ == "__main__":
    main()
