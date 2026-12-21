"""Imitation data for a policy that also sees the heatmap danger features (train_ppo --map-features):
the recorded fights of a teacher (e.g. the Dreamer agents), with the 92 danger features computed by
replaying the heatmap over each fight, as the live wrapper would have given them.

    .venv-gpu/Scripts/python.exe scripts/make_teacher_data.py --data data/eval_dreamer_salt_v1 \
        data/eval_dreamer_salt_v1_real --policy-match dreamer --out runs/teacher_dreamer_v1/bc_arrays.npz

Writes X (steps, OBS_DIM + N_FEAT [+ N_PIT_FEAT]) and Y (steps, 7): the policy's own pick (actions), on the steps
where the game was running (frozen hit-pause / transition steps left out, as dataset.bc_arrays does).
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from cuphead_rl.layouts import for_obs_dim
from cuphead_rl.map_shield import N_FEAT, N_PIT_FEAT, load, pit_features

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="folders of recorded fights")
    ap.add_argument("--policy-match", default="dreamer", help="keep fights whose meta policy path contains this")
    ap.add_argument("--map", type=Path, default=ROOT / "runs/dmap_v1/danger_map.pt")
    ap.add_argument("--motion", type=Path, default=ROOT / "runs/motion_v1/motion.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pit-features", action="store_true", help="also the pit / platform inputs (train_ppo --pit-features)")
    ap.add_argument("--landing-features", action="store_true", help="also the landing map (train_ppo --landing-features)")
    args = ap.parse_args()

    torch.set_num_threads(2)
    sh = load(args.map, args.motion, device=args.device)
    xs, ys, kept, t0 = [], [], [], time.perf_counter()
    for d in args.data:
        for f in sorted(glob.glob(str(Path(d) / "*.npz"))):
            z = np.load(f, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            if args.policy_match.lower() not in str(meta.get("policy", "")).lower():
                continue
            obs, raw, act = z["obs"], z["raw"], z["actions"]
            T = len(act)
            sh.reset()
            from cuphead_rl.platforms import N_LAND_FEAT, landing_features
            n_pit = N_PIT_FEAT if args.pit_features else 0
            feats = np.zeros((T, N_FEAT + n_pit + (N_LAND_FEAT if args.landing_features else 0)), np.float32)
            for t in range(T):
                sh.observe_state(raw[t])
                feats[t, :N_FEAT] = sh.features()
                if args.pit_features:
                    feats[t, N_FEAT:N_FEAT + n_pit] = pit_features(raw[t], raw[t - 1] if t else None)
                if args.landing_features:
                    feats[t, N_FEAT + n_pit:] = landing_features(raw[t], raw[t - 1] if t else None)
                sh.record(act[t])
            live = obs[:T, for_obs_dim(obs.shape[1]).speed] > 0
            xs.append(np.concatenate([obs[:T], feats], 1)[live].astype(np.float32))
            ys.append(act[live].astype(np.int64))
            kept.append((Path(f).name, meta.get("policy"), int(live.sum())))
    X, Y = np.concatenate(xs), np.concatenate(ys)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, Y=Y)
    pols = sorted({k[1] for k in kept})
    print(f"{len(kept)} fights from {pols}: {len(X)} steps x {X.shape[1]} inputs -> {args.out} "
          f"({time.perf_counter() - t0:.0f} s); up pressed {np.mean(Y[:, 1] == 1):.0%}, EX {np.mean(Y[:, 5] == 1):.0%}")


if __name__ == "__main__":
    main()
