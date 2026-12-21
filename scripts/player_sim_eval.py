"""Check cuphead_rl/player_sim against recorded fights: follow the real player with the Tracker, roll the real buttons
of the next K steps out from every live, vulnerable step of one stage, and compare the predicted hurt box with the
recorded one (centre distance, height). Same numbers for the learned motion model when --motion is given.

    uv run python scripts/player_sim_eval.py data/salt_s2_spec_v1 --stage 1 --files 60 --motion runs/motion_v2/motion.pt
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402
from cuphead_rl.player_sim import FRAMES, Tracker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--stage", type=int, default=1)
ap.add_argument("--files", type=int, default=60)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--K", type=int, default=12)
ap.add_argument("--motion", default=None)
args = ap.parse_args()
K = args.K
files = sorted(glob.glob(f"{args.data}/*.npz"), key=os.path.getmtime)[args.skip:args.skip + args.files]
mm = None
if args.motion:
    import torch
    torch.set_num_threads(4)
    from cuphead_rl.motion import load_model, state_features
    mm = load_model(args.motion)
E, EM, EH, KIND = [], [], [], []
resync = steps = 0
for f in files:
    z = np.load(f)
    raw = z["raw"].astype(np.float32)
    acts = S.masks_to_actions(z["masks"])
    T = len(acts)
    st = raw[:, P.I_STAGE_ORD].astype(int)
    live = raw[:, P.I_GLOBAL_SPEED] > 0
    tr = Tracker()
    for t in range(T - K):
        if t > 0:
            tr.sent(acts[t - 1])
        tr.observe(raw[t])
        ok = (st[t] == args.stage and live[t] and raw[t, P.I_P_VULNERABLE] > 0 and st[t + K] == args.stage
              and live[t:t + K + 1].all() and (raw[t + 1:t + K + 1, P.I_P_VULNERABLE] > 0).all()
              and (np.abs(raw[t:t + K + 1, P.I_P_X]) < 1000).all())                        # the game teleports her to x -10150 at times
        if not ok:
            continue
        steps += 1
        b = tr.rollout(acts[t:t + K][None])[0][FRAMES - 1::FRAMES]                       # (K, 4)
        tru = raw[t + 1:t + K + 1, P.PBOX0:P.PBOX0 + 4]
        E.append(np.hypot(b[:, 0] - tru[:, 0], b[:, 1] - tru[:, 1]))
        EH.append(np.abs(b[:, 3] - tru[:, 3]))
        a6 = acts[t:t + 6]
        KIND.append("dash" if (a6[:, 4] > 0).any() else "jump" if (a6[:, 2] > 0).any() else "walk")
        if mm is not None and t >= 2:
            s = state_features(raw[t], raw[t - 1], raw[t - 2], acts[t - 1], acts[t - 2])
            pl = acts[t:t + mm.steps]
            pl = np.concatenate([pl, np.repeat(pl[-1:], mm.steps - len(pl), 0)])
            full = mm.predict_px(s, pl[None])[0][:K]
            EM.append(np.hypot(raw[t, P.PBOX0] + full[:, 0] - tru[:, 0], raw[t, P.PBOX0 + 1] + full[:, 1] - tru[:, 1]))
        elif mm is not None:
            EM.append(np.full(K, np.nan))
    resync += tr.resyncs
E, EH, KIND = np.array(E), np.array(EH), np.array(KIND)
print(f"{len(files)} recordings, {steps} start steps (stage {args.stage}); vertical-speed resyncs {resync}")
print("hurt-box centre error, px (median / 90% / 99%):")
for k in (1, 2, 3, 6, 9, 12):
    if k > K:
        continue
    line = f"  {k:2d} steps: game-code sim {np.median(E[:, k-1]):5.1f} / {np.percentile(E[:, k-1], 90):5.1f} / {np.percentile(E[:, k-1], 99):6.1f}"
    line += f", box h off {np.mean(EH[:, k-1] > 1):.1%}"
    if mm is not None:
        EMa = np.array(EM)
        line += f" | motion model {np.nanmedian(EMa[:, k-1]):5.1f} / {np.nanpercentile(EMa[:, k-1], 90):5.1f}"
    print(line)
for kind in ("dash", "jump", "walk"):
    m = KIND == kind
    if m.any():
        print(f"  {kind} pressed in the next 6 steps (n={m.sum()}): 6 steps {np.median(E[m, 5]):.1f} / {np.percentile(E[m, 5], 90):.1f}, "
              f"exact (<1 px) {np.mean(E[m, 5] < 1):.0%}")
