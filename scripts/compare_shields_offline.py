"""Offline check of the two shields' risk estimates on validation recordings: before a hit (HP lost within
6 steps, player vulnerable now), does the shield call the action actually pressed risky?

    uv run python scripts/compare_shields_offline.py --danger runs/danger_v1/danger.pt \
        --map runs/dmap_v1/danger_map.pt --motion runs/motion_v1/motion.pt

MLP shield: P(hit within 6 steps | this action held 4 steps). Map shield: the pressed action held 6 steps,
moved by the motion model, scored by the heatmap at steps 1, 2, 4, 6. Also the map with the buttons
really pressed in those steps (what the map could do with a perfect guess of the next moves).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cuphead_rl import protocol as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/salt_ppo_v4")
    ap.add_argument("--danger", type=Path, default=ROOT / "runs/danger_v1/danger.pt")
    ap.add_argument("--map", type=Path, default=ROOT / "runs/dmap_v1/danger_map.pt")
    ap.add_argument("--motion", type=Path, default=ROOT / "runs/motion_v1/motion.pt")
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from cuphead_rl import danger as DG
    from cuphead_rl import salt_env as S
    from cuphead_rl.danger_map import BOXES, X_RANGE, episode_tokens
    from cuphead_rl.danger_map import load as load_map
    from cuphead_rl.dataset import episode_files
    from cuphead_rl.motion import BOX_H, STEPS, UNIT, episode_samples, load_model

    mlp, dmap, motion = DG.load(args.danger), load_map(args.map), load_model(args.motion)
    H = 6
    m_hidx = mlp.cfg.horizons.index(H)
    hs = np.array([h for h in dmap.cfg.horizons if h <= H])
    hidx = torch.as_tensor([dmap.cfg.horizons.index(h) for h in hs])
    files = [f for i, f in enumerate(episode_files(ROOT / args.data)) if i % 10 == 0]
    rows = {"y": [], "stage": [], "mlp": [], "map_held": [], "map_actual": []}
    used = 0
    for f in files[::-1]:
        if used >= args.episodes:
            break
        with np.load(f) as z:
            raw, obs, masks = z["raw"], z["obs"], z["masks"]
        if raw.shape[1] < P.OBS_LEN_V036 or obs.shape[1] != S.OBS_DIM or len(masks) < 20:
            continue
        used += 1
        acts = S.masks_to_actions(masks)
        T = len(acts)
        hp = raw[:, P.I_P_HP]
        t = np.arange(T - H)
        low = np.stack([hp[t + k] for k in range(1, H + 1)], 1).min(1)
        live = (raw[:T - H, P.I_GLOBAL_SPEED] > 0) & (hp[:T - H] > 0) & (raw[:T - H, P.I_P_VULNERABLE] > 0)
        t = t[live]
        if len(t) == 0:
            continue
        y = low[t] < hp[t]
        with torch.inference_mode():
            # MLP: this step's and the previous step's features, the pressed action held K steps
            prev = np.concatenate([obs[:1], obs[:-1]])
            parts = [obs[t], prev[t]][:mlp.cfg.stack]
            st = torch.as_tensor(np.concatenate(parts, 1), dtype=torch.float32)
            own = torch.as_tensor(DG.encode_actions(np.repeat(acts[t][:, None], mlp.cfg.k_plan, 1)))
            pl = DG.plan_tensor(own, torch.ones(len(t), mlp.cfg.k_plan))
            r_mlp = torch.sigmoid(mlp(st, pl))[:, m_hidx].numpy()
            # map: tokens, motion state, plans
            tok = episode_tokens(raw)
            ms = torch.as_tensor(episode_samples(raw, acts)["state"][t])
            enc = dmap.encode(*(torch.as_tensor(tok[k][t]) for k in ("haz", "hmask", "player", "boss", "kin")))
            out = {}
            for name, plan in (("map_held", np.repeat(acts[t][:, None], STEPS, 1)),
                               ("map_actual", np.stack([np.concatenate([acts, np.repeat(acts[-1:], STEPS, 0)])[i:i + STEPS] for i in t]))):
                mv = motion(ms, torch.as_tensor(DG.encode_actions(plan).reshape(len(t), -1))).numpy()[:, hs - 1]
                qx = torch.as_tensor(np.clip(raw[t, P.I_P_X][:, None] + mv[..., 0] * UNIT, *X_RANGE), dtype=torch.float32)
                qy = torch.as_tensor(raw[t, P.I_P_Y][:, None] + mv[..., 1] * UNIT, dtype=torch.float32)
                bh = torch.as_tensor(np.clip(mv[..., 2], 0.3, 1.2) * BOX_H, dtype=torch.float32)
                bw = torch.full_like(bh, BOXES[0][0])
                hi = hidx[None].expand(len(t), -1)
                p = torch.sigmoid(dmap.decode(enc, qx, qy, hi, bw, bh)).numpy()
                out[name] = 1 - np.prod(1 - p, 1)
        rows["y"].append(y)
        rows["stage"].append(raw[t, P.I_STAGE_ORD])
        rows["mlp"].append(r_mlp)
        rows["map_held"].append(out["map_held"])
        rows["map_actual"].append(out["map_actual"])
    R = {k: np.concatenate(v) for k, v in rows.items()}
    print(f"{used} validation episodes, {len(R['y'])} steps with the player vulnerable, hit within {H} steps after "
          f"{R['y'].mean():.1%} of them")
    for name, sel in (("all stages", np.ones(len(R["y"]), bool)), ("stage 1", R["stage"] == 0)):
        y = R["y"][sel]
        print(f"-- {name}: {sel.sum()} steps, {y.mean():.1%} before a hit")
        for k, label in (("mlp", "MLP, pressed action held 4 steps"), ("map_held", "map, pressed action held 6 steps"),
                         ("map_actual", "map, buttons really pressed")):
            p = R[k][sel]
            line = f"  {label:34s} AUC {DG.auc(y, p):.3f}  AP {DG.average_precision(y, p):.3f} |"
            for tau in (0.25, 0.3, 0.5):
                flag = p > tau
                prec = y[flag].mean() if flag.any() else float("nan")
                line += f"  >{tau}: flags {flag.mean():5.1%} of steps, {prec:.0%} of them before hits, catches {flag[y].mean():.0%} of hits;"
            print(line)


if __name__ == "__main__":
    main()
