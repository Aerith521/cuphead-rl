"""Offline check of the planner's models on held-out recordings (no game): before it is trusted with
Ms. Chalice's movement, how well do the 15-step heatmap + motion model see hits coming, and how often
would the planner take over?

    python scripts/eval_planner_offline.py --map runs/dmap_v2/danger_map.pt --motion runs/motion_v2/motion.pt \\
        --data data/salt_ppo_v5 data/salt_dreamer_v1_s1hp20 ... --out runs/planner_eval_v2

Held-out = every 10th episode of each folder (the validation split all the models train without).
For each live, vulnerable step t with 15 recorded steps after it:
  path risk   risk of the buttons really pressed over t..t+14 -> did a hit come within 6 / 15 steps?
              (the purest test of motion + heatmap: no guess about what the player does)
  hold risk   risk of holding this step's buttons for 1 s (what the planner calls the policy's own plan)
  v1 risk     the shipped shield (dmap_v1 + motion_v1, 6 steps) on the same states, for hits within 6
  + pit rule  the same with the stage-4 pit rule (planner.pit_risk) folded in; takeover uses it too
  takeover    would the planner override the movement at keep margins 0.05 / 0.1 / 0.2; how often on the
              steps that really were followed by a hit within 15 steps (recall) vs not (false alarms)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cuphead_rl import protocol as P  # noqa: E402

K = 15
MARGINS = (0.05, 0.1, 0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, default=ROOT / "runs/dmap_v2/danger_map.pt")
    ap.add_argument("--motion", type=Path, default=ROOT / "runs/motion_v2/motion.pt")
    ap.add_argument("--v1-map", type=Path, default=ROOT / "runs/dmap_v1/danger_map.pt")
    ap.add_argument("--v1-motion", type=Path, default=ROOT / "runs/motion_v1/motion.pt")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--per-folder", type=int, default=12, help="held-out episodes per folder")
    ap.add_argument("--stride", type=int, default=2, help="score every n-th step")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/planner_eval_v2")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    from cuphead_rl import salt_env as S
    from cuphead_rl.danger_map import auc, average_precision
    from cuphead_rl.dataset import episode_files
    from cuphead_rl.map_shield import load as load_shield
    from cuphead_rl.planner import load as load_planner

    pl = load_planner(args.map, args.motion, device=args.device)
    v1 = load_shield(args.v1_map, args.v1_motion, horizon=6, device=args.device, graph=False)
    hs = pl.hs
    print(f"planner horizons {list(hs)}, motion steps {pl.steps}", flush=True)
    rows = []
    t0 = time.perf_counter()
    for d in args.data:
        style = "dreamer" if "dreamer" in d else "ppo"
        files = [f for i, f in enumerate(episode_files(ROOT / d if not Path(d).is_absolute() else Path(d))) if i % 10 == 0]
        for f in files[:args.per_folder]:
            with np.load(f) as z:
                raw = np.asarray(z["raw"], np.float32)
                acts = S.masks_to_actions(z["masks"])
            if raw.shape[1] < P.OBS_LEN:
                raw = np.pad(raw, ((0, 0), (0, P.OBS_LEN - raw.shape[1])))
            T = min(len(raw), len(acts))
            hp = raw[:, P.I_P_HP]
            pl.reset()
            v1.reset()
            for t in range(T - 1):
                pl.observe_state(raw[t])
                v1.observe_state(raw[t])
                a = acts[t]
                scored = (t % args.stride == 0 and t + K < T and raw[t, P.I_P_VULNERABLE] > 0
                          and raw[t, P.I_GLOBAL_SPEED] > 0)
                if scored:
                    plans = np.concatenate([pl._own(a), pl._plans(a), acts[t:t + K][None]])
                    p = pl._decode(*pl._plan_queries(plans)).reshape(len(plans), len(hs))
                    risk15 = 1 - np.prod(1 - p, 1)
                    pit = pl._pit                                   # stage 4: the path drops into the pit
                    risk6 = 1 - np.prod(1 - p[:, hs <= 6], 1)
                    own, best = risk15[0], risk15[1:-1].min()
                    r1 = v1.decide(a, shield=False)[1]
                    rows.append({"style": style, "stage": int(raw[t, P.I_STAGE_ORD]),
                                 "hit6": bool(hp[t + 1:t + 7].min() < hp[t]),
                                 "hit15": bool(hp[t + 1:t + 1 + K].min() < hp[t]),
                                 "path15": float(risk15[-1]), "path6": float(risk6[-1]),
                                 "hold15": float(own), "hold6": float(risk6[0]), "best15": float(best),
                                 "v1": float(r1), "path15p": float(1 - (1 - risk15[-1]) * (1 - pit[-1])),
                                 "hold15p": float(1 - (1 - own) * (1 - pit[0])),
                                 "best15p": float((1 - (1 - risk15[1:-1]) * (1 - pit[1:-1])).min())})
                else:
                    v1.record(a)
                pl.acts = (pl.acts + [np.asarray(a, np.int64)])[-2:]
            print(f"{f.parent.name}/{f.name}: {len(rows)} scored steps so far, {time.perf_counter() - t0:.0f}s", flush=True)

    def block(rs, title):
        if len(rs) < 50:
            return [f"{title}: {len(rs)} steps (too few)"]
        g = lambda k: np.array([r[k] for r in rs], np.float64)  # noqa: E731
        h6, h15 = g("hit6").astype(bool), g("hit15").astype(bool)
        L = [f"{title}: {len(rs)} steps, hit within 6 / 15 steps on {h6.mean():.1%} / {h15.mean():.1%}"]
        if h15.any() and not h15.all():
            L.append(f"  path risk 15 vs hit15  AUC {auc(h15, g('path15')):.3f}  AP {average_precision(h15, g('path15')):.3f}"
                     f"  (mean risk {g('path15').mean():.3f} vs rate {h15.mean():.3f})")
            L.append(f"  hold risk 15 vs hit15  AUC {auc(h15, g('hold15')):.3f}  AP {average_precision(h15, g('hold15')):.3f}")
            L.append(f"  + pit rule: path AUC {auc(h15, g('path15p')):.3f} AP {average_precision(h15, g('path15p')):.3f}, "
                     f"hold AUC {auc(h15, g('hold15p')):.3f} AP {average_precision(h15, g('hold15p')):.3f}")
        if h6.any() and not h6.all():
            L.append(f"  path risk 6  vs hit6   AUC {auc(h6, g('path6')):.3f}  AP {average_precision(h6, g('path6')):.3f}")
            L.append(f"  hold risk 6  vs hit6   AUC {auc(h6, g('hold6')):.3f}   | v1 shield (6 steps) AUC {auc(h6, g('v1')):.3f}"
                     f"  AP {average_precision(h6, g('v1')):.3f}")
        gap = g("hold15p") - g("best15p")
        for m in MARGINS:
            take = gap > m
            L.append(f"  takeover at margin {m:.2f}: {take.mean():.1%} of steps; {take[h15].mean():.1%} of steps before a hit, "
                     f"{take[~h15].mean():.1%} of the others; own {g('hold15p')[take].mean() if take.any() else 0:.2f} -> "
                     f"best {g('best15p')[take].mean() if take.any() else 0:.2f}")
        return L

    lines = [f"planner models {args.map} + {args.motion}; v1 {args.v1_map} + {args.v1_motion}", ""]
    for style in ("ppo", "dreamer"):
        rs = [r for r in rows if r["style"] == style]
        lines += block(rs, f"{style} style, all stages")
        for st in range(4):
            lines += block([r for r in rs if r["stage"] == st], f"  {style} stage {st + 1}")
        lines.append("")
    txt = "\n".join(lines)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval.txt").write_text(txt + "\n", encoding="utf-8")
    np.save(args.out / "rows.npy", rows, allow_pickle=True)
    print(txt)
    print(f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
