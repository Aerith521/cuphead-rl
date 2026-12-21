"""Offline judge (no game, no world model): on the same held-out real states, how risky are the buttons
each policy would press? Lets Dreamer agents trained in different world models be ranked by a model none of
them was trained against (the planner's heatmap + motion model, with the stage-4 pit rule).

    python scripts/judge_policies_offline.py --policies runs/dreamer_salt_v1bc/agent.pt runs/dreamer_salt_v2bc/agent.pt \\
        --data data/salt_dreamer_v1_s1hp20 data/salt_ppo_v5 --out runs/judge_v2

Each recorded episode is replayed; at every step each policy sees the recorded observation, picks its
buttons (sampled, as in the game), and is then told the buttons really pressed, so all of them follow the
same real path. Scored: the risk of holding the policy's buttons for the judge's horizon (1 s), the same for
the recorded buttons and for the judge's safest plan; the share of steps above 0.5; pit falls in stage 4;
and what the policy does (aim up, EX, dash, jump) so a safer agent that stopped attacking shows up.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--map", type=Path, default=ROOT / "runs/dmap_v2/danger_map.pt")
    ap.add_argument("--motion", type=Path, default=ROOT / "runs/motion_v2/motion.pt")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--per-folder", type=int, default=10, help="held-out episodes per folder (every 10th)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/judge_v2")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    from cuphead_rl.dataset import episode_files
    from cuphead_rl.dreamer import load_policy
    from cuphead_rl.planner import load as load_planner

    judge = load_planner(args.map, args.motion, device=args.device)
    names = [Path(p).parent.name + ("" if Path(p).stem in ("agent", "latest") else "/" + Path(p).stem) for p in args.policies]
    pols = [load_policy(p, device=args.device) for p in args.policies]
    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.perf_counter()
    for d in args.data:
        files = [f for i, f in enumerate(episode_files(ROOT / d if not Path(d).is_absolute() else Path(d))) if i % 10 == 0]
        for f in files[:args.per_folder]:
            with np.load(f) as z:
                raw, obs, acts = np.asarray(z["raw"], np.float32), np.asarray(z["obs"], np.float32), np.asarray(z["actions"])
            if raw.shape[1] < P.OBS_LEN:
                raw = np.pad(raw, ((0, 0), (0, P.OBS_LEN - raw.shape[1])))
            T = min(len(acts), len(obs), len(raw))
            judge.reset()
            for p in pols:
                p.reset()
            for t in range(T):
                judge.observe_state(raw[t])
                chosen = []
                for p in pols:
                    a = np.asarray(p.act(obs[t], rng, False, raw=raw[t]), np.int64)
                    chosen.append(a)
                    if hasattr(p, "set_last_action"):
                        p.set_last_action(acts[t])
                if (t % args.stride == 0 and raw[t, P.I_P_VULNERABLE] > 0 and raw[t, P.I_GLOBAL_SPEED] > 0):
                    rec = np.asarray(acts[t], np.int64)
                    plans = np.concatenate([judge._own(a) for a in chosen] + [judge._own(rec), judge._plans(rec)])
                    risk = judge._plan_risk(plans)
                    pit = judge._pit
                    k = len(pols)
                    rows.append({"folder": Path(d).name, "stage": int(raw[t, P.I_STAGE_ORD]),
                                 "risk": risk[:k].tolist(), "pit": (pit[:k] > 0.5).tolist(),
                                 "rec": float(risk[k]), "rec_pit": bool(pit[k] > 0.5), "best": float(risk[k + 1:].min()),
                                 "up": [int(a[1] == 1) for a in chosen], "ex": [int(a[5] == 1) for a in chosen],
                                 "dash": [int(a[4] == 1) for a in chosen], "jump": [int(a[2] == 1) for a in chosen]})
                judge.acts = (judge.acts + [np.asarray(acts[t], np.int64)])[-2:]
            print(f"{Path(d).name}/{f.name}: {len(rows)} scored steps, {time.perf_counter() - t0:.0f}s", flush=True)

    def block(rs, title):
        if len(rs) < 30:
            return [f"{title}: {len(rs)} steps (too few)"]
        R = np.array([r["risk"] for r in rs])
        L = [f"{title}: {len(rs)} steps | recorded buttons risk {np.mean([r['rec'] for r in rs]):.3f}, "
             f"judge's safest plan {np.mean([r['best'] for r in rs]):.3f}"]
        for j, n in enumerate(names):
            g = lambda k: np.mean([r[k][j] for r in rs])  # noqa: E731
            L.append(f"  {n:34s} risk {R[:, j].mean():.3f}  >0.5 on {np.mean(R[:, j] > 0.5):5.1%}  pit {g('pit'):5.1%} | "
                     f"up {g('up'):4.0%} EX {g('ex'):4.0%} dash {g('dash'):4.0%} jump {g('jump'):4.0%}")
        return L

    lines = [f"judge {args.map} + {args.motion} (risk of holding the buttons {judge.steps} steps; pit rule in stage 4)", ""]
    for folder in dict.fromkeys(r["folder"] for r in rows):
        rs = [r for r in rows if r["folder"] == folder]
        lines += block(rs, folder)
        for st in range(4):
            sub = [r for r in rs if r["stage"] == st]
            if sub:
                lines += block(sub, f"  {folder} stage {st + 1}")
        lines.append("")
    lines += block(rows, "ALL")
    txt = "\n".join(lines)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval.txt").write_text(txt + "\n", encoding="utf-8")
    (args.out / "rows.json").write_text(json.dumps({"names": names, "rows": rows}), encoding="utf-8")
    print(txt)
    print(f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
