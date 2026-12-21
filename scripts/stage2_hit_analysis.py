"""Where do hits in one Saltbaker stage come from? For every HP loss in the chosen stage of the recorded
episodes: the nearest damaging hazard (kind and collider size) over the hit step and the step before it,
the boss state, how long into the stage it was, and where the player was (ground/air, screen third).
Exposure per boss state gives hits per minute, so a frequent state is not blamed just for being frequent.

    uv run python scripts/stage2_hit_analysis.py data/salt_s2_spec_v1 --first 137      # v6 policy (warm-up)
    uv run python scripts/stage2_hit_analysis.py data/salt_ppo_v6 --last 400 --stage 1
"""
import argparse
import glob
import os
from collections import Counter, defaultdict

import numpy as np

from cuphead_rl import protocol as P

KIND = {P.HAZ_ENEMY: "enemy", P.HAZ_PROJECTILE: "projectile", P.HAZ_PARRY: "parryable"}
STEP_S = 4 / 60   # frame skip 4


def gap(pb, h):
    dx = np.maximum(0, np.abs(pb[0] - h[:, 0]) - (pb[2] + h[:, 2]) / 2)
    dy = np.maximum(0, np.abs(pb[1] - h[:, 1]) - (pb[3] + h[:, 3]) / 2)
    return np.hypot(dx, dy)


def nearest(raw_t):
    n = min(int(raw_t[P.I_N_HAZ]), P.MAX_HAZ)
    if n == 0:
        return None
    h = raw_t[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    keep = np.round(h[:, 4]) != P.HAZ_OWN_PARRY
    if not keep.any():
        return None
    h = h[keep]
    pb = raw_t[P.PBOX0:P.PBOX0 + 4]
    g = gap(pb, h)
    i = int(g.argmin())
    return float(g[i]), h[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--stage", type=int, default=1, help="stage label (0 = first; 1 = the second stage)")
    ap.add_argument("--first", type=int, default=0, help="only the N oldest recordings (by file time)")
    ap.add_argument("--last", type=int, default=0, help="only the N newest recordings")
    ap.add_argument("--near", type=float, default=40.0, help="px: a hazard this close counts as the source")
    a = ap.parse_args()

    files = []
    for d in a.folders:
        files += glob.glob(os.path.join(d, "*.npz"))
    files.sort(key=os.path.getmtime)
    if a.first:
        files = files[:a.first]
    if a.last:
        files = files[-a.last:]

    state_steps, state_hits = Counter(), Counter()
    src, src_size, t_in, where, ylev = Counter(), Counter(), Counter(), Counter(), Counter()
    exp_t, exp_w, exp_x = Counter(), Counter(), Counter()   # steps spent in each bucket (exposure)
    n_eps = n_steps = n_hits = deaths = 0
    hp_lost = []
    for f in files:
        raw = np.load(f)["raw"]
        if raw.shape[1] < P.OBS_LEN_V036:
            continue
        st = raw[:, P.I_STAGE_ORD].astype(int)
        idx = np.flatnonzero(st == a.stage)
        if len(idx) < 2:
            continue
        n_eps += 1
        t0 = idx[0]
        hp_lost.append(float(raw[t0, P.I_P_HP] - raw[idx[-1], P.I_P_HP]))
        deaths += int(raw[idx[-1], P.I_DEAD] > 0 or (idx[-1] == len(raw) - 1 and raw[-1, P.I_P_HP] <= 0))
        for t in idx[:-1]:
            if raw[t, P.I_GLOBAL_SPEED] <= 0:
                continue
            s = int(raw[t, P.I_STAGE_NAME])
            state_steps[s] += 1
            n_steps += 1
            sec = (t - t0) * STEP_S
            bt = ("0-3 s" if sec < 3 else "3-10 s" if sec < 10 else "10-30 s" if sec < 30 else "30-60 s"
                  if sec < 60 else "60 s+")
            bw = "air" if raw[t, P.I_P_GROUNDED] <= 0 else "ground"
            x = raw[t, P.I_P_X]
            bx = "left third" if x < -213 else "right third" if x > 213 else "middle third"
            exp_t[bt] += 1; exp_w[bw] += 1; exp_x[bx] += 1
            if raw[t + 1, P.I_P_HP] < raw[t, P.I_P_HP]:
                n_hits += 1
                state_hits[s] += 1
                best = None
                for u in (t + 1, t):
                    r = nearest(raw[u])
                    if r is not None and (best is None or r[0] < best[0]):
                        best = r
                if best is None or best[0] > a.near:
                    src["nothing within %d px" % a.near] += 1
                else:
                    k = KIND.get(int(round(best[1][4])), "kind %d" % round(best[1][4]))
                    src[k] += 1
                    w, h = best[1][2], best[1][3]
                    src_size[f"{k} {int(round(w / 20) * 20)}x{int(round(h / 20) * 20)}"] += 1
                t_in[bt] += 1; where[bw] += 1; ylev[bx] += 1
    if not n_eps:
        print("no episodes with that stage")
        return
    mins = n_steps * STEP_S / 60
    print(f"{len(files)} recordings, {n_eps} reach stage label {a.stage}; {mins:.1f} min live in it, {n_hits} hits "
          f"({n_hits / max(mins, 1e-9):.1f}/min), HP lost per episode {np.mean(hp_lost):.2f}, deaths in it {deaths}")

    def table(title, c, total, exp=None):
        print(f"\n{title}")
        for k, v in c.most_common(12):
            e = "" if exp is None else (f"  | {exp[k] / n_steps:5.1%} of the time, "
                                        f"{v / max(exp[k] * STEP_S / 60, 1e-9):5.1f} hits/min")
            print(f"  {v:4d}  {v / total:5.1%}  {k}{e}")
    table("nearest damaging hazard at the hit:", src, n_hits)
    table("... by kind and collider size (px, rounded to 20):", src_size, n_hits)
    table("time into the stage:", t_in, n_hits, exp_t)
    table("player:", where, n_hits, exp_w)
    table("screen position:", ylev, n_hits, exp_x)
    print("\nboss state (I_STAGE_NAME): share of time, hits, hits/min")
    for s, n in state_steps.most_common():
        m = n * STEP_S / 60
        print(f"  state {s:4d}: {n / n_steps:5.1%} of the time, {state_hits[s]:4d} hits, {state_hits[s] / max(m, 1e-9):5.1f}/min")


if __name__ == "__main__":
    main()
