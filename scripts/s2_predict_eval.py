"""How well does each hazard predictor see stage-2 (or, with --stage 0, stage-1) hits coming? Offline, on recorded
fights.

For every live step t of stage label 1 the predictor places each visible hazard 1..H steps ahead; those boxes are
checked against the player's real boxes at t+1..t+H (the path the player really took), so this measures the
hazard prediction alone. Three predictors:
  static  hazards stay where they are
  linear  constant velocity from the last two observations (about what the observation's velocities give)
  exact   cuphead_rl.s2_predict (--stage 0: s1_predict), the game's own attack rules
Reports AUC of -(smallest predicted gap) for "hit within h steps", precision/recall of "predicted touch", and per
hit how early the predictor saw it (lead: the largest L such that the prediction made L steps before the hit
already put a hazard on the player at the hit), split by what hit.

    uv run python scripts/s2_predict_eval.py data/salt_s2_spec_v1 --first 137
    uv run python scripts/s2_predict_eval.py data/salt_full_v1 --last 300 --stage 0
"""
import argparse
import glob
import os
from collections import Counter, defaultdict

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl import s1_predict, s2_predict
from cuphead_rl.danger import auc
from cuphead_rl.s2_predict import box_gap, predict_simple

HURT_PAD, classify, Predictor = s2_predict.HURT_PAD, s2_predict.classify, s2_predict.S2Predictor

H = 12
TOL = 8.0
MODELS = ("static", "linear", "exact")


SUB = (0.25, 0.5, 0.75, 1.0)


def gaps_for(cur: np.ndarray, pred: np.ndarray, pb0: np.ndarray, pb: np.ndarray, pad: np.ndarray):
    """Hazards now cur (N, 4) and predicted pred (H, N, 4); the player's box now pb0 (4,) and at the next steps
    pb (H, 4) -> smallest gap per step (H,), swept: both sides are interpolated at 4 points within each step
    (a leaf moves ~26 px a step, so a touch can fall between two observations); less each hazard's hurt pad."""
    if pred.shape[1] == 0:
        return np.full(len(pb), 1e4)
    hz = np.concatenate([cur[None], pred], 0)               # (H+1, N, 4)
    pl = np.concatenate([pb0[None], pb], 0)                 # (H+1, 4)
    out = np.full(len(pb), 1e4)
    for s in SUB:
        a = hz[:-1] + s * (hz[1:] - hz[:-1])
        a[..., 2:] = hz[1:, :, 2:]
        b = pl[:-1] + s * (pl[1:] - pl[:-1])
        g = box_gap(a[..., 0], a[..., 1], a[..., 2], a[..., 3], b[:, None, 0], b[:, None, 1], b[:, None, 2], b[:, None, 3])
        g = np.where(a[..., 2] > 0, np.maximum(g - pad[None, :], 0.0), 1e4).min(1)
        out = np.minimum(out, g)
    return out


def boxes_now(raw):
    n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
    Hz = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64)
    keep = (np.round(Hz[:, 4]) != P.HAZ_OWN_PARRY) & (ids != 0)
    pad = np.array([HURT_PAD.get(classify(h[4], h[2], h[3]), 0.0) for h in Hz[keep]])
    return Hz[keep, :4], pad


def hit_source(raw, u):
    """Class of the hazard nearest the player over steps u-1, u (the step the hit landed)."""
    pb = raw[u, P.PBOX0:P.PBOX0 + 4]
    best = (1e9, "none")
    for q in (raw[u - 1], raw[u]):
        n = min(int(q[P.I_N_HAZ]), P.MAX_HAZ)
        for h in q[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM):
            if round(h[4]) == P.HAZ_OWN_PARRY or classify(h[4], h[2], h[3]) == "boss":
                continue
            g = float(box_gap(h[0], h[1], h[2], h[3], *pb))
            if g < best[0]:
                c = classify(h[4], h[2], h[3])
                best = (g, ("jumper" if c == "arc" else c) if g < 40 else "none")
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--last", type=int, default=0)
    a = ap.parse_args()
    global HURT_PAD, classify, Predictor
    if a.stage == 0:
        HURT_PAD, classify, Predictor = s1_predict.HURT_PAD, s1_predict.classify, s1_predict.S1Predictor
    files = []
    for d in a.folders:
        files += glob.glob(os.path.join(d, "*.npz"))
    files.sort(key=os.path.getmtime)
    files = files[:a.first] if a.first else files
    files = files[-a.last:] if a.last else files

    G = {m: [] for m in MODELS}
    VUL, HIT = [], []
    leads = {m: [] for m in MODELS}
    src_all = []
    arc_cls = Counter()
    for f in files:
        raw = np.load(f)["raw"]
        if raw.shape[1] < P.OBS_LEN_V036:
            continue
        if a.stage == 0:        # the boss's own collider never hurts in stage 1: hide it from every predictor
            raw = raw.copy()
            for k in range(P.MAX_HAZ):
                c = P.HEADER + k * P.HAZ_DIM
                boss = (np.round(raw[:, c + 4]) == P.HAZ_ENEMY) & (raw[:, c + 3] > 250)
                raw[boss, c + 4] = P.HAZ_OWN_PARRY
        st = raw[:, P.I_STAGE_ORD].astype(int)
        idx = np.flatnonzero(st == a.stage)
        if len(idx) < H + 5:
            continue
        pr = Predictor()
        gaps = {m: np.full((len(raw), H), 1e4) for m in MODELS}
        for t in idx:
            pr.update(raw[t])
            if t + H >= len(raw) or st[t + H] != a.stage:
                continue
            pb = raw[t + 1:t + H + 1, P.PBOX0:P.PBOX0 + 4]
            pe, cls = pr.predict(H)
            arc_cls.update(c for c in cls if c in ("jumper", "arc"))
            pb0 = raw[t, P.PBOX0:P.PBOX0 + 4]
            gaps["exact"][t] = gaps_for(pr.current(), pe, pb0, pb, np.array([HURT_PAD.get(c, 0.0) for c in cls]))
            hist = [raw[t - 1], raw[t]] if t - 1 >= 0 and st[t - 1] == a.stage else [raw[t]]
            now, pad = boxes_now(raw[t])
            gaps["linear"][t] = gaps_for(now, predict_simple(hist, H, "linear"), pb0, pb, pad)
            gaps["static"][t] = gaps_for(now, predict_simple(hist, H, "static"), pb0, pb, pad)
        live = (raw[:, P.I_GLOBAL_SPEED] > 0) & (st == a.stage)
        hp = raw[:, P.I_P_HP]
        hit = np.r_[False, (hp[1:] < hp[:-1]) & live[1:] & live[:-1]]
        ok = live.copy()
        ok[-H - 1:] = False
        for t in np.flatnonzero(ok):
            for m in MODELS:
                G[m].append(gaps[m][t])
            VUL.append(raw[t, P.I_P_VULNERABLE] > 0)
            HIT.append(hit[t + 1:t + H + 1])
        for u in np.flatnonzero(hit):
            src_all.append(hit_source(raw, u))
            for m in MODELS:
                L = 0
                for l in range(1, H + 1):
                    t = u - l
                    if t < 0 or st[t] != a.stage:
                        break
                    g = gaps[m][t]
                    if g[l - 1] <= TOL or (l >= 2 and g[l - 2] <= TOL):
                        L = l
                leads[m].append(L)

    VUL = np.array(VUL)
    HIT = np.array(HIT)
    G = {m: np.array(v) for m, v in G.items()}
    print(f"{len(files)} recordings, {len(VUL)} live steps, {len(src_all)} hits; 1 step = 1/15 s; arcs seen as {dict(arc_cls)}")
    for h in (3, 6, 12):
        y = HIT[:, :h].any(1)[VUL]
        line = [f"within {h:2d} steps ({h / 15:.1f}s): hit rate {y.mean():.3f} |"]
        for m in MODELS:
            g = G[m][VUL, :h].min(1)
            flag = g <= TOL
            prec = (y & flag).sum() / max(flag.sum(), 1)
            rec = (y & flag).sum() / max(y.sum(), 1)
            line.append(f"{m}: AUC {auc(y, -g):.3f}, touch predicted {flag.mean():.1%} of steps, "
                        f"precision {prec:.2f}, recall {rec:.2f} |")
        print(" ".join(line))
    print("\nhow early each hit was seen (lead, steps of 1/15 s; 0 = not seen):")
    src_all = np.array(src_all)
    for m in MODELS:
        L = np.array(leads[m])
        print(f"  {m:6s}: seen {np.mean(L > 0):.0%}, >=0.13s {np.mean(L >= 2):.0%}, >=0.27s {np.mean(L >= 4):.0%}, "
              f">=0.4s {np.mean(L >= 6):.0%}, >=0.6s {np.mean(L >= 9):.0%}, median lead {np.median(L):.0f}")
    print("\nexact predictor by what hit:")
    L = np.array(leads["exact"])
    Ll = np.array(leads["linear"])
    for s, c in Counter(src_all).most_common():
        k = src_all == s
        print(f"  {s:15s} {c:4d} hits | exact: seen {np.mean(L[k] > 0):.0%}, >=0.27s {np.mean(L[k] >= 4):.0%}, "
              f">=0.4s {np.mean(L[k] >= 6):.0%} | linear: seen {np.mean(Ll[k] > 0):.0%}, >=0.27s {np.mean(Ll[k] >= 4):.0%}, "
              f">=0.4s {np.mean(Ll[k] >= 6):.0%}")
    g6 = G["exact"][VUL, :6].min(1)
    y6 = HIT[:, :6].any(1)[VUL]
    print("\nexact, 0.4 s: hit rate by smallest predicted gap")
    for lo, hi in ((0, TOL), (TOL, 20), (20, 40), (40, 80), (80, 160), (160, 1e9)):
        k = (g6 > lo if lo else g6 >= 0) & (g6 <= hi)
        print(f"  gap {lo:5.0f}-{hi if hi < 1e9 else float('inf'):5.0f} px: {k.mean():6.1%} of steps, hit rate {y6[k].mean() if k.any() else float('nan'):.3f}")


if __name__ == "__main__":
    main()
