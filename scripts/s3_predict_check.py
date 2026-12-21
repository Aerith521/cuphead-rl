"""Offline check of cuphead_rl.s3_predict (Saltbaker stage 3) on recorded stage-3 fights: every hazard's predicted
centre 1..9 steps ahead against where it really was (matched by id; for the body, whose direction after its drop is
unknown, the better of its two paths), per class, next to the constant-velocity baseline; and, at the recorded hits,
how far the culprit's reported box was from the player's (what HURT_PAD should cover).

    .venv/Scripts/python.exe scripts/s3_predict_check.py [data dir] [episodes per port]
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl.s2_predict import box_gap  # noqa: E402
from cuphead_rl.s3_predict import S3Predictor, classify  # noqa: E402

H = 9
STAGE3 = 2


def files_of(d: str, per_port: int) -> list[str]:
    names = sorted(e.name for e in os.scandir(d) if e.name.endswith(".npz"))
    byport = defaultdict(list)
    for n in names:
        byport[n.split("_")[2]].append(n)
    return [os.path.join(d, f) for p in sorted(byport)
            for f in sorted(byport[p], key=lambda s: int(s.split("_")[3][:-4]))[-per_port:]]


def positions(o) -> dict[int, tuple[float, float, str]]:
    n = min(int(o[P.I_N_HAZ]), P.MAX_HAZ)
    Hz = o[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    ids = o[P.HAZ_ID0:P.HAZ_ID0 + n].astype(int)
    return {int(i): (float(h[0]), float(h[1]), classify(h[4], h[2], h[3])) for h, i in zip(Hz, ids) if i}


def boxes(o) -> dict[int, tuple[str, np.ndarray]]:
    n = min(int(o[P.I_N_HAZ]), P.MAX_HAZ)
    Hz = o[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    ids = o[P.HAZ_ID0:P.HAZ_ID0 + n].astype(int)
    return {int(i): (classify(h[4], h[2], h[3]), np.array(h[:4], np.float64)) for h, i in zip(Hz, ids)
            if i and int(round(h[4])) != P.HAZ_OWN_PARRY and h[2] > 0}


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/salt_stage3_v1"
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    err = defaultdict(lambda: defaultdict(list))      # cls -> k -> errors
    base = defaultdict(lambda: defaultdict(list))
    hit_gap = defaultdict(list)
    for f in files_of(d, per):
        raw = np.load(f)["raw"].astype(np.float32)
        pr = S3Predictor()
        prev = None
        for t in range(len(raw)):
            o = raw[t]
            if int(o[P.I_STAGE_ORD]) != STAGE3:
                pr.reset()
                prev = None
                continue
            pr.update(o)
            if t + H < len(raw) and (raw[t + 1:t + H + 1, P.I_STAGE_ORD] == STAGE3).all():
                pred, cls = pr.predict(H)
                cid = pr.column_ids()
                fut = [positions(raw[t + k]) for k in range(1, H + 1)]
                now = positions(o)
                best = {}
                for j, (i, c) in enumerate(zip(cid, cls)):
                    e = []
                    for k in (1, 3, 6, 9):
                        if i in fut[k - 1]:
                            e.append((k, np.hypot(pred[k - 1, j, 0] - fut[k - 1][i][0], pred[k - 1, j, 1] - fut[k - 1][i][1])))
                    if e and (i not in best or sum(v for _, v in e) < sum(v for _, v in best[i][1])):
                        best[i] = (c, e)
                for i, (c, e) in best.items():
                    for k, v in e:
                        err[c][k].append(v)
                    if prev is not None and i in prev and i in now:
                        vx, vy = now[i][0] - prev[i][0], now[i][1] - prev[i][1]
                        for k in (1, 3, 6, 9):
                            if i in fut[k - 1]:
                                base[c][k].append(np.hypot(now[i][0] + vx * k - fut[k - 1][i][0],
                                                           now[i][1] + vy * k - fut[k - 1][i][1]))
            prev = positions(o)
            if t + 1 < len(raw) and raw[t + 1, P.I_P_HP] < o[P.I_P_HP] and raw[t + 1, P.I_STAGE_ORD] == STAGE3:
                # the culprit: the hazard closest to her box over the hit step's 4 frames: hazards interpolated to
                # the next sample, her box carried on with her last move (at 1 HP the next sample has her dead, 0x0)
                b0 = o[P.PBOX0:P.PBOX0 + 4].astype(np.float64)
                b1 = b0.copy()
                if t > 0 and raw[t - 1, P.I_STAGE_ORD] == STAGE3:
                    b1[:2] += b0[:2] - raw[t - 1, P.PBOX0:P.PBOX0 + 2]
                h0, h1 = boxes(o), boxes(raw[t + 1])
                best = None
                for i, (c, bx0) in h0.items():
                    bx1 = h1.get(i, (c, bx0))[1]
                    for f in (0.25, 0.5, 0.75, 1.0):
                        pb = b0 + f * (b1 - b0)
                        hb = bx0 + f * (bx1 - bx0)
                        g = float(box_gap(hb[0], hb[1], hb[2], hb[3], pb[0], pb[1], pb[2], pb[3]))
                        if best is None or g < best[0]:
                            best = (g, c)
                if best is not None:
                    hit_gap[best[1]].append(best[0])

    def pct(v, q):
        return np.percentile(v, q) if len(v) else np.nan

    print(f"{d}: prediction error (px, centre) by class, steps ahead: rules | constant velocity")
    for c in sorted(err):
        row = " ".join(f"{k}: {pct(err[c][k], 50):5.1f}/{pct(err[c][k], 90):6.1f}"
                       f" | {pct(base[c][k], 50):5.1f}/{pct(base[c][k], 90):6.1f}" for k in (1, 3, 6, 9))
        print(f"  {c:7s} n {len(err[c][1]):6d}  p50/p90  {row}")
    print("box gap at the hit (culprit = the hazard nearest her box over the hit step's frames) p50/p90/max:")
    for c, v in hit_gap.items():
        print(f"  {c:7s} {len(v):4d} hits: {np.median(v):.1f} / {np.percentile(v, 90):.1f} / {np.max(v):.1f}")


if __name__ == "__main__":
    main()
