"""Stage-1 hazard predictor (cuphead_rl/s1_predict, 2026-12-15) on recorded stage-1 fights: strawberries, sugar
cubes and limes land where the recording has them 1..9 steps later (to the pixel, except right after the game froze
on a hit); the dough and the swooper mostly; and the rule shield with stages (0,) gives the same safe sets from its
three-phase search as from all 600 plans. scripts/s2_predict_eval.py --stage 0 measures hits seen in advance."""
import glob
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl.s1_predict import S1Predictor, classify  # noqa: E402
from cuphead_rl.s2_shield import S2Shield  # noqa: E402

ROOT = Path(__file__).parent.parent
H = 9


def positions(raw):
    out = []
    for r in raw:
        n = min(int(r[P.I_N_HAZ]), P.MAX_HAZ)
        hz = r[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
        ids = r[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64)
        out.append({int(i): (float(h[0]), float(h[1])) for h, i in zip(hz, ids) if i != 0})
    return out


def main():
    files = sorted(glob.glob(str(ROOT / "data" / "salt_full_v1" / "*.npz")), key=os.path.getmtime)[-6:]
    if not files:
        print("skipped: no data/salt_full_v1 recordings")
        return
    err = defaultdict(list)
    sh = S2Shield(stages=(0,))
    shield_steps = 0
    for f in files:
        raw = np.load(f)["raw"].astype(np.float32)
        st = raw[:, P.I_STAGE_ORD]
        pos = positions(raw)
        pr = S1Predictor()
        sh.reset()
        for t in range(len(raw)):
            sh.observe_state(raw[t])
            if st[t] != 0:
                pr.reset()
                continue
            pr.update(raw[t])
            if t % 7 == 0:
                safe = sh.safe_moves()
                assert safe is not None and (safe == sh._safe_moves_full()).all()
                shield_steps += 1
            if t + H >= len(raw) or (st[t:t + H + 1] != 0).any() or (raw[t:t + H + 1, P.I_GLOBAL_SPEED] <= 0).any():
                continue
            pred, cls = pr.predict(H)
            rev = {id(tr): i for i, tr in pr.tracks.items()}
            slots = pr._slots()
            for j, (tr, var) in enumerate(slots):
                if var == 1 or (j + 1 < len(slots) and slots[j + 1][1] == 1):
                    continue        # a sugar cube seen once: two guesses, checked in the error script, not here
                i = rev[id(tr)]
                for k in range(1, H + 1):
                    if i in pos[t + k] and pred[k - 1, j, 2] > 0:
                        ax, ay = pos[t + k][i]
                        err[cls[j]].append(np.hypot(pred[k - 1, j, 0] - ax, pred[k - 1, j, 1] - ay))
    summary = {c: (len(e), float(np.median(e)), float(np.percentile(e, 90))) for c, e in err.items()}
    for c in ("straw", "sugar", "lime"):
        n, med, p90 = summary[c]
        assert n > 100 and p90 < 1.0, (c, summary[c])
    assert summary["dough"][1] < 5 and summary["swooper"][1] < 1, summary
    assert classify(P.HAZ_ENEMY, 190, 346) == "boss" and classify(P.HAZ_PARRY, 54, 54) == "sugar"
    print("ok: " + ", ".join(f"{c} {n} predictions median {m:.1f} px p90 {p:.1f}" for c, (n, m, p) in
                             sorted(summary.items())) + f"; shield safe sets = all 600 plans on {shield_steps} steps")


if __name__ == "__main__":
    main()
