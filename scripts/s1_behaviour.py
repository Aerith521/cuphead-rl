"""Stage-1 behaviour of a run by minutes since its first episode (episodes starting in stage 1). numpy only.

    .venv/Scripts/python.exe -I scripts/s1_behaviour.py . salt_full_v1

t = stage-1 seconds, hits = HP lost in stage 1 (hit_air: while airborne), dps = boss HP per second,
dashing = share of steps dashing, dash_per_s = dash starts per second, dash_btn = share of steps with the dash
button held (v6 holds it ~96% and dashes by releasing), ex = EX button share. Window 0-3.3 min = critic warm-up
(policy still = the init checkpoint).
"""
import glob, os, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from cuphead_rl import protocol as P
STEP = 4 / 60
files = sorted(glob.glob(os.path.join(sys.argv[1], "data", sys.argv[2], "*.npz")), key=os.path.getmtime)
t0 = os.path.getmtime(files[0]) - 60
wins = [(0, 3.3), (3.3, 20), (20, 60)] + [(60 * k, 60 * (k + 1)) for k in range(1, 30)]
rows = {w: [] for w in wins}
for f in files:
    m = (os.path.getmtime(f) - t0) / 60
    w = next(w for w in wins if w[0] <= m < w[1])
    z = np.load(f, allow_pickle=True)
    raw, act = z["raw"], z["actions"].astype(int)
    st = raw[:, P.I_STAGE_ORD].astype(int)
    if st[0] != 0:
        continue
    s1 = np.flatnonzero(st == 0)
    end = s1[-1] + 1
    if end >= len(raw) or end < 30:
        continue
    r, a = raw[:end + 1], act[:end]
    n = len(a)
    hp = r[:, P.I_P_HP]
    dh = np.clip(-np.diff(hp), 0, None)
    hit_air = dh[r[:-1, P.I_P_GROUNDED] <= 0].sum()
    boss = r[:, P.I_BOSS_HP]
    dash_start = ((r[1:, P.I_P_DASHING] > 0) & (r[:-1, P.I_P_DASHING] <= 0)).sum()
    rows[w].append(dict(
        t=n * STEP, hits=dh.sum(), hit_air=hit_air, dps=(boss[0] - boss[-1]) / (n * STEP),
        dashing=(r[:-1, P.I_P_DASHING] > 0).mean(), dash_per_s=dash_start / (n * STEP),
        ground=(r[:-1, P.I_P_GROUNDED] > 0).mean(), x=r[:-1, P.I_P_X].mean(), xabs=np.abs(r[:-1, P.I_P_X]).mean(),
        h_none=(a[:, 0] == 0).mean(), h_l=(a[:, 0] == 1).mean(), h_r=(a[:, 0] == 2).mean(),
        v_up=(a[:, 1] == 1).mean(), v_dn=(a[:, 1] == 2).mean(), jump=a[:, 2].mean(), dash_btn=a[:, 4].mean(),
        ex=a[:, 5].mean(), meter=r[:-1, P.I_P_SUPER].mean(), duck=(r[:-1, P.I_P_DUCKING] > 0).mean()))
keys = ["t", "hits", "hit_air", "dps", "dashing", "dash_per_s", "ground", "x", "xabs", "h_none", "h_l", "h_r",
        "v_up", "v_dn", "jump", "dash_btn", "ex", "meter", "duck"]
print("window(min)  n  " + " ".join(f"{k:>8s}" for k in keys))
for w in wins:
    if not rows[w]:
        continue
    d = {k: np.mean([e[k] for e in rows[w]]) for k in keys}
    print(f"{w[0]:5.1f}-{min(w[1], 9999):5.1f} {len(rows[w]):3d} " + " ".join(f"{d[k]:8.3f}" for k in keys))
print("files", len(files), "last mtime", time.strftime("%H:%M", time.localtime(os.path.getmtime(files[-1]))))
