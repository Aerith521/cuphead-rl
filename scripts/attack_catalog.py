"""What does the boss throw in one Saltbaker stage? Follows every hazard through the recordings by its id
(plugin >= 0.3.6 keeps a hazard's id while its collider exists) and summarizes each kind of hazard
(kind + collider size): how often one appears, where it appears, how it moves (speed, direction, gravity,
hops), how long it lives, which turret it came from, and how many of the player's hits it caused.
Optionally draws sample trajectories per kind (--plot file.png).

    uv run python scripts/attack_catalog.py data/salt_s2_spec_v1 --first 137 --stage 1 --plot runs/s2_attacks.png
"""
import argparse
import glob
import os
from collections import Counter, defaultdict

import numpy as np

from cuphead_rl import protocol as P

KIND = {P.HAZ_ENEMY: "enemy", P.HAZ_PROJECTILE: "projectile", P.HAZ_PARRY: "parryable"}
DT = 4 / 60


def key_of(h):
    return f"{KIND.get(int(round(h[4])), int(round(h[4])))} {int(round(h[2] / 20) * 20)}x{int(round(h[3] / 20) * 20)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=0)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    files = []
    for d in a.folders:
        files += glob.glob(os.path.join(d, "*.npz"))
    files.sort(key=os.path.getmtime)
    files = files[:a.first] if a.first else files
    files = files[-a.last:] if a.last else files

    tracks = []          # one dict per hazard life
    minutes = 0.0
    hits_by = Counter()
    n_hits = 0
    arena = []
    for f in files:
        raw = np.load(f)["raw"]
        if raw.shape[1] < P.OBS_LEN_V037 + 30:
            continue
        st = raw[:, P.I_STAGE_ORD].astype(int)
        idx = np.flatnonzero((st == a.stage) & (raw[:, P.I_GLOBAL_SPEED] > 0))
        if len(idx) < 10:
            continue
        minutes += len(idx) * DT / 60
        live = {}
        for t in idx:
            r = raw[t]
            n = min(int(r[P.I_N_HAZ]), P.MAX_HAZ)
            H = r[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
            ids = r[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64)
            seen = set()
            turrets = [(i, r[P.TURRET_ST0 + 4 * i + 3]) for i in range(4) if r[P.TURRET_ST0 + 4 * i] > 0]
            for h, i in zip(H, ids):
                if round(h[4]) == P.HAZ_OWN_PARRY or i == 0:
                    continue
                seen.add(i)
                tr = live.get(i)
                if tr is None:
                    tr = live[i] = {"key": key_of(h), "t": [], "x": [], "y": [], "w": h[2], "h": h[3],
                                    "flag": h[5], "px": r[P.I_P_X], "py": r[P.I_P_Y], "turrets": turrets,
                                    "on_left": r[P.I_BOSS_ON_LEFT], "hits": 0, "file": f}
                tr["t"].append(t)
                tr["x"].append(h[0])
                tr["y"].append(h[1])
            for i in list(live):
                if i not in seen:
                    tracks.append(live.pop(i))
            arena.append((r[P.I_P_X], r[P.I_P_Y]))
            # hits: blame the nearest hazard over this step and the next
            if t + 1 < len(raw) and raw[t + 1, P.I_P_HP] < r[P.I_P_HP]:
                n_hits += 1
                pb = raw[t + 1, P.PBOX0:P.PBOX0 + 4]
                best = None
                for u in (t, t + 1):
                    q = raw[u]
                    m = min(int(q[P.I_N_HAZ]), P.MAX_HAZ)
                    HH = q[P.HEADER:P.HEADER + m * P.HAZ_DIM].reshape(m, P.HAZ_DIM)
                    II = q[P.HAZ_ID0:P.HAZ_ID0 + m].astype(np.int64)
                    for h, i in zip(HH, II):
                        if round(h[4]) == P.HAZ_OWN_PARRY:
                            continue
                        dx = max(0.0, abs(pb[0] - h[0]) - (pb[2] + h[2]) / 2)
                        dy = max(0.0, abs(pb[1] - h[1]) - (pb[3] + h[3]) / 2)
                        g = float(np.hypot(dx, dy))
                        if best is None or g < best[0]:
                            best = (g, i, key_of(h))
                if best is None or best[0] > 40:
                    hits_by["(nothing within 40 px)"] += 1
                else:
                    hits_by[best[2]] += 1
                    if best[1] in live:
                        live[best[1]]["hits"] += 1
        tracks += live.values()

    arena = np.array(arena)
    print(f"{len(files)} recordings, {minutes:.1f} min live in stage label {a.stage}, {len(tracks)} hazard lives, "
          f"{n_hits} hits; player x {arena[:, 0].min():.0f}..{arena[:, 0].max():.0f}, y {arena[:, 1].min():.0f}.."
          f"{arena[:, 1].max():.0f}")
    groups = defaultdict(list)
    for tr in tracks:
        groups[tr["key"]].append(tr)
    order = sorted(groups, key=lambda k: -(hits_by[k] * 1000 + len(groups[k])))
    for k in order:
        g = groups[k]
        if len(g) < 5 and hits_by[k] == 0:
            continue
        life = np.array([len(tr["t"]) * DT for tr in g])
        x0 = np.array([tr["x"][0] for tr in g]); y0 = np.array([tr["y"][0] for tr in g])
        x1 = np.array([tr["x"][-1] for tr in g]); y1 = np.array([tr["y"][-1] for tr in g])
        vx, vy, acc, hop, aim = [], [], [], [], []
        for tr in g:
            if len(tr["t"]) >= 3:
                tt = np.array(tr["t"]) * DT
                vx.append(np.polyfit(tt, tr["x"], 1)[0])
                vy.append(np.polyfit(tt, tr["y"], 1)[0])
                if len(tt) >= 5:
                    acc.append(2 * np.polyfit(tt - tt[0], tr["y"], 2)[0])
                hop.append(np.max(tr["y"]) - np.min(tr["y"]))
                # does it head at where the player was when it appeared?
                d0 = np.array([tr["px"] - tr["x"][0], tr["py"] - tr["y"][0]])
                v = np.array([tr["x"][min(3, len(tr["x"]) - 1)] - tr["x"][0], tr["y"][min(3, len(tr["y"]) - 1)] - tr["y"][0]])
                if np.linalg.norm(d0) > 1 and np.linalg.norm(v) > 1:
                    aim.append(float(d0 @ v / np.linalg.norm(d0) / np.linalg.norm(v)))
        vx, vy = np.array(vx), np.array(vy)
        par = np.mean([tr["flag"] > 0 for tr in g])
        from_turret = []
        for tr in g:
            if tr["turrets"]:
                from_turret.append(min(abs(tr["x"][0] - tx) for _, tx in tr["turrets"]))
        print(f"\n== {k}: {len(g)} appeared ({len(g) / minutes:.1f}/min), caused {hits_by[k]} hits "
              f"({hits_by[k] / max(n_hits, 1):.0%}), {hits_by[k] / len(g):.2f} hits per object; parryable {par:.0%}")
        print(f"   lives {np.median(life):.1f} s (10-90%: {np.percentile(life, 10):.1f}-{np.percentile(life, 90):.1f})")
        print(f"   appears at x {np.percentile(x0, 10):.0f}..{np.median(x0):.0f}..{np.percentile(x0, 90):.0f}, "
              f"y {np.percentile(y0, 10):.0f}..{np.median(y0):.0f}..{np.percentile(y0, 90):.0f}; "
              f"ends at x {np.median(x1):.0f}, y {np.median(y1):.0f}")
        if len(vx):
            print(f"   speed px/s: |vx| median {np.median(np.abs(vx)):.0f} (moving right {np.mean(vx > 20):.0%}, "
                  f"left {np.mean(vx < -20):.0%}), vy median {np.median(vy):.0f} (up {np.mean(vy > 20):.0%}, "
                  f"down {np.mean(vy < -20):.0%}); vertical accel median {np.median(acc) if acc else float('nan'):.0f} "
                  f"px/s^2; height range median {np.median(hop):.0f} px")
            if aim:
                print(f"   first motion vs direction to the player at birth: cos median {np.median(aim):.2f} "
                      f"(1 = straight at the player)")
        if from_turret:
            print(f"   birth x within 60 px of an active turret: {np.mean(np.array(from_turret) < 60):.0%}")
    print("\nhits by source:", ", ".join(f"{k} {v}" for k, v in hits_by.most_common()))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ks = [k for k in order if len(groups[k]) >= 5][:6]
        fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
        rng = np.random.default_rng(0)
        for ax, k in zip(axs.flat, ks):
            g = groups[k]
            for j in rng.choice(len(g), size=min(40, len(g)), replace=False):
                tr = g[j]
                ax.plot(tr["x"], tr["y"], "-", lw=0.8, alpha=0.6, color="tab:red" if tr["hits"] else "tab:blue")
                ax.plot(tr["x"][0], tr["y"][0], "o", ms=3, color="k")
            ax.scatter(arena[::50, 0], arena[::50, 1], s=1, color="0.8", zorder=0)
            ax.set_title(f"{k}: {len(g)} seen, {hits_by[k]} hits")
        for ax in axs.flat:
            ax.set_xlim(-700, 700)
        fig.suptitle(f"stage label {a.stage}: sample hazard paths (dot = birth, red = hit the player; grey = player positions)")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)
        print("plot:", a.plot)


if __name__ == "__main__":
    main()
