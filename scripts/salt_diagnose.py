"""Where does a Saltbaker policy fail? Reads saved episodes (data/<name>/*.npz) and splits each start stage
into survival (seconds alive, hits per minute), output (boss HP per second alive) and button habits,
then attributes every HP loss to the boss attack running at the time and the nearest hazard.

    uv run python scripts/salt_diagnose.py data/salt_ppo_v2
    uv run python scripts/salt_diagnose.py data/salt_ppo_v1 --last 800
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.dataset import load_episode
from cuphead_rl.salt_env import STAGE_START

ATTACKS = ["idle", "strawberries", "sugarcubes", "dough", "limes"]
KINDS = {P.HAZ_ENEMY: "body/enemy", P.HAZ_PROJECTILE: "projectile", P.HAZ_PARRY: "pink (parry)"}
BITS = [("shoot", P.A_SHOOT), ("lock", P.A_LOCK), ("dash", P.A_DASH), ("jump", P.A_JUMP), ("down", P.A_DOWN),
        ("up", P.A_UP), ("super/EX", P.A_SUPER)]


def nearest_hazard(o: np.ndarray) -> tuple[str, float]:
    n = min(int(o[P.I_N_HAZ]), P.MAX_HAZ)
    if n == 0:
        return "none", float("inf")
    h = o[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    px, py = o[P.I_P_X], o[P.I_P_Y]
    # distance from the player to each hazard's box (0 inside it)
    dx = np.maximum(np.abs(h[:, 0] - px) - h[:, 2] / 2, 0)
    dy = np.maximum(np.abs(h[:, 1] - py) - h[:, 3] / 2, 0)
    d = np.hypot(dx, dy)
    i = int(np.argmin(d))
    return KINDS.get(int(h[i, 4]), f"kind {int(h[i, 4])}"), float(d[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+", type=Path)
    ap.add_argument("--last", type=int, default=0, help="only the newest N episodes of each folder")
    args = ap.parse_args()

    files = []
    for d in args.data:
        fs = sorted(d.glob("*.npz"))
        files += fs[-args.last:] if args.last else fs
    per = {k: [] for k in range(4)}
    hit_attack = {k: Counter() for k in range(4)}
    time_attack = {k: Counter() for k in range(4)}
    hit_kind = {k: Counter() for k in range(4)}
    hit_state = {k: Counter() for k in range(4)}
    for f in files:
        ep = load_episode(f)
        raw, masks = ep["raw"], ep["masks"]
        if len(masks) < 2:
            continue
        fs = ep["frame_skip"]
        k = int(raw[0, P.I_STAGE_ORD])
        if not 0 <= k < 4:
            continue
        total = max(float(raw[0, P.I_BOSS_HP_MAX]), 1.0)
        stage = raw[:, P.I_STAGE_ORD].astype(int)
        in_k = stage[:-1] == k                      # steps spent in the start stage
        secs_k = in_k.sum() * fs / 60
        hp = raw[:, P.I_BOSS_HP] / total
        lo = STAGE_START[k + 1]
        dmg = (STAGE_START[k] - max(hp[in_k.nonzero()[0].max() + 1] if in_k.any() else hp[0], lo)) * total
        php = raw[:, P.I_P_HP]
        hits = np.maximum(php[:-1] - php[1:], 0)
        parr = np.maximum(raw[1:, P.I_N_PARRIES] - raw[:-1, P.I_N_PARRIES], 0)  # 0 before plugin 0.3.3
        used = np.maximum(raw[1:, P.I_SUPER_USED] - raw[:-1, P.I_SUPER_USED], 0)
        n_haz = np.minimum(raw[:-1, P.I_N_HAZ], P.MAX_HAZ).astype(int)
        own_ex = np.array([(raw[t, P.HEADER + 4:P.HEADER + n * P.HAZ_DIM:P.HAZ_DIM] == P.HAZ_OWN_PARRY).any()
                           for t, n in enumerate(n_haz)])
        row = {"secs": secs_k, "dmg": max(dmg, 0.0), "hits": float(hits[in_k].sum()),
               "parries": float(parr[in_k].sum()), "meter_used": float(used[in_k].sum()),
               "ex_on_screen": float(own_ex[in_k].mean()) if in_k.any() else 0.0,
               "start_hp": float(php[0]), "cleared": bool(stage.max() > k or ep["won"]),
               "died": bool(raw[-1, P.I_DEAD] > 0)}
        for name, bit in BITS:
            row[name] = float(((masks & bit) > 0)[in_k].mean()) if in_k.any() else 0.0
        row["airborne"] = float((raw[:-1, P.I_P_GROUNDED] == 0)[in_k].mean()) if in_k.any() else 0.0
        per[k].append(row)
        for t in np.nonzero(in_k)[0]:
            if k == 0:
                time_attack[k][ATTACKS[int(raw[t, P.I_BOSS_STATE]) % 5]] += 1
            if hits[t] > 0:
                o = raw[t]
                if k == 0:
                    hit_attack[k][ATTACKS[int(o[P.I_BOSS_STATE]) % 5]] += hits[t]
                kind, dist = nearest_hazard(o)
                hit_kind[k][kind if dist < 150 else "nothing within 150 px"] += hits[t]
                s = ("dashing" if o[P.I_P_DASHING] else "rolling" if o[P.I_P_ROLLING]
                     else "ground" if o[P.I_P_GROUNDED] else "air")
                hit_state[k][s] += hits[t]

    span = (STAGE_START[:-1] - STAGE_START[1:]) * 1500
    print(f"{len(files)} episodes from {', '.join(str(d) for d in args.data)}")
    for k in range(4):
        rows = per[k]
        if not rows:
            continue
        a = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        alive, dmg, hits = a["secs"].mean(), a["dmg"].mean(), a["hits"].mean()
        dps = a["dmg"].sum() / max(a["secs"].sum(), 1e-6)
        hpm = a["hits"].sum() / max(a["secs"].sum() / 60, 1e-6)
        need = span[k] / max(dps, 1e-6)
        print(f"\n== start stage {k + 1}: {len(rows)} episodes, start HP {a['start_hp'].mean():.1f}, "
              f"cleared {a['cleared'].mean():.0%}, died {a['died'].mean():.0%}")
        print(f"   alive in stage {alive:5.1f} s | boss HP dealt {dmg:5.0f} of {span[k]:.0f} | "
              f"{dps:4.1f} HP/s -> clearing needs {need:4.0f} s alive")
        print(f"   hits {hits:4.1f} per episode = {hpm:4.1f} per minute -> {a['start_hp'].mean():.0f} HP lasts "
              f"{60 * a['start_hp'].mean() / max(hpm, 1e-6):4.0f} s; clearing at this hit rate needs "
              f"{need * hpm / 60:4.1f} HP")
        mins = max(a["secs"].sum() / 60, 1e-6)
        print(f"   parries {a['parries'].sum() / mins:4.1f} per minute | super meter used {a['meter_used'].sum() / mins:5.1f}"
              f" per minute | own parryable EX shot on screen {a['ex_on_screen'].mean():.0%} of the time")
        print("   buttons held: " + "  ".join(f"{n} {a[n].mean():.0%}" for n, _ in BITS)
              + f"  | in the air {a['airborne'].mean():.0%}")
        tot = sum(hit_kind[k].values()) or 1
        print("   hits by nearest hazard: " + ", ".join(f"{n} {c / tot:.0%}" for n, c in hit_kind[k].most_common()))
        print("   hits by player state:   " + ", ".join(f"{n} {c / tot:.0%}" for n, c in hit_state[k].most_common()))
        if k == 0 and hit_attack[0]:
            ts = sum(time_attack[0].values())
            print("   stage-1 attacks (share of time -> hits per minute during it):")
            for name in ATTACKS:
                tt = time_attack[0][name]
                if tt:
                    rate = hit_attack[0][name] / (tt * 4 / 60 / 60)
                    print(f"     {name:12s} {tt / ts:5.0%} of time -> {rate:5.1f} hits/min")


if __name__ == "__main__":
    main()
