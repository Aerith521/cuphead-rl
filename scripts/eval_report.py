"""Compare policies on recorded real fights (from collect_data.py, record_demos.py or training).

    uv run python scripts/eval_report.py data/eval_dreamer_v1 data/eval_dreamer_v2b demos

One row per policy (episodes are grouped by the policy that played them): boss HP dealt, best
fight, fight length, damage rate, time to the first hit, how far it got, return, wins.
Saltbaker fights get their own table, one row per policy, start stage and HP setting: the real fight is
"stage 0, hp game" (reached = the furthest stage seen, 1-4).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.dataset import episode_files, load_episode


def policy_name(ep: dict) -> str:
    if ep["source"] == "human":
        return "human"
    pol = ep["meta"].get("policy")
    if pol:
        if pol == "random":
            return "random"
        pol = Path(pol)
        return pol.parent.name if pol.stem in ("agent", "bc") else f"{pol.parent.name}/{pol.stem}"
    return ep["meta"].get("run", ep["source"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    groups: dict[str, list] = {}
    salt: dict[str, list] = {}
    for f in episode_files(*args.dirs):
        ep = load_episode(f)
        r, T, fs = ep["raw"], len(ep["actions"]), ep["frame_skip"]
        if r.shape[1] >= P.OBS_LEN_V03 and int(r[0, P.I_SCENE]) == P.SCENE_SALTBAKER:
            start = int(r[0, P.I_STAGE_ORD])
            hp0 = int(r[0, P.I_P_HP])
            key = f"{policy_name(ep)} | stage {start + 1} | hp {hp0}"
            total = float(r[0, P.I_BOSS_HP_MAX])
            hits = np.flatnonzero(np.diff(r[:, P.I_P_HP]) < 0)
            salt.setdefault(key, []).append({
                "dealt": (float(r[0, P.I_BOSS_HP]) - max(float(r[-1, P.I_BOSS_HP]), 0.0)) / total,
                "secs": T * fs / 60, "hits": len(hits), "reached": int(r[:, P.I_STAGE_ORD].max()) + 1,
                "start": start + 1, "won": bool(ep["won"]), "ret": float(ep["rewards"].sum()),
            })
            continue
        dealt = 1 - max(float(r[-1, P.I_BOSS_HP]), 0.0) / float(r[0, P.I_BOSS_HP_MAX])
        hits = np.flatnonzero(np.diff(r[:, P.I_P_HP]) < 0)
        secs = T * fs / 60
        groups.setdefault(policy_name(ep), []).append({
            "dealt": dealt, "secs": secs, "first_hit": (hits[0] + 1) * fs / 60 if len(hits) else secs,
            "hits": len(hits), "phase": int(r[:, P.I_BOSS_PHASE].max()), "ret": float(ep["rewards"].sum()),
            "won": ep["won"], "hp_max": float(r[0, P.I_BOSS_HP_MAX]),
        })
    if salt:
        print(f"{'Saltbaker: policy | start stage | player HP':44s} {'fights':>6s} {'HP dealt':>9s} {'best':>5s} "
              f"{'length':>7s} {'hits':>5s} {'reach 2':>8s} {'reach 3':>8s} {'reach 4':>8s} {'return':>7s} {'wins':>5s}")
        for name, rows in sorted(salt.items()):
            g = lambda k: np.array([x[k] for x in rows], float)  # noqa: E731
            reach = lambda n: f"{(g('reached') >= n).mean():8.0%}" if rows[0]["start"] < n else f"{'-':>8s}"  # noqa: E731
            print(f"{name:44s} {len(rows):6d} {g('dealt').mean():9.1%} {g('dealt').max():5.0%} {g('secs').mean():6.0f}s "
                  f"{g('hits').mean():5.1f} {reach(2)} {reach(3)} {reach(4)} {g('ret').mean():7.2f} {int(g('won').sum()):5d}")
        if not groups:
            return
        print()
    print(f"{'policy':26s} {'fights':>6s} {'HP dealt':>9s} {'best':>5s} {'length':>7s} {'dmg/10s':>8s} "
          f"{'1st hit':>8s} {'hits':>5s} {'phase 1+':>9s} {'phase 2':>8s} {'return':>7s} {'wins':>5s}")
    for name, rows in groups.items():
        g = lambda k: np.array([x[k] for x in rows], float)  # noqa: E731
        diff = {x["hp_max"] for x in rows}
        note = "" if diff == {1200.0} else f"  (boss HP max {sorted(diff)})"
        print(f"{name:26s} {len(rows):6d} {g('dealt').mean():9.1%} {g('dealt').max():5.0%} {g('secs').mean():6.0f}s "
              f"{(g('dealt') / g('secs') * 10).mean():8.1%} {g('first_hit').mean():7.1f}s {g('hits').mean():5.1f} "
              f"{(g('phase') >= 1).mean():9.0%} {(g('phase') >= 2).mean():8.0%} {g('ret').mean():7.2f} "
              f"{int(g('won').sum()):5d}{note}")


if __name__ == "__main__":
    main()
