"""Plays Saltbaker's stage 1 with a PPO policy, with and without a safety shield, and compares how often
the player is hit.

    uv run python scripts/eval_shield.py --policy runs/salt_ppo_v4/latest.pt --arms plain,mlp,map

Arms: plain (no shield), mlp (danger.Shield: the MLP danger model scores held actions), map
(map_shield.MapShield: the heatmap Transformer plus the motion model), plan (planner.Planner: 1 s ahead,
two-part plans, picks the movement every step; needs the 15-step heatmap and motion model). The policy may
be PPO or Dreamer (a Dreamer agent is told the buttons really pressed). Each episode starts at stage 1 with
--hp practice HP and ends when stage 1 is cleared or the player dies (--until end: the whole fight, with
how far it got and the boss HP dealt). Arms take turns episode by episode
so all meet the same game. In the plain arm every shield only watches (scores the pressed action), which
measures how well each one's risk comes before real hits.
Results: runs/<name>/episodes.csv and summary.json.
"""
import argparse
import csv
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
    ap.add_argument("--policy", type=Path, default=ROOT / "runs/salt_ppo_v4/latest.pt")
    ap.add_argument("--policy-s4", type=Path, default=None,
                    help="switch to this policy once the last stage begins (stage label 3; same inputs as --policy)")
    ap.add_argument("--policy-s2", type=Path, default=None,
                    help="play the second stage (stage label 1) with this policy, e.g. a stage-2 specialist")
    ap.add_argument("--policy-s3", type=Path, default=None,
                    help="play the third stage (stage label 2) with this policy, e.g. a stage-3 specialist")
    ap.add_argument("--chaser-s4", action="store_true",
                    help="fight the last stage with Chaser (plugin >= 0.3.13; older plugins keep Crackshot)")
    ap.add_argument("--arms", default="plain,mlp,map")
    ap.add_argument("--danger", type=Path, default=ROOT / "runs/danger_v1/danger.pt")
    ap.add_argument("--map", type=Path, default=ROOT / "runs/dmap_v1/danger_map.pt")
    ap.add_argument("--motion", type=Path, default=ROOT / "runs/motion_v1/motion.pt")
    ap.add_argument("--episodes", type=int, default=20, help="per arm")
    ap.add_argument("--hp", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.25, help="MLP shield: replace if risk is above this")
    ap.add_argument("--margin", type=float, default=0.1, help="MLP shield: ... and an alternative is this much safer")
    ap.add_argument("--map-tau", type=float, default=0.3)
    ap.add_argument("--map-margin", type=float, default=0.15)
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--device", default="cpu", help="where the heatmap runs (cpu or cuda)")
    ap.add_argument("--greedy", action="store_true", help="the policy's most likely action instead of sampling")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--realtime", action="store_true",
                    help="to watch it: draw the game in its window at normal speed (60 fps cap) with sound (implies --render)")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-map", type=Path, default=ROOT / "runs/dmap_v2/danger_map.pt")
    ap.add_argument("--plan-motion", type=Path, default=ROOT / "runs/motion_v2/motion.pt")
    ap.add_argument("--keep-margin", type=float, default=0.05,
                    help="planner: the policy moves as it wants if that is within this risk of the safest plan")
    ap.add_argument("--switch", type=int, default=4, help="planner: steps before a plan's second part")
    ap.add_argument("--until", choices=["stage1", "end"], default="stage1",
                    help="stage1: until the start stage is cleared (the 'stage 1' columns are the start stage)")
    ap.add_argument("--stage", type=int, default=0, help="start stage 0-3 (3 = the last one, no floor)")
    ap.add_argument("--landing-shield", choices=["off", "dash", "nodash"], default="off",
                    help="stage 4: landing_shield.LandingShield after the arm's shield (dash: a later air dash "
                         "also counts as a rescue; nodash: it does not)")
    ap.add_argument("--s2-horizon", type=int, default=9, help="s2 arm: steps the stage-2 shield looks ahead")
    ap.add_argument("--s2-margin", type=float, default=8.0, help="s2 arm: px from a hurt area that counts as a hit")
    ap.add_argument("--s2-stages", default="1",
                    help="s2 arm: stage labels the rule shield decides (1 = stage 2 only, as before; 0,1 adds "
                         "stage 1 with s1_predict, 2 stage 3 with s3_predict, 3 stage 4 with s4_rules); the map "
                         "shield decides the rest")
    ap.add_argument("--no-air-dash-stage", type=int, default=-1,
                    help="in this stage label (0-3) release the dash button while airborne (no air dashes; "
                         "ground dashes stay); -1 = off")
    ap.add_argument("--live", action="store_true",
                    help="start the moment --stage begins (stage 3: on the floor before it collapses; plugin >= 0.3.11)")
    args = ap.parse_args()
    args.render = args.render or args.realtime

    import torch
    torch.set_num_threads(1)
    from cuphead_rl.danger import Shield, auc
    from cuphead_rl.dreamer import load_policy
    from cuphead_rl.salt_env import CupheadSaltbakerEnv, button_rules_for

    arms = args.arms.split(",")
    shields = {}
    if "mlp" in arms:
        from cuphead_rl.danger import load
        shields["mlp"] = Shield(load(args.danger), horizon=args.horizon, tau=args.tau, margin=args.margin)
    if "map" in arms:
        from cuphead_rl.map_shield import load as load_map_shield
        shields["map"] = load_map_shield(args.map, args.motion, horizon=args.horizon, tau=args.map_tau,
                                         margin=args.map_margin, device=args.device)
    if "plan" in arms:
        from cuphead_rl.planner import load as load_planner
        shields["plan"] = load_planner(args.plan_map, args.plan_motion, switch=args.switch,
                                       keep_margin=args.keep_margin, device=args.device)
    if "s2" in arms:   # stage 2: s2_shield (the game's attack rules); other stages: the map shield as in "map"
        from cuphead_rl.map_shield import load as load_map_shield
        from cuphead_rl.s2_shield import load as load_s2
        shields["s2"] = load_s2(horizon=args.s2_horizon, margin=args.s2_margin,
                                stages=[int(s) for s in args.s2_stages.split(",")],
                                base=load_map_shield(args.map, args.motion, horizon=args.horizon, tau=args.map_tau,
                                                     margin=args.map_margin, device=args.device))
    policy = load_policy(args.policy)
    policy_s4 = load_policy(args.policy_s4) if args.policy_s4 else None
    policy_s2 = load_policy(args.policy_s2) if args.policy_s2 else None
    policy_s3 = load_policy(args.policy_s3) if args.policy_s3 else None
    # the inputs are built for the wider of the two; the other reads the leading columns (the input layout only
    # ever grows at the end: salt_env, danger features, pit features, landing map)
    dims = [d for d in (getattr(policy, "in_dim", None), getattr(policy_s4, "in_dim", None),
                        getattr(policy_s2, "in_dim", None), getattr(policy_s3, "in_dim", None)) if d is not None]
    tell = getattr(policy, "set_last_action", None)  # Dreamer: its model state follows the pressed buttons
    feat = None   # a round 6+ policy also reads the danger features (map_shield.N_FEAT), later ones the pit too
    from cuphead_rl.map_shield import N_FEAT, N_PIT_FEAT, pit_features
    from cuphead_rl.salt_env import OBS_DIM
    in_dim = max(dims) if dims else None
    from cuphead_rl.platforms import N_LAND_FEAT, landing_features
    with_land = in_dim == OBS_DIM + N_FEAT + N_PIT_FEAT + N_LAND_FEAT
    with_pit = in_dim == OBS_DIM + N_FEAT + N_PIT_FEAT or with_land
    if in_dim == OBS_DIM + N_FEAT or with_pit:
        from cuphead_rl.map_shield import load as load_map_shield
        feat = load_map_shield(args.map, args.motion, device=args.device)
    prev = [None]   # the last step's raw observation, for the platforms' motion

    def pin(o):
        if feat is None:
            return o
        parts = [o, feat.features()]
        if with_pit:
            parts.append(pit_features(env._raw, prev[0]))
        if with_land:
            parts.append(landing_features(env._raw, prev[0]))
        prev[0] = np.array(env._raw, copy=True)
        return np.concatenate(parts)
    env = CupheadSaltbakerEnv(port=args.port, render_game=args.render, hide_ui=not args.render,
                              stage_probs=tuple(int(i == args.stage) for i in range(4)), start_hp=args.hp,
                              live_starts=float(args.live), chaser_s4=args.chaser_s4,
                              **button_rules_for(args.policy))
    if args.realtime:   # configure() sets every flag again: keep the env's reset speed and the stage-4 weapon
        from cuphead_rl.salt_env import RESET_SPEED
        env.client.configure(render=True, mute=False, fps_cap=60, reset_speed=RESET_SPEED, chaser_s4=args.chaser_s4)
    rng = np.random.default_rng(args.seed)
    land_shield = None
    if args.landing_shield != "off":
        from cuphead_rl.landing_shield import LandingShield
        land_shield = LandingShield(dash_rescue=args.landing_shield == "dash")
    out = ROOT / "runs" / (args.name or f"shield_{time.strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1), encoding="utf-8")
    rows = []
    watch = {k: {"risk": [], "hit": []} for k in shields}   # plain arm: each shield's risk vs real hits
    H = args.horizon
    print(f"policy {args.policy}; arms {arms}; MLP shield: risk > {args.tau}, alternative safer by {args.margin}; "
          f"map shield: risk > {args.map_tau}, safer by {args.map_margin}; {args.episodes} episodes per arm from "
          f"stage 1 at {args.hp} HP", flush=True)
    t0 = time.perf_counter()
    try:
        for ep in range(len(arms) * args.episodes):
            arm = arms[ep % len(arms)]
            obs, _ = env.reset()
            policy.reset()
            if policy_s4 is not None:
                policy_s4.reset()
            if policy_s2 is not None:
                policy_s2.reset()
            if policy_s3 is not None:
                policy_s3.reset()
            for s in shields.values():
                s.reset()
            raw = env._raw
            if feat is not None:
                feat.reset()
                feat.observe_state(raw)
                prev[0] = None
            steps = hits = switched = parries = pit_hits = land_switched = 0
            raw_prev, last_a = None, None
            if land_shield is not None:
                land_shield.reset()
            total_steps = total_hits = 0
            max_stage, won = 0, False
            risks = {k: [] for k in shields}
            hps = [float(raw[P.I_P_HP])]
            hp_enter = {int(raw[P.I_STAGE_ORD]): float(raw[P.I_P_HP])}   # player HP on first seeing each boss stage
            cleared = died = False
            think = 0.0
            dash_starts = air_dash_blocked = 0
            while True:
                so = int(raw[P.I_STAGE_ORD])
                pol = (policy_s4 if policy_s4 is not None and so >= 3 else
                       policy_s2 if policy_s2 is not None and so == 1 else
                       policy_s3 if policy_s3 is not None and so == 2 else policy)
                x = pin(obs)
                d = getattr(pol, "in_dim", None)
                a = env.effective_action(pol.act(x[:d] if d else x, rng, args.greedy, raw=raw))
                c0 = time.perf_counter()
                if arm == "plain":
                    for k, s in shields.items():
                        risks[k].append(s.observe(obs, a, raw=raw))
                else:
                    a, r, sw = shields[arm](obs, a, raw=raw)
                    switched += int(sw)
                    if sw and tell is not None:
                        tell(a)
                if land_shield is not None:
                    a2 = land_shield.decide(raw, raw_prev, a, last_a)
                    if a2 is not None:
                        a = a2
                        land_switched += 1
                if so == args.no_air_dash_stage and raw[P.I_P_GROUNDED] <= 0 and a[4]:
                    a = np.array(a, copy=True)
                    a[4] = 0
                    air_dash_blocked += 1
                think += time.perf_counter() - c0
                raw_prev, last_a = np.array(raw, copy=True), np.array(a, copy=True)
                hp0, live_step, st0 = float(raw[P.I_P_HP]), raw[P.I_GLOBAL_SPEED] > 0, int(raw[P.I_STAGE_ORD])
                if feat is not None:
                    feat.record(a)
                obs, _, term, trunc, info = env.step(a)
                raw = env._raw
                if feat is not None:
                    feat.observe_state(raw)
                parries += int(info.get("parries", 0))
                hps.append(float(raw[P.I_P_HP]))
                if live_step:
                    total_steps += 1
                    total_hits += int(hp0 > raw[P.I_P_HP])
                    if st0 == args.stage:
                        steps += 1
                        hits += int(hp0 > raw[P.I_P_HP])
                        dash_starts += int(raw[P.I_P_DASHING] > 0 and raw_prev[P.I_P_DASHING] <= 0)
                    if hp0 > raw[P.I_P_HP] and st0 == 3:   # a pit fall: feet at the pit line (map_shield.PIT_LINE)
                        feet = raw[P.I_P_FEET_Y] if len(raw) >= P.OBS_LEN and raw[P.I_PIT_ON] > 0 else raw[P.I_P_Y] - 57
                        pit_hits += int(feet < -440)
                max_stage = max(max_stage, int(raw[P.I_STAGE_ORD]))
                hp_enter.setdefault(int(raw[P.I_STAGE_ORD]), float(raw[P.I_P_HP]))
                if int(raw[P.I_STAGE_ORD]) > args.stage:
                    cleared = True
                    if args.until == "stage1":
                        break
                if term or trunc:
                    died = bool(raw[P.I_P_HP] <= 0 or raw[P.I_DEAD] > 0)
                    won = bool(info.get("won", False))
                    break
            n = len(hps) - 1
            if arm == "plain":
                hp = np.asarray(hps)
                low = np.array([hp[t + 1:t + 1 + H].min() for t in range(n)])
                for k in shields:
                    watch[k]["risk"] += risks[k]
                    watch[k]["hit"] += list(low < hp[:n])
            minutes = steps * 4 / 3600
            rows.append({"episode": ep, "arm": arm, "stage1_minutes": round(minutes, 3), "hits": hits,
                         "hits_per_min": round(hits / max(minutes, 1e-9), 2), "cleared": cleared, "died": died,
                         "switched_share": round(switched / max(n, 1), 3), "parries": parries,
                         "shield_ms_per_step": round(1000 * think / max(n, 1), 2),
                         "reached": max_stage + 1, "boss_dealt": round(1 - float(raw[P.I_BOSS_HP]) / max(float(raw[P.I_BOSS_HP_MAX]), 1), 3),
                         "won": won, "minutes": round(total_steps * 4 / 3600, 3), "hits_total": total_hits,
                         "pit_hits": pit_hits, "landing_switched": land_switched,
                         "dashes_per_min": round(dash_starts / max(minutes, 1e-9), 1), "air_dash_blocked": air_dash_blocked,
                         **{f"hp_enter_s{k + 1}": hp_enter.get(k, "") for k in (1, 2, 3)},
                         # the game's own scoring counters at the end (Level.ScoringData; grades: hits / final HP,
                         # parries, super meter used = cards spent on EX moves and supers, time)
                         "final_hp": int(raw[P.I_P_HP]), "game_parries": int(raw[P.I_N_PARRIES]),
                         "super_used": int(raw[P.I_SUPER_USED])})
            print(f"ep {ep + 1:3d} [{arm:5s}] {minutes * 60:5.0f}s in stage 1, {hits:2d} hits ({rows[-1]['hits_per_min']:5.1f}/min), "
                  f"reached stage {max_stage + 1}, boss dealt {rows[-1]['boss_dealt']:.0%}, "
                  f"{'cleared' if cleared else 'died' if died else 'ended'}, shield used {rows[-1]['switched_share']:.0%}, "
                  f"{parries} parries, {pit_hits} pit falls, {'WON' if won else 'lost'}, "
                  f"{rows[-1]['dashes_per_min']:.0f} dashes/min, {air_dash_blocked} air dashes blocked, "
                  + (f"landing shield {land_switched}x, " if land_shield is not None else "") +
                  f"{rows[-1]['shield_ms_per_step']:.1f} ms/step | {time.perf_counter() - t0:.0f}s", flush=True)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        env.close()
    if not rows:
        return
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        m = float(sum(r["stage1_minutes"] for r in rs))
        h = int(sum(r["hits"] for r in rs))
        per = np.array([r["hits"] / max(r["stage1_minutes"], 1e-9) for r in rs])
        summary[arm] = {"episodes": len(rs), "stage1_minutes": round(m, 1), "hits": h, "hits_per_min": round(h / max(m, 1e-9), 2),
                        "hits_per_min_se": round(float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else 0.0, 2),
                        "stage1_clear_rate": round(float(np.mean([r["cleared"] for r in rs])), 3),
                        "stage1_seconds_mean": round(60 * m / len(rs), 1),
                        "shield_used": round(float(np.mean([r["switched_share"] for r in rs])), 3),
                        "parries_per_episode": round(float(np.mean([r["parries"] for r in rs])), 2),
                        "dashes_per_min": round(float(np.mean([r["dashes_per_min"] for r in rs])), 1),
                        "shield_ms_per_step": round(float(np.mean([r["shield_ms_per_step"] for r in rs])), 2),
                        "boss_dealt": round(float(np.mean([r["boss_dealt"] for r in rs])), 3),
                        "reach": {k: round(float(np.mean([r["reached"] >= k for r in rs])), 3) for k in (2, 3, 4)},
                        "wins": int(sum(r["won"] for r in rs)),
                        "pit_hits_per_min": round(sum(r["pit_hits"] for r in rs) / max(sum(r["minutes"] for r in rs), 1e-9), 2),
                        "hits_per_min_all": round(sum(r["hits_total"] for r in rs) / max(sum(r["minutes"] for r in rs), 1e-9), 2)}
    for k, wv in watch.items():
        y, p = np.asarray(wv["hit"]), np.asarray(wv["risk"])
        if len(y) and y.any() and not y.all():
            summary[f"watch_{k}"] = {"auc": round(auc(y, p), 3), "hit_within_h": round(float(y.mean()), 3),
                                     "mean_risk": round(float(p.mean()), 3)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n=== summary")
    for arm in arms:
        s = summary.get(arm)
        if s:
            print(f"{arm:5s}: {s['episodes']} episodes, {s['hits']} hits in {s['stage1_minutes']} min = {s['hits_per_min']}/min "
                  f"(+- {s['hits_per_min_se']}), stage 1 cleared {s['stage1_clear_rate']:.0%} in {s['stage1_seconds_mean']:.0f}s, "
                  f"shield used {s['shield_used']:.0%}, {s['parries_per_episode']} parries/episode, {s['dashes_per_min']} dashes/min, "
                  f"boss dealt {s['boss_dealt']:.0%}, {s['shield_ms_per_step']} ms/step")
            if args.until == "end":
                print(f"       whole fight: boss dealt {s['boss_dealt']:.0%}, reached stage 2/3/4 {s['reach'][2]:.0%}/"
                      f"{s['reach'][3]:.0%}/{s['reach'][4]:.0%}, wins {s['wins']}, {s['hits_per_min_all']} hits/min overall")
    for k in shields:
        s = summary.get(f"watch_{k}")
        if s:
            print(f"watching the plain arm, {k} risk before hits within {H} steps: AUC {s['auc']} "
                  f"({s['hit_within_h']:.0%} of steps before a hit, mean risk {s['mean_risk']:.2f})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
