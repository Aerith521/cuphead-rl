"""Why do the Regular-trained stage networks fall apart on Expert? Offline, on recorded training episodes, no game.

The same network is compared on both difficulties: the stage-1 / stage-2 final networks in their last Regular training
episodes, and in the first minutes of Expert training (runs *_exp_hp2try: 2 HP, rule shield stepping in on 20 % of
doomed steps exactly as in the Regular runs, and the policy still frozen by the critic warm-up, so these episodes are
the Regular network as it is). Optionally the Expert-trained network's last episodes too.

    replay   rebuilds every step's network input (env features + danger-map features + pit features, as MapWrapper
             builds them), the rule shield's safe movement sets and the hit labels; one cache per data set
    report   outcomes, what hit her, how crowded and how fast the attacks are, how tight the situations are (rule
             shield), how the policy acts, how far Expert inputs lie from anything seen on Regular, whether the
             learned danger map still sees hits coming, how much probability the policy puts on the safe movement
             sets, and which inputs the policy's decisions depend on (block shuffling)

    .venv-gpu/Scripts/python.exe scripts/generalization_analysis.py replay --name s1_regular --data data/salt_stage1_v2 --last 150 --stage 0
    .venv-gpu/Scripts/python.exe scripts/generalization_analysis.py report --out runs/generalization
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402

OUT = ROOT / "runs" / "generalization"
H = 9                     # steps ahead: the rule shield's horizon, 0.6 s
FPS_STEP = 15.0           # steps per second of game time


def move_index(a) -> int:
    """The recorded buttons' movement set in s2_shield.plan_parts order (horizontal*8 + down*4 + jump*2 + dash)."""
    return int(a[0]) * 8 + (4 if int(a[1]) == 2 else 0) + int(a[2]) * 2 + int(a[4])


# ---------------------------------------------------------------------------------------------------------- replay
def replay(a) -> None:
    from cuphead_rl.map_shield import load as load_map, pit_features
    from cuphead_rl.s2_shield import S2Shield
    files = sorted(glob.glob(os.path.join(a.data, "*.npz")), key=os.path.getmtime)
    files = files[-a.last:] if a.last else files
    base = load_map("runs/dmap_v1/danger_map.pt", "runs/motion_v1/motion.pt", horizon=6, tau=0.3, margin=0.15,
                    device=a.device)
    sh = S2Shield(horizon=H, margin=8.0, base=base, stages=(a.stage,))
    cols = {k: [] for k in ("ep", "t", "in_stage", "obs", "act", "raw", "safe", "own_doomed")}
    final_hp = []          # HP in each episode's last frame (not among the replayed steps): 0 = she died
    t0 = time.time()
    for e, f in enumerate(files):
        z = np.load(f)
        raw, obs, act = z["raw"].astype(np.float32), z["obs"].astype(np.float32), z["actions"].astype(np.int64)
        final_hp.append(float(raw[-1, P.I_P_HP]))
        T = len(act)
        sh.reset()
        prev = None
        for t in range(T):
            sh.observe_state(raw[t])
            x = np.concatenate([obs[t], sh.features(), pit_features(raw[t], prev)])
            prev = raw[t]
            st = int(raw[t, P.I_STAGE_ORD]) == a.stage
            safe = np.full(24, -1, np.int8)
            doomed = False
            if st and raw[t, P.I_P_VULNERABLE] > 0:
                s = sh.safe_moves()
                if s is not None:
                    safe = s.astype(np.int8)
                    doomed = bool(s.any() and not s[move_index(act[t])])
            if st:
                sh.decide(act[t], shield=False)
            else:
                sh.record(act[t])
            cols["ep"].append(e); cols["t"].append(t); cols["in_stage"].append(st); cols["obs"].append(x)
            cols["act"].append(act[t]); cols["raw"].append(raw[t]); cols["safe"].append(safe)
            cols["own_doomed"].append(doomed)
        if (e + 1) % 20 == 0:
            print(f"{a.name}: {e + 1}/{len(files)} episodes, {len(cols['t'])} steps, {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{a.name}.npz", stage=a.stage, files=np.array([os.path.basename(f) for f in files]),
                        final_hp=np.array(final_hp, np.float32),
                        **{k: np.asarray(v) for k, v in cols.items()})
    print(f"{a.name}: saved {len(cols['t'])} steps from {len(files)} episodes in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------- report
def blocks():
    """The network input's feature blocks (428 = 331 env + 36 plan risks + 56 risk grid + 5 pit)."""
    from cuphead_rl.map_shield import N_GRID, N_PIT_FEAT, N_PLANS
    hz0, hz1 = S.HAZ_START, S.hazard_stop(S.OBS_DIM)
    pb = S.PLAYER_FEATS
    out = {
        "player (position, state)": np.arange(0, pb),
        "boss position/velocity": np.arange(pb, pb + 6),
        "boss stage + attack + progress": np.arange(pb + 6, S.HAZ_START),
        "hazards (positions, sizes, velocities)": np.arange(hz0, hz1),
        "platforms/walls/targets": np.arange(hz1, S.OBS_DIM - len(S.ACTION_NVEC)),
        "previous buttons": np.arange(S.OBS_DIM - len(S.ACTION_NVEC), S.OBS_DIM),
        "danger map: 36 plan risks": np.arange(S.OBS_DIM, S.OBS_DIM + N_PLANS),
        "danger map: risk grid": np.arange(S.OBS_DIM + N_PLANS, S.OBS_DIM + N_PLANS + N_GRID),
        "pit": np.arange(S.OBS_DIM + N_PLANS + N_GRID, S.OBS_DIM + N_PLANS + N_GRID + N_PIT_FEAT),
    }
    return out


def load_cache(name, chalice=None):
    """A replay cache; chalice 1 / 0 keeps only the episodes played as Ms. Chalice / as Cuphead (the plugin's
    PlayerStatsManager.isChalice: a game whose save loads without the DLC charm plays as Cuphead, 3 HP, no double
    jump, no invincible roll)."""
    z = np.load(OUT / f"{name}.npz")
    d = {k: z[k] for k in z.files}
    if chalice is not None:
        ch = d["raw"][:, P.I_P_CHALICE] > 0.5
        keep_eps = [e for e in np.unique(d["ep"]) if (ch[d["ep"] == e].mean() > 0.5) == bool(chalice)]
        keep = np.isin(d["ep"], keep_eps)
        if "final_hp" in d:
            d["final_hp"] = d["final_hp"][np.isin(np.arange(len(d["final_hp"])), keep_eps)]
        for k in ("ep", "t", "in_stage", "obs", "act", "raw", "safe", "own_doomed"):
            d[k] = d[k][keep]
    ep, raw = d["ep"], d["raw"]
    hp = raw[:, P.I_P_HP]
    same_next = np.r_[ep[1:] == ep[:-1], False]
    drop = same_next & (np.r_[hp[1:], 0] < hp)            # a hit lands between t and t+1
    d["hit_at"] = drop
    # a hit within (t, t+H]
    within = np.zeros(len(ep), bool)
    for k in range(1, H + 1):
        sh = np.r_[drop[k - 1:], np.zeros(k - 1, bool)] if k > 1 else drop
        same = np.r_[ep[k:] == ep[:-k], np.zeros(k, bool)]
        within |= sh & same
    d["hit_soon"] = within
    return d


def classify_fn(stage):
    from cuphead_rl import s1_predict, s2_predict
    return s1_predict.classify if stage == 0 else s2_predict.classify


def hit_class(raw_prev, raw_now, stage):
    from cuphead_rl.s2_predict import box_gap
    classify = classify_fn(stage)
    pb = raw_now[P.PBOX0:P.PBOX0 + 4]
    best = (1e9, "none")
    for q in (raw_prev, raw_now):
        n = min(int(q[P.I_N_HAZ]), P.MAX_HAZ)
        for h in q[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM):
            if round(h[4]) == P.HAZ_OWN_PARRY:
                continue
            c = classify(h[4], h[2], h[3])
            if c == "boss":
                continue
            g = float(box_gap(h[0], h[1], h[2], h[3], *pb))
            if g < best[0]:
                best = (g, ("jumper" if c == "arc" else c) if g < 40 else "nothing near")
    return best[1]


def outcomes(d):
    st, ep, raw = d["in_stage"], d["ep"], d["raw"]
    eps = np.unique(ep)
    # a stage episode ends at the stage's end (still alive) or at her death (HP 0 in the last frame)
    cleared = d["final_hp"] > 0 if "final_hp" in d else [np.nan]
    n_steps = st.sum()
    minutes = n_steps / FPS_STEP / 60
    hits = (d["hit_at"] & st).sum()
    boss = raw[:, P.I_BOSS_HP] / np.maximum(raw[:, P.I_BOSS_HP_MAX], 1)
    same = np.r_[ep[1:] == ep[:-1], False]
    dealt = np.where(same & st, boss - np.r_[boss[1:], 0], 0).clip(0).sum()
    return dict(episodes=len(eps), clear=float(np.mean(cleared)), minutes=minutes,
                hits_per_min=hits / max(minutes, 1e-9), boss_pct_per_min=100 * dealt / max(minutes, 1e-9),
                stage_seconds=n_steps / FPS_STEP / len(eps))


def hit_sources(d):
    st, raw = d["in_stage"], d["raw"]
    minutes = st.sum() / FPS_STEP / 60
    c = Counter()
    for t in np.flatnonzero(d["hit_at"] & st):
        c[hit_class(raw[t], raw[t + 1], int(d["stage"]))] += 1
    return {k: v / minutes for k, v in c.most_common()}


def hazard_stats(d):
    """Per step in the stage: hazards on screen, per class; per class the median speed (px/s) from the env's
    hazard velocity features (only hazards that move)."""
    st = d["in_stage"]
    raw, obs = d["raw"][st], d["obs"][st]
    classify = classify_fn(int(d["stage"]))
    cnt, spd = Counter(), {}
    n_all = 0
    for r, o in zip(raw[::2], obs[::2]):
        n = min(int(r[P.I_N_HAZ]), P.MAX_HAZ)
        hz = r[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
        for h in hz:
            c = classify(h[4], h[2], h[3])
            if c in ("boss",) or round(h[4]) == P.HAZ_OWN_PARRY:
                continue
            cnt[c] += 1; n_all += 1
        # the env's hazard slots: vx, vy are the last two of the 11 features, in HAZ_VEL_SCALE px per step
        f = o[S.HAZ_START:S.hazard_stop(S.OBS_DIM)].reshape(P.MAX_HAZ, S.HAZ_FEATS)
        live = f[:, 8] > 0
        v = np.hypot(f[live, 9], f[live, 10]) * S.HAZ_VEL_SCALE * FPS_STEP
        spd.setdefault("all", []).extend(v[v > 30].tolist())
    steps = len(raw[::2])
    return dict(per_step=n_all / steps, per_class={k: v / steps for k, v in cnt.most_common()},
                speed_median=float(np.median(spd["all"])) if spd.get("all") else 0.0,
                speed_p90=float(np.percentile(spd["all"], 90)) if spd.get("all") else 0.0)


def tightness(d):
    s = d["safe"]
    known = (s[:, 0] >= 0) & d["in_stage"]
    ss = s[known].astype(np.float32)
    n_safe = ss.sum(1)
    return dict(steps=int(known.sum()), no_way_out=float(np.mean(n_safe == 0)), tight=float(np.mean(n_safe <= 3)),
                mean_safe_share=float(np.mean(n_safe / 24)),
                own_doomed=float(np.mean(d["own_doomed"][known])))


def behaviour(d):
    a, st = d["act"][d["in_stage"]], None
    return dict(dash=float(np.mean(a[:, 4] == 1)), jump=float(np.mean(a[:, 2] == 1)), ex=float(np.mean(a[:, 5] == 1)),
                down=float(np.mean(a[:, 1] == 2)), still=float(np.mean(a[:, 0] == 0)))


def novelty(ref, ref_ep, test, idx, rng, n_ref=20000, n_test=3000, device="cuda"):
    """Distance from each test state to its nearest reference state, features standardised by the reference.
    The reference's own baseline uses whole held-out episodes (a fifth of them), so neighbouring frames of one
    episode do not make it look closer than it is. Returned: median distances, and the share of test states
    farther than 95 % of the held-out reference states."""
    import torch
    x = ref[:, idx]
    mu, sd = x.mean(0), x.std(0) + 1e-3
    eps = np.unique(ref_ep)
    held_eps = rng.choice(eps, max(1, len(eps) // 5), replace=False)
    is_held = np.isin(ref_ep, held_eps)
    held = rng.permutation(np.flatnonzero(is_held))[:n_test]
    base = rng.permutation(np.flatnonzero(~is_held))[:n_ref]
    R = torch.tensor((x[base] - mu) / sd, device=device)

    def nn_dist(y):
        Y = torch.tensor((y - mu) / sd, device=device)
        out = []
        for i in range(0, len(Y), 1000):
            out.append(torch.cdist(Y[i:i + 1000], R).min(1).values.cpu().numpy())
        return np.concatenate(out)
    d_held = nn_dist(x[held])
    t = test[:, idx]
    d_test = nn_dist(t[rng.permutation(len(t))[:n_test]])
    p95 = np.percentile(d_held, 95)
    return dict(held_median=float(np.median(d_held)), test_median=float(np.median(d_test)),
                test_beyond_p95=float(np.mean(d_test > p95)))


def map_auc(d):
    """Does the learned danger map still see hits coming? AUC of its plan risks (mean and min over the 36 plans)
    for "hit within 0.6 s", on vulnerable in-stage steps."""
    from cuphead_rl.danger import auc
    from cuphead_rl.map_shield import N_PLANS
    m = d["in_stage"] & (d["raw"][:, P.I_P_VULNERABLE] > 0)
    risks = d["obs"][m][:, S.OBS_DIM:S.OBS_DIM + N_PLANS]
    y = d["hit_soon"][m]
    return dict(auc_mean=float(auc(y, risks.mean(1))), auc_min=float(auc(y, risks.min(1))), base_rate=float(y.mean()))


def policy_metrics(d, agent_path, rng, device="cuda", n=6000):
    import torch
    from cuphead_rl.ppo import load_agent
    agent = load_agent(Path(agent_path)).to(device)
    m = d["in_stage"]
    X = torch.tensor(d["obs"][m], device=device)
    A = torch.tensor(d["act"][m], device=device)
    safe = d["safe"][m]
    MOVE = (0, 1, 2, 4)            # horizontal, vertical, jump, dash: the heads the policy really chooses
    with torch.inference_mode():
        out = {}
        logits = agent.actor(X).split(agent.nvec, dim=-1)
        nll = sum(torch.nn.functional.cross_entropy(logits[i], A[:, i], reduction="none") for i in MOVE)
        ent = sum(torch.distributions.Categorical(logits=logits[i]).entropy() for i in MOVE)
        out["recorded_nll"] = float(nll.mean()); out["entropy"] = float(ent.mean())
        # probability mass on the safe movement sets, where the rule shield says some are safe and some not
        inf = (safe[:, 0] >= 0) & (safe.sum(1) > 0) & (safe.sum(1) < 24)
        if inf.any():
            p_safe = torch.exp(-agent.safe_set_nll(X[inf], torch.tensor(safe[inf], device=device, dtype=torch.float32)))
            out["p_safe_mean"] = float(p_safe.mean()); out["p_safe_below_0.5"] = float((p_safe < 0.5).float().mean())
            out["informative_steps"] = int(inf.sum())
        # block shuffling: replace one block with the same block from random other steps; KL on the movement heads
        sel = torch.tensor(rng.permutation(len(X))[:n], device=device)
        donor = torch.tensor(rng.permutation(len(X))[:n], device=device)
        x0 = X[sel]
        p0 = [torch.log_softmax(lg[sel], -1) for lg in logits]
        kl = {}
        for name, idx in blocks().items():
            x1 = x0.clone()
            ii = torch.tensor(idx, device=device)
            x1[:, ii] = X[donor][:, ii]
            l1 = agent.actor(x1).split(agent.nvec, dim=-1)
            k = 0.0
            for i in MOVE:
                q = torch.log_softmax(l1[i], -1)
                k = k + (p0[i].exp() * (p0[i] - q)).sum(-1)
            kl[name] = float(k.mean())
        out["shuffle_kl"] = kl
    return out


def report(a) -> None:
    rng = np.random.default_rng(0)
    sets = json.loads(Path(a.sets).read_text(encoding="utf-8") if a.sets.endswith(".json") else a.sets)
    res = {}
    caches = {}
    for name, spec in sets.items():
        caches[name] = load_cache(spec.get("source", name), spec.get("chalice"))
    for name, spec in sets.items():
        d = caches[name]
        r = dict(outcomes=outcomes(d), hit_sources=hit_sources(d), hazards=hazard_stats(d), tightness=tightness(d),
                 behaviour=behaviour(d), map=map_auc(d))
        for label, path in spec.get("policies", {}).items():
            r[f"policy {label}"] = policy_metrics(d, path, rng)
        ref = spec.get("novelty_ref")
        if ref:
            r["novelty"] = {}
            for bname, idx in list(blocks().items()) + [("all 428 inputs", np.arange(caches[ref]["obs"].shape[1]))]:
                c = caches[ref]
                r["novelty"][bname] = novelty(c["obs"][c["in_stage"]], c["ep"][c["in_stage"]],
                                              d["obs"][d["in_stage"]], idx, rng)
        res[name] = r
        print(f"{name}: done", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--name", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--last", type=int, default=0)
    r.add_argument("--stage", type=int, required=True, help="stage label: 0 first stage, 1 second")
    r.add_argument("--device", default="cuda")
    q = sub.add_parser("report")
    q.add_argument("--out", type=Path, default=OUT)
    q.add_argument("--sets", required=True, help='a .json file or JSON text: {set name: {"source": cache name (default: the set name), '
                                                  '"chalice": 1 or 0 (optional), "policies": {label: path}, "novelty_ref": set name}}')
    a = ap.parse_args()
    replay(a) if a.cmd == "replay" else report(a)


if __name__ == "__main__":
    main()
