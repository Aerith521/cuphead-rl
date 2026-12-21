"""Offline test of the world-model pipeline on Saltbaker-shaped data (no game, no recorded data).

    uv run python tests/test_salt_wm.py

Checks that the Saltbaker feature layout points at the right features (through the real env code),
that model learning reads the actions the game really got (button rules), and that the world model,
its evaluation and Dreamer with fixed action heads run end to end on 299-feature episodes.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_salt_env import TOTAL, FakeClient  # noqa: E402

from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl.salt_env import SX as S_X  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402
from cuphead_rl.dataset import prepare  # noqa: E402
from cuphead_rl.dreamer import ACConfig, ActorCritic, DreamerPolicy  # noqa: E402
from cuphead_rl.layouts import GOOPY, SALTBAKER, SALTBAKER_ENV2, for_obs_dim  # noqa: E402
from cuphead_rl.salt_env import OBS_DIM, STAGE_START, CupheadSaltbakerEnv, action_to_mask  # noqa: E402
from cuphead_rl.wm_eval import evaluate, report  # noqa: E402
from cuphead_rl.world_model import SequenceData, WMConfig, WorldModel  # noqa: E402


class SpeedClient(FakeClient):
    def _obs(self, *a, **k):
        o = super()._obs(*a, **k)
        o[P.I_GLOBAL_SPEED] = 0.5
        return o


def main():
    lay = for_obs_dim(OBS_DIM)
    assert lay is SALTBAKER_ENV2 and for_obs_dim(299) is SALTBAKER and for_obs_dim(GOOPY.obs_dim) is GOOPY

    # the layout's indices are where the env really puts HP, stage and speed
    c = SpeedClient()
    env = CupheadSaltbakerEnv(client=c, stage_probs=(0, 0, 1, 0), start_hp=8)
    obs, _ = env.reset(seed=0)
    assert abs(obs[lay.boss_hp] - (TOTAL * STAGE_START[2] - 1) / TOTAL) < 1e-6, obs[lay.boss_hp]
    stage_feats = [k for k in lay.key_features if obs[k] == 1.0 and k not in (lay.player_hp, lay.boss_hp)]
    assert len(stage_feats) >= 1 and obs[lay.speed] == 0.5, (stage_feats, obs[lay.speed])
    assert abs(obs[lay.player_hp] * lay.player_hp_scale - 8) < 1e-6
    stage_oh = obs[lay.boss.start + 6:lay.boss.start + 10]
    assert stage_oh.tolist() == [0, 0, 1, 0], stage_oh

    # synthetic episodes: the policy "picked" no shoot and lock, the button rules sent shoot and no lock
    rng = np.random.default_rng(0)
    eps = []
    for e in range(12):
        T = 80
        act = rng.integers(np.array(lay.nvec), size=(T, len(lay.nvec)))
        act[:, 3], act[:, 6] = 0, 1
        eff = act.copy()
        eff[:, 3], eff[:, 6] = 1, 0
        masks = np.array([action_to_mask(a) for a in eff], dtype=np.int32)
        ob = rng.normal(0, 0.3, size=(T + 1, OBS_DIM)).astype(np.float32)
        ob[:, lay.boss_hp] = np.linspace(0.6, 0.5, T + 1)
        rew = rng.normal(0, 0.2, size=T).astype(np.float32)
        rew[rng.integers(0, T, 4)] = -3.0  # hits
        eps.append({"obs": ob, "actions": act.astype(np.int8), "masks": masks, "rewards": rew,
                    "terminated": e % 2 == 0, "truncated": False, "won": False})
    ready = [prepare(ep) for ep in eps]
    assert (ready[0]["actions"][:, 3] == 1).all() and (ready[0]["actions"][:, 6] == 0).all()
    assert np.array_equal(ready[0]["actions"][:, :3], eps[0]["actions"][:, :3])

    # world model: a few steps, then the open-loop evaluation with the Saltbaker layout
    torch.manual_seed(0)
    data = SequenceData(ready[:10])
    val = SequenceData(ready[10:])
    cfg = WMConfig(deter=64, stoch=8, classes=8, hidden=64, key_features=list(lay.key_features))
    wm = WorldModel(OBS_DIM, lay.nvec, cfg)
    opt = torch.optim.Adam(wm.parameters(), lr=1e-3)
    first = None
    for _ in range(15):
        loss, m = wm.loss(data.sample(8, 32))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else m["loss"]
    assert m["loss"] < first, (first, m["loss"])
    ev = evaluate(wm, val, context=16, horizon=30, count=16)
    assert "boss_hp_err@15" in ev and np.isfinite(ev["mse_hazards@15"]), ev
    report(ev)

    # Dreamer with shoot and lock fixed: imagination and the real-game policy both send the rule
    ac = ActorCritic(wm, ACConfig(hidden=64, horizon=5, fixed=[[3, 1], [6, 0]]))
    b = data.sample(4, 16)
    with torch.no_grad():
        h, z, *_ = wm.observe(b["obs"], b["act"], b["first"])
    out = ac.update(wm, h.reshape(-1, h.shape[-1]), z.reshape(-1, z.shape[-1]), b["cont"].reshape(-1))
    assert np.isfinite(out["actor_loss"]) and np.isfinite(out["critic_loss"]), out
    _, acts, _, _ = ac.imagine(wm, h[:, -1], z[:, -1])
    assert (acts[..., 3] == 1).all() and (acts[..., 6] == 0).all()
    pol = DreamerPolicy(wm, ac.actor)
    a = np.array([pol.act(o, rng) for o in ready[0]["obs"][:20]])
    assert (a[:, 3] == 1).all() and (a[:, 6] == 0).all()
    # fixed heads add no entropy: 5 free heads of sizes 3, 3, 2, 2, 2 at most
    _, ent = ac.actor.log_prob_entropy(torch.cat([h, z], -1)[:, -1], acts[0])
    assert (ent <= np.log(3) * 2 + np.log(2) * 3 + 1e-4).all(), ent.max()
    print(f"ok: Saltbaker layout (boss HP at {lay.boss_hp}, speed at {lay.speed}, key {list(lay.key_features)}), "
          f"world model loss {first:.2f} -> {m['loss']:.2f}, Dreamer with fixed shoot/lock")
    hazard_encodings()
    hazard_velocities()
    ego_encoding()
    hit_head()


def raw_with(hazards) -> np.ndarray:
    """A raw plugin observation holding these (x, y, w, h, type, parryable) hazards."""
    r = np.zeros(P.OBS_LEN, np.float32)
    r[P.I_N_HAZ] = len(hazards)
    for k, h in enumerate(hazards):
        r[P.HEADER + k * P.HAZ_DIM:P.HEADER + (k + 1) * P.HAZ_DIM] = h
    return r


def hazard_encodings():
    from cuphead_rl import hazard_repr as H
    from cuphead_rl.layouts import SALTBAKER_GRID, SALTBAKER_TRACK

    # tracked slots: two bullets fly past each other; the plugin lists them nearest-first (the player is at
    # x = 0), so their order flips, but each keeps its slot, with its velocity
    tr = H.HazardTracker()
    slot_x = []
    for t in range(12):
        a = (100 + 30 * t, 0, 20, 20, 2, 0)    # A flies right
        b = (400 - 30 * t, 10, 20, 20, 2, 0)   # B flies left
        hs = sorted([a, b], key=lambda h: abs(h[0]))
        f = tr.update(raw_with(hs)).reshape(P.MAX_HAZ, H.TRACK_FEATS)
        slot_x.append((f[0, 0] * S_X, f[1, 0] * S_X))
        if t > 0:
            assert abs(f[0, 4] * H.V_SCALE - 30) < 1e-3 and abs(f[1, 4] * H.V_SCALE + 30) < 1e-3, f[:2, 4:6]
    assert all(abs(x0 - (100 + 30 * t)) < 1e-3 and abs(x1 - (400 - 30 * t)) < 1e-3
               for t, (x0, x1) in enumerate(slot_x)), slot_x
    # A disappears: B keeps slot 1; a new enemy body takes the free slot 0 with no velocity; a body does
    # not take over a bullet's slot even if it is where the bullet was expected
    f = tr.update(raw_with([(400 - 30 * 12, 10, 20, 20, 2, 0)])).reshape(P.MAX_HAZ, H.TRACK_FEATS)
    assert f[0, 9] == 0 and f[1, 9] == 1
    f = tr.update(raw_with([(400 - 30 * 13, 10, 20, 20, 1, 0)])).reshape(P.MAX_HAZ, H.TRACK_FEATS)
    assert f[0, 9] == 1 and f[0, 6] == 1 and f[0, 4] == 0 and f[1, 9] == 0, f[:2]

    # grid: a body filling one cell, a parryable bullet covering half of another
    cx, cy = H.GRID_X0 + 3.5 * H.CELL, H.GRID_Y0 + 5.5 * H.CELL
    g = H.grid_features(raw_with([(cx, cy, H.CELL, H.CELL, 1, 0),
                                  (cx + 2 * H.CELL, cy, H.CELL / 2, H.CELL, 2, 1)]))[0]
    g = g.reshape(H.GRID_CH, H.NX, H.NY)
    assert g[0, 3, 5] == 1.0 and g[0].sum() == 1.0
    assert abs(g[1, 5, 5] - 0.5) < 1e-6 and abs(g[2, 5, 5] - 0.5) < 1e-6 and abs(g[1].sum() - 0.5) < 1e-6

    # whole episodes: shapes, layouts, and live conversion = offline conversion
    rng = np.random.default_rng(1)
    T = 30
    raws = np.stack([raw_with([(rng.uniform(-600, 600), rng.uniform(-300, 300), 40, 40, rng.integers(1, 5), 0)
                               for _ in range(rng.integers(0, 6))]) for _ in range(T)])
    obs = rng.normal(size=(T, OBS_DIM)).astype(np.float32)
    for mode, lay in (("track", SALTBAKER_TRACK), ("grid", SALTBAKER_GRID)):
        conv = H.convert_episode(obs, raws, mode)
        assert conv.shape == (T, lay.obs_dim), conv.shape
        assert np.array_equal(conv[:, :H.HAZ_START], obs[:, :H.HAZ_START])
        assert np.array_equal(conv[:, lay.hazards.stop:], obs[:, S.hazard_stop(OBS_DIM):])
        live = H.LiveConverter(mode)
        live.reset()
        assert np.allclose(np.stack([live(o, r) for o, r in zip(obs, raws)]), conv)
    # plugin 0.3.6 ids: two identical bullets crossing at the same point keep their slots; a recycled
    # collider far away counts as new; observations from older plugins are padded with zeros
    tr = H.HazardTracker()
    for t in range(9):
        r = raw_with([(-120 + 30 * t, 0, 20, 20, 2, 0), (120 - 30 * t, 0, 20, 20, 2, 0)])
        r[P.HAZ_ID0:P.HAZ_ID0 + 2] = (7, 3) if t % 2 else (3, 7)  # the plugin lists them in any order
        if t % 2:
            r[P.HEADER:P.HEADER + 12] = np.r_[r[P.HEADER + 6:P.HEADER + 12], r[P.HEADER:P.HEADER + 6]]
        f = tr.update(r).reshape(P.MAX_HAZ, H.TRACK_FEATS)
        assert abs(f[0, 0] * S_X - (-120 + 30 * t)) < 1e-3 and abs(f[1, 0] * S_X - (120 - 30 * t)) < 1e-3, (t, f[:2, :2])
    r = raw_with([(500, 0, 20, 20, 2, 0)])
    r[P.HAZ_ID0] = 3
    f = tr.update(r).reshape(P.MAX_HAZ, H.TRACK_FEATS)
    assert f[0, 9] == 1 and f[0, 4] == 0 and f[1, 9] == 0, f[:2]
    from cuphead_rl.client import pad_v03
    assert P.OBS_LEN == 283 and len(pad_v03(np.ones(220, np.float32))) == 283 and pad_v03(np.ones(220))[230] == 0
    assert len(pad_v03(np.ones(240, np.float32))) == 283 and pad_v03(np.ones(240))[P.I_TURRET_UNPAID] == 0
    assert len(pad_v03(np.ones(244, np.float32))) == 283 and pad_v03(np.ones(244))[P.I_PIT_ON] == 0
    import re
    cs = (Path(__file__).resolve().parent.parent / "plugin" / "CupheadRLBridge" / "Proto.cs").read_text(encoding="utf-8-sig")
    assert re.search(r"PBOX0 = TARGET0 \+ MAX_TARGET \* TARGET_DIM", cs) and re.search(r"OBS_LEN_V036 = HAZ_ID0 \+ MAX_HAZ", cs)
    assert re.search(r"I_TURRET_HP = TURRET0 \+ 3", cs) and re.search(r"OBS_LEN_V037 = TURRET0 \+ 4", cs)
    for name in [n for n in dir(P) if n.startswith(("I_", "SALT0", "NEXT_ATTACK0", "N_NEXT_ATTACK", "TURRET_ST")) and getattr(P, n) >= P.SALT0 or n == "SALT0"]:
        m = re.search(rf"\b{name} = SALT0(?: \+ (\d+))?", cs)
        if name == "SALT0":
            assert re.search(r"SALT0 = OBS_LEN_V037", cs)
            continue
        if name in ("N_NEXT_ATTACK", "TURRET_ST_DIM"):
            continue
        assert m, f"{name} missing from Proto.cs"
        assert P.SALT0 + int(m.group(1) or 0) == getattr(P, name), name
    assert re.search(r"OBS_LEN = SALT0 \+ 39", cs) and P.OBS_LEN == P.SALT0 + 39
    print(f"ok: hazard encodings track ({SALTBAKER_TRACK.obs_dim} features) and grid ({SALTBAKER_GRID.obs_dim}), "
          f"tracking by plugin ids")



class MovingClient(FakeClient):
    """The bullet at x = 0 flies right 20 px per step; the boss body stands still."""
    t = 0

    def step(self, mask, frames):
        self.t += 1
        return super().step(mask, frames)

    def _obs(self, *a, **k):
        o = super()._obs(*a, **k)
        o[P.HEADER] = 20 * self.t
        return o


def hazard_velocities():
    from cuphead_rl import hazard_repr as H
    from cuphead_rl.dreamer import PPOPolicy
    from cuphead_rl.ppo import Agent, widen_inputs

    # the env gives each hazard its velocity per step (round 4 features)
    c = MovingClient()
    env = CupheadSaltbakerEnv(client=c, stage_probs=(1, 0, 0, 0), start_hp=4)
    o, _ = env.reset(seed=0)
    obs, raws = [o], [env._raw.copy()]
    c.script = [(TOTAL - 10 * k, 0, 4) for k in range(1, 6)]
    for _ in range(5):
        o, *_ = env.step(np.zeros(7, int))
        obs.append(o)
        raws.append(env._raw.copy())
    obs, raws = np.stack(obs), np.stack(raws)
    haz = obs[:, S.HAZ_START:S.hazard_stop(S.OBS_DIM)].reshape(len(obs), P.MAX_HAZ, S.HAZ_FEATS)
    assert obs.shape[1] == S.OBS_DIM == 331 and S.OBS_DIM_V1 == 299
    assert np.allclose(haz[0, :, 9:], 0) and np.allclose(haz[1:, 0, 9], 20 / S.HAZ_VEL_SCALE), haz[:, 0, 9]
    assert np.allclose(haz[1:, 1, 9:], 0) and np.allclose(haz[:, 2:, 9:], 0)

    # rounds 1-3 features: the same without the velocities; recorded ones convert back exactly
    v1 = S.to_v1(obs)
    assert v1.shape == (len(obs), 299) and len(set(S.v1_columns().tolist())) == 299
    v1_haz = v1[:, S.HAZ_START:S.hazard_stop(299)].reshape(len(obs), P.MAX_HAZ, S.HAZ_FEATS_V1)
    assert np.array_equal(v1_haz, haz[..., :9]) and np.array_equal(v1[:, :S.HAZ_START], obs[:, :S.HAZ_START])
    assert np.allclose(H.convert_episode(v1, raws, "env2"), obs)
    assert np.array_equal(H.convert_episode(obs, raws, "env"), v1)
    assert np.allclose(H.convert_episode(v1, raws, "track"), H.convert_episode(obs, raws, "track"))

    # a round 3 network grown to the new features acts exactly as before; old policies play the new env
    torch.manual_seed(0)
    old, new = Agent(299, S.ACTION_NVEC, 64), Agent(331, S.ACTION_NVEC, 64)
    for p in old.parameters():
        torch.nn.init.normal_(p, 0, 0.3)
    new.load_state_dict(widen_inputs(old.state_dict(), 299, 331, S.v1_columns()))
    x = torch.as_tensor(obs)
    xv1 = torch.as_tensor(v1)
    assert torch.allclose(new.actor(x), old.actor(xv1), atol=1e-5)
    assert torch.allclose(new.critic(x), old.critic(xv1), atol=1e-5)
    pol = PPOPolicy(old)
    assert np.array_equal(pol.act(obs[3], greedy=True), old.greedy(xv1[3:4])[0].numpy())
    print("ok: hazard velocities in the env (331 features), conversion to and from round 1-3 features, "
          "widened PPO network")


def ego_encoding():
    from cuphead_rl import hazard_repr as H
    from cuphead_rl.layouts import SALTBAKER_EGO

    # player-centred map: the player's feet at (200, -300); a bullet one cell right of the feet and two
    # cells up fills exactly that cell; the world grid still holds it; own EX shots only count as parryable
    r = raw_with([(200 + H.EGO_CELL * 1.5, -300 + H.EGO_CELL * 2.5, H.EGO_CELL, H.EGO_CELL, 2, 0),
                  (0, 0, 20, 20, 4, 1)])
    r[P.I_P_X], r[P.I_P_Y] = 200, -300
    e = H.ego_features(r[None])[0].reshape(H.EGO_CH, H.EGO_NX, H.EGO_NY)
    cx = int((H.EGO_CELL * 1.0 - H.EGO_X0) / H.EGO_CELL)
    cy = int((H.EGO_CELL * 2.0 - H.EGO_Y0) / H.EGO_CELL)
    assert e[0, cx, cy] == 1.0 and abs(e[0].sum() - 1.0) < 1e-6, (e[0].sum(), np.argwhere(e[0]))
    ex = int((-200 - H.EGO_X0) / H.EGO_CELL)  # the EX shot at world x 0 = 200 px left of the feet
    assert e[1].sum() > 0 and e[1, ex - 1:ex + 1].sum() > 0 and e[0, ex - 1:ex + 1].sum() == 0

    # timing: attack age counts within stage 1 and restarts when the attack changes; stage age restarts per stage
    stage = [0] * 6 + [1] * 4
    att = [2, 2, 2, 4, 4, 4, 0, 0, 3, 3]
    raws = np.stack([raw_with([]) for _ in stage])
    raws[:, P.I_STAGE_ORD], raws[:, P.I_BOSS_STATE] = stage, att
    tf = H.timing_features(raws)
    assert np.allclose(tf[:, 0] * H.ATTACK_AGE_SCALE, [0, 1, 2, 0, 1, 2, 0, 0, 0, 0]), tf[:, 0]
    assert np.allclose(tf[:, 1] * H.STAGE_AGE_SCALE, [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]), tf[:, 1]
    live = H.TimingTracker()
    assert np.allclose(np.stack([live.update(x) for x in raws]), tf)

    # whole episodes: layout, conversion, live = offline
    rng = np.random.default_rng(2)
    T = 25
    raws = np.stack([raw_with([(rng.uniform(-600, 600), rng.uniform(-300, 300), 40, 40, rng.integers(1, 5),
                                rng.integers(0, 2)) for _ in range(rng.integers(0, 6))]) for _ in range(T)])
    raws[:, P.I_P_X] = rng.uniform(-500, 500, T)
    raws[:, P.I_P_Y] = rng.uniform(-350, 0, T)
    raws[:, P.I_STAGE_ORD] = np.r_[np.zeros(15), np.ones(10)]
    raws[:, P.I_BOSS_STATE] = rng.integers(0, 3, T)
    obs = rng.normal(size=(T, OBS_DIM)).astype(np.float32)
    conv = H.convert_episode(obs, raws, "ego")
    assert conv.shape == (T, SALTBAKER_EGO.obs_dim) and for_obs_dim(conv.shape[1]) is SALTBAKER_EGO
    assert np.array_equal(conv[:, SALTBAKER_EGO.hazards.stop:], obs[:, S.hazard_stop(OBS_DIM):])
    assert np.array_equal(conv[:, :H.HAZ_START], obs[:, :H.HAZ_START])
    lv = H.LiveConverter("ego")
    lv.reset()
    assert np.allclose(np.stack([lv(o, x) for o, x in zip(obs, raws)]), conv)
    # loss weights: the world grid and the player-centred map each weigh as much as the env's 144 slots
    for a, b, w in SALTBAKER_EGO.group_weights:
        assert abs((b - a) * w - 144) < 1e-6
    print(f"ok: ego encoding ({SALTBAKER_EGO.obs_dim} features), attack/stage timing, live = offline")


def hit_head():
    from cuphead_rl.layouts import SALTBAKER
    from cuphead_rl.world_model import hit_labels

    lay = SALTBAKER
    rng = np.random.default_rng(3)
    # hit labels from HP / max HP; the penalty is read from the rewards of hit steps
    hp = np.array([1.0, 1.0, 0.75, 0.75, 0.75, 0.5, 0.5], np.float32)
    ob = np.zeros((7, 299), np.float32)
    ob[:, lay.hit_hp] = hp
    rew = np.array([0, 0.1, -2.9, 0.0, 0.2, -3.05, 0], np.float32)
    hit, pen = hit_labels(ob, rew, lay.hit_hp)
    assert hit.tolist() == [0, 0, 1, 0, 0, 1, 0] and pen.tolist() == [0, 0, 3, 0, 0, 3, 0], (hit, pen)

    # synthetic episodes in which a hit follows exactly 3 steps after action "down" (vertical = 2)
    eps = []
    for e in range(14):
        T = 70
        act = rng.integers(np.array(lay.nvec), size=(T, len(lay.nvec)))
        act[:, 1] = np.where(rng.random(T) < 0.1, 2, 0)
        o = rng.normal(0, 0.1, size=(T + 1, 299)).astype(np.float32)
        life = np.ones(T + 1, np.float32)
        r = np.zeros(T, np.float32)
        for t in np.flatnonzero(act[:, 1] == 2):
            if t + 3 <= T:
                life[t + 3:] -= 0.05  # obs index t+3 = after action t+2
                r[t + 2] -= 3.0
        o[:, lay.hit_hp] = life
        o[:, 0] = act[:, 1].tolist() + [0]  # the observation does not show the cue later on
        eps.append({"obs": o, "actions": act.astype(np.int8), "rewards": r, "terminated": False})
    data = SequenceData(eps[:12], hit_feature=lay.hit_hp)
    val = SequenceData(eps[12:], hit_feature=lay.hit_hp)
    assert data.hit.sum() > 20 and set(data.hitpen[data.hit > 0].tolist()) == {3.0}
    torch.manual_seed(0)
    cfg = WMConfig(deter=64, stoch=8, classes=8, hidden=64, key_features=list(lay.key_features),
                   hit_feature=lay.hit_hp, split_hit_reward=True, overshoot=6, overshoot_stride=4)
    wm = WorldModel(299, lay.nvec, cfg)
    opt = torch.optim.Adam(wm.parameters(), lr=2e-3)
    first_m = None
    for _ in range(150):
        loss, m = wm.loss(data.sample(16, 32))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first_m = first_m or m
    assert {"hit", "os_obs", "os_hit"} <= set(m) and m["os_hit"] < first_m["os_hit"], (first_m, m)
    # imagination: the hit head, not the reward head, carries hits; reward = reward head - 3 * p_hit
    b = val.sample(8, 40)
    out = wm.open_loop(b["obs"], b["act"], b["first"], 16)
    assert out["p_hit"].shape == out["reward"].shape and (out["p_hit"] >= 0).all()
    feat = torch.randn(5, wm.feat_dim)
    hd = wm.heads(feat)
    assert torch.allclose(hd["reward"], wm.twohot.mean(wm.reward_head(feat)) - 3.0 * hd["p_hit"], atol=1e-5)
    ev = evaluate(wm, val, context=16, horizon=20, count=64)
    assert "hit_auc@6" in ev and "hit_rate_pred" in ev and "HP lost within" in report(ev), sorted(ev)
    # the mask of overshooting: in window 1 a new episode starts at step 10, so imagination started before
    # it stops counting there; started after it (from a state of the new episode) it counts; step 16 is
    # past the window's end
    first = torch.zeros(2, 16)
    first[:, 0] = 1
    first[1, 10] = 1
    steps = torch.tensor([[2, 3, 4], [8, 9, 10], [13, 14, 15], [14, 15, 16]])
    mk = WorldModel.overshoot_mask(first, steps)
    assert mk[0].tolist() == [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 0]], mk[0]
    assert mk[1].tolist() == [[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 0]], mk[1]
    # a checkpoint from before the hit head still loads and has no hit head
    old = WorldModel(299, lay.nvec, WMConfig(deter=32, stoch=4, classes=4, hidden=32))
    path = Path(__file__).resolve().parent / "_tmp_old_wm.pt"
    try:
        old.save(path)
        ck = torch.load(path, weights_only=False)
        for k in ("hit_feature", "hit_weight", "split_hit_reward", "hit_penalty", "overshoot",
                  "overshoot_stride", "overshoot_weight"):
            ck["cfg"].pop(k)
        torch.save(ck, path)
        back, _ = WorldModel.load(path)
        assert back.hit_head is None and torch.equal(back.heads(torch.zeros(1, back.feat_dim))["p_hit"],
                                                     back.heads(torch.zeros(1, back.feat_dim))["p_low"])
    finally:
        path.unlink(missing_ok=True)
    print(f"ok: hit head + overshooting (hit loss {first_m['hit']:.3f} -> {m['hit']:.3f}, "
          f"overshoot hit {first_m['os_hit']:.3f} -> {m['os_hit']:.3f}), split reward, old checkpoints")


if __name__ == "__main__":
    main()
