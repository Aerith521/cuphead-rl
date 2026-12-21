"""Offline test of the Saltbaker env: a fake client stands in for the game.

    uv run python tests/test_salt_env.py
"""
import tempfile
from pathlib import Path

import numpy as np

from cuphead_rl import protocol as P
from cuphead_rl.dataset import EpisodeRecorder, load_episode
from cuphead_rl.salt_env import (ACTION_NVEC, OBS_DIM, RESET_SPEED, STAGE_START, W_CLEAR, W_HIT, W_STAGE_DAMAGE, W_WIN,
                                 CupheadSaltbakerEnv, action_to_mask, mask_to_action)

TOTAL = 1500.0


class FakeClient:
    transport = "fake"

    def __init__(self):
        self.resets = []
        self.masks = []
        self.script = []  # (boss_hp, stage, player_hp, ending, won) per step

    def _obs(self, boss_hp, stage, php, ending=0, won=0):
        o = np.zeros(P.OBS_LEN, dtype=np.float32)
        o[P.I_STARTED] = 1
        o[P.I_BOSS_HP], o[P.I_BOSS_HP_MAX] = boss_hp, TOTAL
        o[P.I_STAGE_ORD], o[P.I_N_STAGES], o[P.I_SCENE] = stage, 4, P.SCENE_SALTBAKER
        o[P.I_P_HP], o[P.I_P_HP_MAX], o[P.I_P_CHALICE] = php, max(php, 4), 1
        o[P.I_P_X], o[P.I_P_Y] = -500, -250
        o[P.I_ENDING], o[P.I_WON] = ending, won
        o[P.I_N_HAZ] = 2
        o[P.HEADER:P.HEADER + 12] = [0, 0, 50, 50, 2, 0, 100, 100, 250, 1200, 1, 0]
        o[P.I_N_SOLID] = 1
        o[P.SOLID0:P.SOLID0 + 5] = [0, -518, 10000, 400, P.SOLID_GROUND]
        o[P.I_N_TARGET] = 1
        o[P.TARGET0:P.TARGET0 + 4] = [-318, 265, 190, 346]
        return o

    def configure(self, **kw):
        return self._obs(TOTAL, 0, 4)

    def reset(self, stage=0, hp=0, settle=0.0, live=False):
        self.resets.append((stage, hp))
        return self._obs(TOTAL * STAGE_START[stage] - 1, stage, hp or 4)

    def step(self, mask, frames):
        self.masks.append(mask)
        return self._obs(*self.script.pop(0))

    def close(self):
        pass


def main():
    # actions <-> buttons, including the lock button
    for a in [np.array([2, 1, 0, 1, 0, 0, 1]), np.array([1, 2, 1, 0, 1, 1, 0]), np.zeros(7, int)]:
        assert (mask_to_action(action_to_mask(a)) == a).all(), a
    assert action_to_mask(np.array([0, 0, 0, 0, 0, 0, 1])) == P.A_LOCK

    c = FakeClient()
    env = CupheadSaltbakerEnv(client=c, stage_probs=(0, 1, 0, 0), start_hp=9)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all(), obs.shape
    assert c.resets[-1] == (1, 9) and info["start_stage"] == 1
    obs, info = env.reset(options={"stage": 0, "hp": 0})
    assert c.resets[-1] == (0, 0)

    # damage across the stage-0/1 border counts each stage's share; then a stage clear and a hit
    hp_a, hp_b = 0.62 * TOTAL, 0.58 * TOTAL
    c.script = [(hp_a, 0, 4), (hp_b, 1, 3), (0.0, 3, 3, 1, 1)]
    _, r1, term, _, _ = env.step(np.zeros(7, int))
    want1 = W_STAGE_DAMAGE * ((TOTAL * STAGE_START[0] - 1) / TOTAL - 0.62) / 0.4
    assert abs(r1 - want1) < 1e-4 and not term, (r1, want1)
    _, r2, term, _, info = env.step(np.array([0, 0, 0, 0, 0, 0, 1]))
    want2 = W_STAGE_DAMAGE * (0.02 / 0.4 + 0.02 / 0.36) + W_CLEAR - W_HIT
    assert abs(r2 - want2) < 1e-4, (r2, want2)
    assert c.masks[-1] == P.A_LOCK and info["stages_cleared"] == 1
    _, r3, term, _, info = env.step(np.zeros(7, int))
    want3 =W_STAGE_DAMAGE * (0.34 / 0.36 + 1.0 + 1.0) + 2 * W_CLEAR + W_CLEAR + W_WIN
    assert abs(r3 - want3) < 1e-4 and term and info["won"], (r3, want3)

    # a full fight from 1500 to 0 is worth 4 stages of damage
    full = CupheadSaltbakerEnv._stage_progress(TOTAL, 0.0, TOTAL)
    assert abs(full - 4.0) < 1e-9, full

    # the recorder stores the env's own button masks (lock included)
    with tempfile.TemporaryDirectory() as d:
        rec = EpisodeRecorder(CupheadSaltbakerEnv(client=FakeClient()), Path(d), source="test")
        rec.reset(options={"stage": 3, "hp": 9})
        rec.env.client.script = [(200.0, 3, 9), (0.0, 3, 9, 1, 1)]
        rec.step(np.array([2, 1, 0, 1, 0, 0, 1]))
        rec.step(np.zeros(7, int))
        ep = load_episode(rec.last_path)
        assert ep["masks"][0] == P.A_RIGHT | P.A_UP | P.A_SHOOT | P.A_LOCK, ep["masks"]
        assert ep["actions"].shape == (2, len(ACTION_NVEC)) and ep["raw"].shape == (3, P.OBS_LEN)

    # round 2: per-stage HP, survival bonus in stages 1-2, hit penalty, and the episode result for the curriculum
    c = FakeClient()
    env = CupheadSaltbakerEnv(client=c, stage_probs=(1, 0, 0, 0), start_hp=(12, 9, 4, 5),
                              hit_penalty=3.0, alive_bonus=0.01)
    _, info = env.reset(seed=1)
    assert c.resets[-1] == (0, 12) and info["start_hp"] == 12 and env.episode_result is None
    o0 = env._features()
    assert abs(o0[4] - 12 / 4) < 1e-6  # HP feature, under the cap
    start = TOTAL * STAGE_START[0] - 1
    c.script = [(start, 0, 12), (start, 0, 11), (0.7 * TOTAL, 0, 0)]
    _, r, _, _, _ = env.step(np.zeros(7, int))
    assert abs(r - 0.01) < 1e-9, r  # alive, nothing else happened
    _, r, _, _, _ = env.step(np.zeros(7, int))
    assert abs(r - (0.01 - 3.0)) < 1e-9, r
    c.script[-1] = (0.7 * TOTAL, 0, 0)
    o = c._obs(0.7 * TOTAL, 0, 0)
    o[P.I_DEAD] = 1
    c.step = lambda mask, frames: o
    _, r, term, _, info = env.step(np.zeros(7, int))
    want = W_STAGE_DAMAGE * ((start / TOTAL - 0.7) / 0.4) - 3.0 * 11  # dead: no survival bonus
    assert term and abs(r - want) < 1e-6, (r, want)
    res = env.episode_result
    assert res["stage"] == 0 and res["hp"] == 12 and not res["cleared"] and abs(res["progress"] - 0.75) < 1e-6, res
    # stage 3 (index 2) has no survival bonus; reaching stage 4 counts as a clear
    c = FakeClient()
    env = CupheadSaltbakerEnv(client=c, stage_probs=(0, 0, 1, 0), start_hp=(12, 9, 4, 5), alive_bonus=0.01)
    env.reset(seed=2)
    assert c.resets[-1] == (2, 4)
    c.script = [(0.2 * TOTAL, 2, 4), (0.14 * TOTAL, 3, 4), (0.14 * TOTAL, 3, 4, 1, 0)]
    _, r, _, _, _ = env.step(np.zeros(7, int))
    assert r > 0 and abs(r - W_STAGE_DAMAGE * ((0.24 * TOTAL - 1) / TOTAL - 0.2) / 0.09) < 1e-6, r
    env.step(np.zeros(7, int))
    _, _, term, _, _ = env.step(np.zeros(7, int))
    assert term and env.episode_result["cleared"] and not env.episode_result["won"], env.episode_result

    # the curriculum: HP goes up when a stage never clears, down when it clears often, never past the limits
    from cuphead_rl.salt_curriculum import StageCurriculum
    cur = StageCurriculum([9, 9, 4, 4], hp_min=4, hp_max=10, block=4, lower_at=0.5, raise_below=0.15)
    for _ in range(4):
        msg = cur.record(0, 9, False, 100)
    assert cur.hp[0] == 10 and "9 -> 10" in msg, (cur.hp, msg)
    for _ in range(8):
        cur.record(0, 10, False)
    assert cur.hp[0] == 10  # capped at hp_max
    for ok in (True, True, False, False):
        cur.record(1, 9, ok)
    assert cur.hp[1] == 8
    assert cur.record(1, 9, True) is None and cur.n[1] == 0  # an episode from before the change is ignored
    for _ in range(4):
        cur.record(2, 4, True)
    assert cur.hp[2] == 4  # already at the game's own HP
    for ok in (True, False, False, False):
        cur.record(3, 4, ok)
    assert cur.hp[3] == 4  # 25%: between the two thresholds
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "curriculum.json"
        cur.record(0, 10, True)
        cur.save(path)
        cur2 = StageCurriculum([9, 9, 9, 9], hp_min=4, hp_max=10, block=4)
        assert cur2.load(path) and cur2.hp == cur.hp and cur2.n == cur.n and len(cur2.history) == len(cur.history)
    # round 3: button rules (always shoot, never lock) hold in what is sent, observed and recorded
    from cuphead_rl.salt_env import button_rules_for
    with tempfile.TemporaryDirectory() as d:
        rec = EpisodeRecorder(CupheadSaltbakerEnv(client=FakeClient(), always_shoot=True, no_lock=True), Path(d),
                              source="test")
        rec.reset(options={"stage": 3, "hp": 9})
        rec.env.client.script = [(200.0, 3, 9), (0.0, 3, 9, 1, 1)]
        obs, *_ = rec.step(np.array([2, 0, 1, 0, 0, 0, 1]))  # policy: no shoot, lock
        assert rec.env.client.masks[-1] == P.A_RIGHT | P.A_JUMP | P.A_SHOOT, rec.env.client.masks
        assert obs[-7:][3] == 1.0 and obs[-7:][6] == 0.0  # last-action features show what was sent
        rec.step(np.zeros(7, int))
        ep = load_episode(rec.last_path)
        assert ep["masks"][0] == P.A_RIGHT | P.A_JUMP | P.A_SHOOT and ep["masks"][1] == P.A_SHOOT, ep["masks"]
        rec.set_button_rules(always_shoot=False, no_lock=False)
        assert rec.env.action_to_mask(np.array([0, 0, 0, 0, 0, 0, 1])) == P.A_LOCK
        run = Path(d) / "run"
        run.mkdir()
        assert button_rules_for(run / "latest.pt") == {"always_shoot": False, "no_lock": False}
        (run / "args.json").write_text('{"always_shoot": true, "no_lock": true}', encoding="utf-8")
        assert button_rules_for(run / "latest.pt") == {"always_shoot": True, "no_lock": True}
    # round 3: a parry (plugin's parry counter goes up) earns the parry bonus; the counter is per fight
    c = FakeClient()
    env = CupheadSaltbakerEnv(client=c, stage_probs=(0, 0, 1, 0), start_hp=4, parry_bonus=1.0)
    env.reset(seed=3)
    base = c._obs(0.24 * TOTAL - 1, 2, 4)
    o1, o2 = base.copy(), base.copy()
    o1[P.I_N_PARRIES] = 7  # counter carried over from earlier in the fight: only increases count
    o2[P.I_N_PARRIES] = 7
    env._raw[P.I_N_PARRIES] = 6
    seq = [o1, o2]
    c.step = lambda mask, frames: seq.pop(0)
    _, r, _, _, info = env.step(np.zeros(7, int))
    assert info["parries"] == 1 and abs(r - 1.0) < 1e-9, (r, info["parries"])
    _, r, _, _, info = env.step(np.zeros(7, int))
    assert info["parries"] == 0 and abs(r) < 1e-9, r
    # plugin 0.3.4 fast resets: the env asks for them, and the client packs k into CONFIG arg0 bits 8-15
    seen = {}
    c = FakeClient()
    c.configure = lambda **kw: (seen.update(kw), c._obs(TOTAL, 0, 4))[1]
    CupheadSaltbakerEnv(client=c)
    assert seen["reset_speed"] == RESET_SPEED > 1, seen
    from cuphead_rl.client import CupheadClient
    sent = []
    cl = CupheadClient.__new__(CupheadClient)
    cl._request = lambda cmd, a0=0, a1=0, f=0.0: sent.append((cmd, a0, a1, f))
    cl.configure(render=False, mute=True, hide_ui=True, reset_speed=4)
    cl.configure(render=False, mute=True, hide_ui=True)
    assert sent[0][1] == (2 | 4 | 4 << 8) and sent[1][1] == (2 | 4), sent
    print(f"ok: obs {OBS_DIM} floats, actions {ACTION_NVEC.tolist()}, rewards {r1:.3f} {r2:.3f} {r3:.3f}, "
          f"curriculum {cur.summary()}")


def turret_reward():
    """Stage 2: turret damage is paid as it is dealt, a turret's death adds nothing more, the stage total
    stays W_STAGE_DAMAGE, and plugin < 0.3.7 observations keep the old lump-per-kill reward."""
    from cuphead_rl.salt_env import CupheadSaltbakerEnv as E, effective_boss_hp

    total = 1500.0

    def raw(boss, unpaid=0.0, paid=0.0, kills=0, thp=47.0, stage=1):
        r = np.zeros(P.OBS_LEN, np.float32)
        r[P.I_BOSS_HP], r[P.I_BOSS_HP_MAX], r[P.I_STAGE_ORD] = boss, total, stage
        r[P.I_TURRET_UNPAID], r[P.I_TURRET_PAID], r[P.I_TURRET_KILLS], r[P.I_TURRET_HP] = unpaid, paid, kills, thp
        return r

    # two turrets shot in turns, one dies (pays 47), then the stage ends with a turret half shot
    seq = [raw(899), raw(899, 10), raw(899, 30), raw(899, 47 + 20), raw(852, 20, 47, 1), raw(852, 40, 47, 1),
           raw(400, 40, 499, 11), raw(360, 0, 540, 12, stage=2)]
    pay = [W_STAGE_DAMAGE * E._stage_progress(effective_boss_hp(a), effective_boss_hp(b), total)
           for a, b in zip(seq, seq[1:])]
    span = (STAGE_START[1] - STAGE_START[2]) * total
    assert abs(pay[0] - W_STAGE_DAMAGE * 10 / span) < 1e-4, pay
    assert abs(pay[3]) < 1e-4, f"the kill was already paid while the turret was shot: {pay}"
    want = W_STAGE_DAMAGE * (899 - STAGE_START[2] * total) / span  # the stage from where it began to its end
    assert all(x >= -1e-6 for x in pay) and abs(sum(pay) - want) < 1e-3, (pay, sum(pay), want)
    # pending damage never reaches into stage 3's HP
    assert effective_boss_hp(raw(380, 100, 470, 10)) == 360.0
    # old plugin (240 floats): the plain boss HP, so the kill is the lump
    old = [r[:P.OBS_LEN_V036] for r in seq]
    assert effective_boss_hp(old[3]) == 899.0
    assert abs(W_STAGE_DAMAGE * E._stage_progress(effective_boss_hp(old[3]), effective_boss_hp(old[4]), total)
               - W_STAGE_DAMAGE * 47 / span) < 1e-4
    # other stages ignore the turret numbers
    assert effective_boss_hp(raw(1200, 30, stage=0)) == 1200.0
    print(f"ok: stage-2 turret damage paid as dealt (first 10 HP of turret damage = {pay[0]:.3f}), no double pay")


if __name__ == "__main__":
    main()
    turret_reward()
