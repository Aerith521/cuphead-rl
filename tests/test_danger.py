"""Offline test of the danger model (no game, no recorded data).

    uv run python tests/test_danger.py

Labels: HP lost within h steps, with windows cut off by a truncated episode left out. Learning: in
synthetic episodes the player is hit the step after pressing left while a 'bullet' feature is on, so
the model must use both the state and the planned action: given the plan it should predict hits
almost perfectly, without it only partly, and among held plans it should find the safe ones.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402
from cuphead_rl.danger import (ACT_DIM, DangerConfig, DangerData, candidate_plans, encode_actions,  # noqa: E402
                               evaluate, load, report, train)


def episode(rng, T, terminated=True, hp0=1000):
    obs = rng.normal(0, 0.3, size=(T + 1, S.OBS_DIM)).astype(np.float32)
    obs[:, 10] = 1.0                                       # vulnerable
    bullet = rng.random(T + 1) < 0.5
    obs[:, 40] = bullet                                    # "a bullet is coming"
    act = rng.integers(S.ACTION_NVEC, size=(T, 7))
    raw = np.zeros((T + 1, P.OBS_LEN), np.float32)
    raw[:, P.I_GLOBAL_SPEED] = 1.0
    hp = np.full(T + 1, float(hp0))
    for t in range(T):
        if bullet[t] and act[t, 0] == 1:                       # pressed left into the bullet
            hp[t + 1:] -= 1
    raw[:, P.I_P_HP] = hp
    return {"obs": obs, "raw": raw, "actions": act, "terminated": terminated}


def main():
    # encoding and candidate plans
    a = np.array([[2, 0, 1, 1, 0, 1, 0]])
    e = encode_actions(a)[0]
    assert e.shape == (ACT_DIM,) and e.sum() == 5 and e[2] == 1 and e[3] == 1 and e[7] == 1 and e[8] == 1 and e[11] == 1, e
    cp = candidate_plans(4)
    assert cp.shape == (36, 4, 7) and len({tuple(p[0]) for p in cp}) == 36

    # labels on a tiny episode: HP 4 4 3 3 3 2, truncated (T = 5)
    cfg = DangerConfig(horizons=(1, 2), hidden=16, layers=1, k_plan=2)
    ep = {"obs": np.zeros((6, S.OBS_DIM), np.float32), "raw": np.zeros((6, P.OBS_LEN), np.float32),
          "actions": np.zeros((5, 7), np.int64), "terminated": False}
    ep["raw"][:, P.I_P_HP] = [4, 4, 3, 3, 3, 2]
    ep["raw"][:, P.I_GLOBAL_SPEED] = [1, 1, 1, 0, 1, 1]
    d = DangerData([ep], cfg)
    assert d.y[:, 0].tolist() == [0, 1, 0, 0, 1, 0] and d.y[:, 1].tolist() == [1, 1, 0, 1, 1, 0], d.y
    assert d.ok[:, 0].tolist() == [1, 1, 1, 1, 1, 0] and d.ok[:, 1].tolist() == [1, 1, 1, 1, 1, 0], d.ok
    assert d.samples.tolist() == [0, 1, 2, 4], d.samples          # frozen step 3 and the last obs left out
    acts, exists = d.plan_actions(torch.tensor([3, 4]))
    assert exists.tolist() == [[True, True], [True, False]]

    # learning
    rng = np.random.default_rng(0)
    cfg = DangerConfig(horizons=(1, 3), hidden=64, layers=2, k_plan=3, stack=2)
    tr = DangerData([episode(rng, 300) for _ in range(30)], cfg)
    va = DangerData([episode(rng, 300) for _ in range(6)], cfg)
    with tempfile.TemporaryDirectory() as tmp:
        res = train(tr, va, cfg, Path(tmp), steps=1500, batch=512, lr=2e-3, eval_every=500, log=lambda m: None)
        model = load(Path(tmp) / "danger.pt")
    res = evaluate(model, va)
    print(report(res))
    with_plan = res["by_given"]["3"]["all@1"]["auc"]
    without = res["by_given"]["0"]["all@1"]["auc"]   # knows the bullet, not the button: about 0.8
    assert with_plan > 0.95 and without < with_plan - 0.1, (with_plan, without)
    # the shield: in a state with the bullet on, pressing left is risky and gets replaced; without the
    # bullet nothing is replaced
    from cuphead_rl.danger import Shield
    sh = Shield(model, horizon=1, tau=0.3, margin=0.1)
    o = np.zeros(S.OBS_DIM, np.float32)
    o[10], o[40] = 1, 1
    left = np.array([1, 0, 0, 1, 0, 0, 0])
    a, r, switched = sh(o, left)
    assert switched and a[0] != 1 and a[3] == 1 and r < 0.3, (a, r, switched)
    o[40] = 0
    a, r, switched = sh(o, left)
    assert not switched and np.array_equal(a, left)
    assert 0 <= sh.observe(o, left) <= 1
    n_rep, n = shield_training(model)
    print(f"ok: labels, plans; AUC hit next step: given the plan {with_plan:.3f}, without {without:.3f}; shield; "
          f"PPO behind the shield: {n_rep} of {n} steps replaced")


def shield_training(model):
    """PPO trains through ShieldWrapper: replaced steps lose the penalty, episodes count them, the env
    receives the replacement buttons."""
    import tempfile
    from pathlib import Path
    import gymnasium as gym
    from cuphead_rl.danger import Shield, ShieldWrapper
    from cuphead_rl.ppo import PPOConfig, train
    from cuphead_rl.salt_env import ACTION_NVEC

    class FakeSalt:  # bullet always on: pressing left (head 0 == 1) is what the model calls risky
        observation_space = gym.spaces.Box(-10, 10, (S.OBS_DIM,), np.float32)
        action_space = gym.spaces.MultiDiscrete(ACTION_NVEC)

        def __init__(self):
            self.pressed = []

        def effective_action(self, a):
            return np.asarray(a, np.int64)

        def _obs(self):
            o = np.zeros(S.OBS_DIM, np.float32)
            o[10], o[40] = 1, 1
            return o

        def reset(self, **kw):
            self.t = 0
            return self._obs(), {}

        def step(self, a):
            self.pressed.append(np.array(a))
            self.t += 1
            return self._obs(), 0.0, False, self.t >= 50, {}

        def close(self):
            pass

    fake = FakeSalt()
    env = ShieldWrapper(fake, Shield(model, horizon=1, tau=0.3, margin=0.1), penalty=0.5)
    with tempfile.TemporaryDirectory() as d:
        train(env, PPOConfig(total_steps=256, rollout=128, epochs=1, minibatch=64, threads=1), Path(d) / "run",
              log=lambda m: None)
        import csv
        rows = list(csv.DictReader(open(Path(d) / "run" / "episodes.csv", encoding="utf-8")))
    pressed = np.array(fake.pressed)
    assert rows and "shielded" in rows[0], rows[:1]
    assert (pressed[:, 0] == 1).sum() == 0, "a risky press got through"
    replaced = sum(int(r["shielded"]) for r in rows)
    assert replaced > 0 and all(float(r["return"]) <= 0 for r in rows)

    # blocked_cost: a replaced step costs penalty + blocked_cost x (own risk - pressed risk)
    from cuphead_rl.danger import shield_cost

    class Sh:
        own_risk = 0.7
    info = {}
    assert abs(shield_cost(Sh(), 0.2, True, 0.0, 3.0, info) - 1.5) < 1e-9 and abs(info["blocked_risk"] - 0.5) < 1e-9
    assert shield_cost(Sh(), 0.2, False, 0.1, 3.0, {}) == 0.0
    env2 = ShieldWrapper(FakeSalt(), Shield(model, horizon=1, tau=0.3, margin=0.1), penalty=0.0, blocked_cost=3.0)
    env2.reset()
    costs = []
    for _ in range(40):
        a = np.zeros(7, np.int64)
        a[0] = 1  # the risky press
        _, r, term, trunc, info = env2.step(a)
        if info["shielded"]:
            costs.append((info["blocked_risk"], r))
        if term or trunc:
            env2.reset()
    assert costs and all(b > 0 for b, _ in costs), costs[:3]
    return replaced, len(pressed)


if __name__ == "__main__":
    main()
