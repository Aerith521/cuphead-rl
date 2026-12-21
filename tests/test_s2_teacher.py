"""The stage-2 shield as a teacher (2026-12-15): PPO's safe-set loss, its path through train(), and MapWrapper's
teacher labels, doom penalty, room shaping and intervention chance on a recorded stage-2 episode. All of it is off
by default; scripts/s2_teacher_check.py checks the labels themselves on many recordings."""
import glob
import os
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from test_train_fake_bridge import fake_env  # noqa: E402

from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402
from cuphead_rl.map_shield import MapWrapper, room_potential  # noqa: E402
from cuphead_rl.ppo import Agent, PPOConfig, train  # noqa: E402
from cuphead_rl.s2_shield import N_MOVES, S2Shield, plan_parts  # noqa: E402

ROOT = Path(__file__).parent.parent


def check_loss():
    torch.manual_seed(0)
    ag = Agent(20, [3, 3, 2, 2, 2, 2, 2])
    x = torch.randn(64, 20)
    safe = (torch.rand(64, N_MOVES) < 0.4).float()
    safe[:, 0] = 1
    with torch.no_grad():
        p = [lg.softmax(-1) for lg in ag.actor(x).split(ag.nvec, -1)]
        want = torch.zeros(64)
        for k, (h, v, j, d) in enumerate(plan_parts()[0]):
            pv = p[1][:, 2] if v == 2 else p[1][:, 0] + p[1][:, 1]
            want += safe[:, k] * p[0][:, h] * pv * p[2][:, j] * p[4][:, d]
        err = float((ag.safe_set_nll(x, safe) + torch.log(want)).abs().max())
        assert err < 1e-5, err
        assert float(ag.safe_set_nll(x, torch.ones(64, N_MOVES)).abs().max()) < 1e-5


class TeachInfo:
    """The fake Goopy env with random "teacher_safe" labels on about a third of the steps."""

    def __init__(self, env):
        self.env, self.rng = env, np.random.default_rng(0)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        if self.rng.random() < 0.35:
            s = self.rng.random(N_MOVES) < 0.5
            s[0], s[1] = True, False
            info = dict(info, teacher_safe=s)
        return obs, r, term, trunc, info


def check_train():
    for coef in (0.0, 1.0):
        with tempfile.TemporaryDirectory() as d:
            logs = []
            cfg = PPOConfig(total_steps=256, rollout=128, epochs=1, minibatch=64, save_every=1, threads=2,
                            teacher_coef=coef)
            env, th = fake_env()
            res = train(TeachInfo(env), cfg, Path(d) / "run", log=logs.append)
            env.close()
            th.join(timeout=5)
            assert res["global_step"] == 256, res
            upd = [m for m in logs if m.startswith("upd")]
            assert upd and all((" teach " in m) == (coef > 0) for m in upd), upd
    return upd[-1]


class Replay:
    """A recorded episode as an env: each step shows the next recorded state, whatever was pressed."""

    def __init__(self, raw):
        self.raws, self.t = raw, 0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete(S.ACTION_NVEC)

    @property
    def _raw(self):
        return self.raws[self.t]

    def effective_action(self, a):
        return np.asarray(a, np.int64)

    def reset(self, **kw):
        self.t = 0
        return np.zeros(1, np.float32), {}

    def step(self, a):
        self.t += 1
        return np.zeros(1, np.float32), 0.0, self.t == len(self.raws) - 1, False, {}

    def close(self):
        pass


def run_replay(raw, acts, p, **kw):
    sh = S2Shield()
    env = MapWrapper(Replay(raw), sh, features=False, **kw)
    env.reset()
    env.set_curriculum(s2_intervene=p)
    out = []
    for t in range(len(raw) - 1):
        _, r, term, trunc, info = env.step(acts[t])
        out.append((r, info))
        if term or trunc:
            break
    return out, sh


def check_wrapper():
    files = sorted(glob.glob(str(ROOT / "data" / "salt_s2_spec_v1" / "*.npz")), key=os.path.getmtime)
    if not files:
        return "skipped (no data/salt_s2_spec_v1 recordings)"
    z = np.load(files[-1])
    raw = z["raw"].astype(np.float32)
    acts = S.masks_to_actions(z["masks"])
    assert (raw[:, P.I_STAGE_ORD] == 1).mean() > 0.5

    # off by default: no labels, rewards only the shield penalty
    out, _ = run_replay(raw, acts, 1.0)
    assert not any("teacher_safe" in i for _, i in out)
    assert all(r == (-0.1 if i["shielded"] else 0.0) for r, i in out)

    c, g, pen = 1.0, 0.99, 0.7
    out, sh = run_replay(raw, acts, 1.0, teacher=True, doom_penalty=pen, room=c)
    lab = [i["teacher_safe"] for _, i in out if "teacher_safe" in i]
    assert lab and all(s.dtype == bool and s.shape == (N_MOVES,) and s.any() and not s.all() for s in lab)
    doomed = sum(i.get("doomed", 0) for _, i in out)
    replaced = sum(i["shielded"] for _, i in out)
    assert doomed > 0 and replaced > 0
    for r, i in out:   # reward = - doom penalty + room shaping - shield penalty (the replay's own reward is 0)
        want = -pen * i.get("doomed", 0) + i["room"] - (0.1 if i["shielded"] else 0.0)
        assert abs(r - want) < 1e-9, (r, want)
    # potential-based: the discounted room rewards add up to - phi(first state) (phi = 0 at the end)
    disc = sum(g ** t * i["room"] for t, (_, i) in enumerate(out))
    sh0 = S2Shield()
    sh0.observe_state(raw[0])
    phi0 = room_potential(sh0.safe_moves(), c)
    assert abs(disc + phi0) < 1e-6, (disc, phi0)

    out0, _ = run_replay(raw, acts, 0.0, doom_penalty=pen)
    assert sum(i["shielded"] for _, i in out0) == 0 and sum(i.get("doomed", 0) for _, i in out0) > 0
    return (f"{len(out)} steps: {len(lab)} labelled, {doomed} doomed, {replaced} replaced at chance 1, 0 replaced "
            f"at chance 0")


def main():
    check_loss()
    line = check_train()
    msg = check_wrapper()
    print(f"ok: safe-set loss = brute force; train() logs '{line.split('|')[-2].strip()}'; wrapper: {msg}")


if __name__ == "__main__":
    main()
