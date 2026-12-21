"""World model checks: two-hot encoding, data alignment, and a short training run on toy episodes
(learning must beat the 'nothing changes' baseline)."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from cuphead_rl.dataset import EpisodeRecorder, iter_episodes
from cuphead_rl.env import ACTION_NVEC, OBS_DIM
from cuphead_rl.toy_env import ToyGoopyEnv
from cuphead_rl.wm_eval import evaluate, report
from cuphead_rl.world_model import SequenceData, TwoHot, WMConfig, WorldModel, symexp


def test_twohot():
    th = TwoHot(255)
    y = torch.tensor([0.0, 0.03, -0.05, 0.25, -2.0, 1.97, 10.0, 12.5, -1.95])
    t = th.target(y)
    assert torch.allclose(t.sum(-1), torch.ones_like(y))
    back = symexp((t * th.bins).sum(-1))
    assert torch.allclose(back, y, atol=1e-4), back
    assert torch.allclose(th.mean(torch.log(t + 1e-12)), y, atol=1e-3)
    assert th.mean(torch.zeros(3, 255)).abs().max() < 1e-5  # uniform -> exactly 0, no rounding noise
    p_hit = th.prob_at_most(torch.log(th.target(torch.tensor([-2.0, -0.5, 0.0]) ) + 1e-12), -1.0)
    assert torch.allclose(p_hit, torch.tensor([1.0, 0.0, 0.0]), atol=1e-4), p_hit


def make_episodes(d: Path, n: int):
    rec = EpisodeRecorder(ToyGoopyEnv(max_steps=120), d, source="random")
    rng = np.random.default_rng(0)
    for i in range(n):
        rec.reset(seed=i)
        done = False
        while not done:
            _, _, term, trunc, _ = rec.step(rng.integers(ACTION_NVEC))
            done = term or trunc
    return list(iter_episodes(d))


def test_alignment(eps):
    data = SequenceData(eps[:3])
    s = 0
    for ep in eps[:3]:
        T = len(ep["actions"])
        assert data.first[s] == 1 and data.first[s + 1:s + T + 1].sum() == 0
        assert (data.act[s] == 0).all()
        assert torch.equal(data.act[s + 1:s + T + 1], torch.from_numpy(ep["actions"].astype(np.int64)))
        assert torch.allclose(data.rew[s + 1:s + T + 1], torch.from_numpy(ep["rewards"]))
        assert data.cont[s + T] == (0.0 if ep["terminated"] else 1.0) and data.cont[s:s + T].min() == 1
        assert torch.equal(data.obs[s:s + T + 1], torch.from_numpy(ep["obs"]))
        s += T + 1
    w = data.episode_windows(40, 8)
    assert w["first"][:, 0].eq(1).all() and w["first"][:, 1:].eq(0).all()


def test_training(eps):
    torch.manual_seed(0)
    train, val = SequenceData(eps[:-20]), SequenceData(eps[-20:])
    cfg = WMConfig(deter=128, stoch=8, classes=8, hidden=128, layers=1)
    wm = WorldModel(OBS_DIM, ACTION_NVEC, cfg)
    opt = torch.optim.Adam(wm.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    first = last = None
    for step in range(250):
        loss, m = wm.loss(train.sample(16, 32, gen))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 100.0)
        opt.step()
        first = m["loss"] if first is None else first
        last = m["loss"]
    assert last < 0.5 * first, (first, last)
    ev = evaluate(wm, val, context=16, horizon=15, count=64, steps=(1, 5, 15))
    print(report(ev))
    # 250 tiny steps only beat "nothing changes" further ahead; the full check runs on the server
    assert ev["mse_player@15"] < ev["mse_player@15_still"], ev
    print(f"ok training: loss {first:.2f} -> {last:.2f}")


def main():
    test_twohot()
    print("ok two-hot")
    with tempfile.TemporaryDirectory() as d:
        eps = make_episodes(Path(d), 60)
        test_alignment(eps)
        print("ok alignment")
        test_training(eps)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
