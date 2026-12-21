"""Stage B checks: lambda-returns, actor-critic updates in imagination, saving/loading, acting in
the toy env and in the game env (through the fake bridge), and collect_data with a Dreamer agent."""
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_env_offline import FakeBridge  # noqa: E402

from cuphead_rl import CupheadGoopyEnv  # noqa: E402
from cuphead_rl.dataset import EpisodeRecorder, iter_episodes  # noqa: E402
from cuphead_rl.dreamer import (ACConfig, ActorCritic, DreamerPolicy, PPOPolicy, evaluate_policy,  # noqa: E402
                                lambda_returns, load_policy, save_agent)
from cuphead_rl.env import ACTION_NVEC, OBS_DIM  # noqa: E402
from cuphead_rl.toy_env import ToyGoopyEnv  # noqa: E402
from cuphead_rl.world_model import SequenceData, WMConfig, WorldModel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_lambda_returns():
    rew = torch.tensor([[1.0], [0.0], [2.0]])
    disc = torch.tensor([[0.9], [0.9], [0.0]])
    v = torch.tensor([[0.5], [1.0], [3.0], [7.0]])
    lam = 0.8
    r2 = 2.0 + 0.0 * ((1 - lam) * 7.0 + lam * 7.0)
    r1 = 0.0 + 0.9 * ((1 - lam) * 3.0 + lam * r2)
    r0 = 1.0 + 0.9 * ((1 - lam) * 1.0 + lam * r1)
    out = lambda_returns(rew, disc, v, lam)
    assert torch.allclose(out[:, 0], torch.tensor([r0, r1, r2])), out
    print("ok lambda-returns")


def small_agent():
    wm = WorldModel(OBS_DIM, ACTION_NVEC, WMConfig(deter=64, stoch=8, classes=8, hidden=64, layers=1))
    ac = ActorCritic(wm, ACConfig(hidden=64, layers=1, horizon=5))
    return wm, ac


def test_updates(d: Path):
    rec = EpisodeRecorder(ToyGoopyEnv(max_steps=60), d / "toy", source="random")
    rng = np.random.default_rng(0)
    for i in range(6):
        rec.reset(seed=i)
        done = False
        while not done:
            _, _, term, trunc, _ = rec.step(rng.integers(ACTION_NVEC))
            done = term or trunc
    data = SequenceData(list(iter_episodes(d / "toy")))
    torch.manual_seed(0)
    wm, ac = small_agent()
    gen = torch.Generator().manual_seed(0)
    for _ in range(3):
        b = data.sample(4, 16, gen)
        with torch.no_grad():
            h, z, _, _, _ = wm.observe(b["obs"], b["act"], b["first"])
        m = ac.update(wm, h.reshape(-1, h.shape[-1]), z.reshape(-1, z.shape[-1]), b["cont"].reshape(-1))
        assert all(np.isfinite(v) for v in m.values()), m
    assert m["entropy"] > 0.85 * float(np.log(ACTION_NVEC).sum()), m  # untrained: near uniform
    assert abs(m["imag_reward"]) < 1e-4, m  # untrained reward head: exactly 0
    path = d / "agent.pt"
    save_agent(path, wm, ac, {"step": 3})
    pol = load_policy(path)
    assert isinstance(pol, DreamerPolicy)
    ev = evaluate_policy(ToyGoopyEnv(max_steps=60), pol, episodes=2)
    assert np.isfinite(ev["return"]) and ev["length"] > 0
    # the loaded policy acts exactly like the saved one (greedy, same model state)
    pol2 = DreamerPolicy(wm, ac.actor)
    torch.manual_seed(1)
    obs, _ = ToyGoopyEnv().reset(seed=0)
    pol.reset(), pol2.reset()
    torch.manual_seed(5)
    a1 = pol.act(obs, greedy=True)
    torch.manual_seed(5)
    a2 = pol2.act(obs, greedy=True)
    assert np.array_equal(a1, a2), (a1, a2)
    print(f"ok actor-critic updates, save/load, toy play: {m}")
    return path


def test_game_env(agent_path: Path):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    th = threading.Thread(target=FakeBridge(srv, port).run, daemon=True)
    th.start()
    env = CupheadGoopyEnv(port=port, render_game=False, hide_ui=True)
    ev = evaluate_policy(env, load_policy(agent_path), episodes=1)
    env.close()
    th.join(timeout=5)
    assert ev["length"] == 30, ev  # the fake bridge always kills the player at step 30
    print(f"ok Dreamer agent in the game env: {ev}")


def test_collect_script(agent_path: Path, d: Path):
    ppo = ROOT / "runs" / "toy_smoke2" / "best.pt"
    pols = ["--policy", str(agent_path), "--policy", "random"]
    if ppo.exists():
        assert isinstance(load_policy(ppo), PPOPolicy)
        pols += ["--policy", str(ppo)]
    name = f"_test_{d.name}"
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "collect_data.py"), "--env", "toy", *pols,
                          "--episodes", "4", "--epsilon", "0.2", "--name", name],
                         capture_output=True, text=True, cwd=ROOT)
    data_dir = ROOT / "data" / name
    try:
        assert out.returncode == 0, out.stderr[-2000:]
        assert "saved 4 episodes" in out.stdout, out.stdout
        assert len(list(data_dir.glob("*.npz"))) == 4
    finally:
        for f in data_dir.glob("*"):
            f.unlink()
        if data_dir.exists():
            data_dir.rmdir()
    print("ok collect_data with a Dreamer agent:\n  " + "\n  ".join(out.stdout.strip().splitlines()[-3:]))


def main():
    torch.set_num_threads(2)
    test_lambda_returns()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        path = test_updates(d)
        test_game_env(path)
        test_collect_script(path, d)


if __name__ == "__main__":
    main()
