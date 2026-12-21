"""Offline test of multi-game training (train_ppo --ports): ppo.train over a vec_env.EnvPool whose worker
processes each drive their own fake bridge (the real client, shared memory), plus resume, and a check that
a pool of one game learns exactly what the single-env path learns from the same seed."""
import csv
import socket
import sys
import tempfile
import threading
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_env_offline import FakeBridge  # noqa: E402

from cuphead_rl import CupheadGoopyEnv  # noqa: E402
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl.ppo import PPOConfig, load_agent, train  # noqa: E402
from cuphead_rl.vec_env import EnvPool  # noqa: E402


def make_env(port):  # runs in a worker process
    return CupheadGoopyEnv(port=port, render_game=False, hide_ui=True)


def fake_bridges(n):
    out = []
    for _ in range(n):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        fake = FakeBridge(srv, port)
        th = threading.Thread(target=fake.run, daemon=True)
        th.start()
        out.append((port, fake, th))
    return out


def run_pool(cfg, run_dir, n, resume=None):
    fakes = fake_bridges(n)
    ports = [p for p, _, _ in fakes]
    calls = []

    def on_reset(proxy, step):
        calls.append(step)
        proxy.set_curriculum()  # the Goopy env has no curriculum: nothing to send

    pool = EnvPool([partial(make_env, p) for p in ports], ports, log=lambda m: None)
    try:
        res = train(pool, cfg, run_dir, resume=resume, log=lambda m: None, on_reset=on_reset)
    finally:
        pool.close()
    for _, _, th in fakes:
        th.join(timeout=10)
        assert not th.is_alive(), "a worker did not release its game"
    steps = [sum(1 for c, _, _ in f.log if c == P.CMD_STEP) for _, f, _ in fakes]
    return res, calls, steps


def main():
    cfg = PPOConfig(total_steps=600, rollout=128, epochs=2, minibatch=64, save_every=2, threads=2)
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        res, calls, steps = run_pool(cfg, run, 3)
        assert 600 <= res["global_step"] <= 5 * (128 + 2), res
        with open(run / "episodes.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == res["episodes"] >= 15, (len(rows), res)
        assert len(calls) == 3 + res["episodes"], (len(calls), res["episodes"])  # each game once + each episode
        assert min(steps) > 100 and sum(steps) >= res["global_step"], steps  # every game played its share
        assert all(int(r["length"]) <= 30 for r in rows)
        cfg.total_steps = 900
        res2, _, _ = run_pool(cfg, run, 3, resume=run / "latest.pt")
        assert 900 <= res2["global_step"] <= 900 + 128 + 2, res2
        load_agent(run / "latest.pt")
        print(f"ok pool of 3: {res['episodes']} episodes in {res['global_step']} steps (per game {steps}), "
              f"resumed to {res2['global_step']}")

        # one game through the pool == the single-env path, same seed
        cfg1 = PPOConfig(total_steps=256, rollout=128, epochs=2, minibatch=64, threads=1)
        (port, _, th), = fake_bridges(1)
        env = make_env(port)
        r1 = train(env, cfg1, Path(d) / "single", log=lambda m: None)
        env.close()
        th.join(timeout=5)
        r2, _, _ = run_pool(cfg1, Path(d) / "pooled", 1)
        assert r1["global_step"] == r2["global_step"] == 256 and r1["episodes"] == r2["episodes"], (r1, r2)
        a = torch.load(Path(d) / "single" / "latest.pt", weights_only=False)["agent"]
        b = torch.load(Path(d) / "pooled" / "latest.pt", weights_only=False)["agent"]
        diff = max(float((a[k] - b[k]).abs().max()) for k in a)
        assert diff < 1e-5, diff
        print(f"ok pool of 1 == single env: {r1['episodes']} episodes, max weight difference {diff:.1e}")


if __name__ == "__main__":
    main()
