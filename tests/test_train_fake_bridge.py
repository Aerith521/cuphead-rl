"""Integration test: PPO -> CupheadGoopyEnv -> client (shared memory) -> fake bridge, plus resume."""
import socket
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_env_offline import FakeBridge  # noqa: E402

from cuphead_rl import CupheadGoopyEnv  # noqa: E402
from cuphead_rl.ppo import PPOConfig, load_agent, train  # noqa: E402


def fake_env():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    th = threading.Thread(target=FakeBridge(srv, port).run, daemon=True)
    th.start()
    return CupheadGoopyEnv(port=port, render_game=False, hide_ui=True), th


def main():
    cfg = PPOConfig(total_steps=512, rollout=128, epochs=2, minibatch=64, save_every=2, threads=2)
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        env, th = fake_env()
        res = train(env, cfg, run, log=lambda m: None)
        env.close()
        th.join(timeout=5)
        assert res["global_step"] == 512 and res["episodes"] >= 10, res
        rows = (run / "episodes.csv").read_text().strip().splitlines()
        assert len(rows) - 1 == res["episodes"], len(rows)
        assert (run / "latest.pt").exists()

        cfg.total_steps = 768
        env, th = fake_env()
        res2 = train(env, cfg, run, resume=run / "latest.pt", log=lambda m: None)
        env.close()
        th.join(timeout=5)
        assert res2["global_step"] == 768, res2
        load_agent(run / "latest.pt")
    print(f"ok: {res['episodes']} episodes in 512 steps, resumed to {res2['global_step']}")


if __name__ == "__main__":
    main()
