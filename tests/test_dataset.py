"""Episode data recording through the fake bridge: PPO collection, human play, and the toy env."""
import socket
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_env_offline import FakeBridge  # noqa: E402

from cuphead_rl import CupheadGoopyEnv  # noqa: E402
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl.dataset import EpisodeRecorder, check_episode, episode_files, iter_episodes  # noqa: E402
from cuphead_rl.env import OBS_DIM  # noqa: E402
from cuphead_rl.ppo import PPOConfig, train  # noqa: E402


def fake_env():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    th = threading.Thread(target=FakeBridge(srv, port).run, daemon=True)
    th.start()
    return CupheadGoopyEnv(port=port, render_game=False, hide_ui=True), th


def test_ppo_recording(d: Path):
    cfg = PPOConfig(total_steps=256, rollout=128, epochs=1, minibatch=64, threads=2)
    env, th = fake_env()
    rec = EpisodeRecorder(env, d / "ppo", source="ppo", prefix="s1", meta={"run": "test"})
    assert rec.observation_space.shape == (OBS_DIM,) and rec.client.transport == "shm"
    res = train(rec, cfg, d / "run", log=lambda m: None)
    rec.close()
    th.join(timeout=5)

    files = episode_files(d / "ppo")
    assert len(files) == res["episodes"] == rec.saved_episodes, (len(files), res["episodes"])
    assert rec.saved_steps + rec.discarded_steps == 256, (rec.saved_steps, rec.discarded_steps)
    assert not list((d / "ppo").glob("*.tmp"))
    for ep in iter_episodes(d / "ppo"):
        check_episode(ep)
        T = len(ep["actions"])
        assert ep["obs"].shape == (T + 1, OBS_DIM) and ep["raw"].shape == (T + 1, P.OBS_LEN)
        assert ep["source"] == "ppo" and ep["meta"]["run"] == "test" and ep["frame_skip"] == 4
        assert ep["terminated"] and not ep["truncated"] and not ep["won"]
        # the fake boss loses 30 hp per shooting step; the stored rewards must match the raw hp drop
        dmg = -np.diff(ep["raw"][:, P.I_BOSS_HP]) / 1200 * 10
        hits = -np.diff(ep["raw"][:, P.I_P_HP]) * 2
        assert np.allclose(ep["rewards"], dmg - hits, atol=1e-5)
    print(f"ok ppo: {len(files)} episodes, {rec.saved_steps} steps saved, "
          f"{rec.discarded_steps} unfinished steps dropped, {rec.saved_bytes / rec.saved_steps:.0f} B/step")

    # a second session in the same folder numbers its own files
    env, th = fake_env()
    rec2 = EpisodeRecorder(env, d / "ppo", source="ppo", prefix="s2")
    rec2.reset()
    done = False
    while not done:
        _, _, term, trunc, _ = rec2.step(np.array([0, 0, 0, 0, 0, 0]))
        done = term or trunc
    rec2.close()
    th.join(timeout=5)
    assert rec2.last_path.name == "s2_00001.npz" and len(episode_files(d / "ppo")) == len(files) + 1


def test_human_recording(d: Path):
    env, th = fake_env()
    rec = EpisodeRecorder(env, d / "demos", source="human")
    rec.reset()
    done = False
    while not done:
        _, _, term, trunc, info = rec.step_human()
        done = term or trunc
    rec.close()
    th.join(timeout=5)
    (ep,) = list(iter_episodes(d / "demos"))
    check_episode(ep)
    assert len(ep["actions"]) == 30 and ep["source"] == "human"
    assert (ep["masks"] == (P.A_RIGHT | P.A_SHOOT | P.A_LOCK)).all()
    assert (ep["actions"] == [2, 0, 0, 1, 0, 0]).all()
    print(f"ok human: 30 steps -> {rec.last_path.name}")


def test_toy_recording(d: Path):
    from cuphead_rl.toy_env import ToyGoopyEnv
    rec = EpisodeRecorder(ToyGoopyEnv(max_steps=50), d / "toy", source="random")
    rng = np.random.default_rng(0)
    for _ in range(3):
        rec.reset()
        done = False
        while not done:
            _, _, term, trunc, _ = rec.step(rng.integers(rec.action_space.nvec))
            done = term or trunc
    eps = list(iter_episodes(d / "toy"))
    assert len(eps) == 3 and all("raw" not in e for e in eps)
    for e in eps:
        check_episode(e)
    print(f"ok toy: {len(eps)} episodes without raw observations")


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        test_ppo_recording(d)
        test_human_recording(d)
        test_toy_recording(d)


if __name__ == "__main__":
    main()
