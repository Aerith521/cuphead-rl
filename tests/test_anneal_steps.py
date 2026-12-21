"""lr schedule: PPOConfig.anneal_steps (train_ppo --anneal-steps) decays the lr over its own step count instead of
total_steps; 0 (the default) gives exactly the schedule from before it existed. Also checks the log line train()
prints and that a resume uses the anneal_steps it is given, not one from the checkpoint."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_train_fake_bridge import fake_env  # noqa: E402

from cuphead_rl.ppo import PPOConfig, lr_at, train  # noqa: E402


def old_rule(cfg: PPOConfig, step: int) -> float:
    """ppo.train's lr before anneal_steps (2026-12-15)."""
    if cfg.anneal_lr:
        frac = max(1.0 - step / cfg.total_steps, 0.05)
        return cfg.lr * frac
    return cfg.lr


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1e-30)


def main():
    # default anneal_steps = 0: bit for bit the old schedule
    n = 0
    for total in (512, 768, 4_000_000, 28_000_000, 32_000_000):
        for anneal in (True, False):
            for lr in (3e-4, 1e-4):
                cfg = PPOConfig(total_steps=total, lr=lr, anneal_lr=anneal)
                for step in (0, 1, 128, 2051, total // 3, int(total * 0.95), total - 1, total, 2 * total):
                    assert lr_at(cfg, step) == old_rule(cfg, step), (total, anneal, lr, step)
                    n += 1

    # anneal_steps set: decays over it, total_steps only ends the run
    cfg = PPOConfig(total_steps=100_000_000, lr=1e-4, anneal_steps=20_000_000)
    assert close(lr_at(cfg, 0), 1e-4)
    assert close(lr_at(cfg, 5_000_000), 7.5e-5), lr_at(cfg, 5_000_000)
    assert close(lr_at(cfg, 10_000_000), 5e-5)
    # at and past anneal_steps (and 1 - step/anneal below 5%): the floor, 5% of lr
    for step in (19_000_000, 19_500_000, 20_000_000, 25_000_000, 99_000_000):
        assert close(lr_at(cfg, step), 5e-6), (step, lr_at(cfg, step))
    # an anneal_steps already below the current step (e.g. a resume with a small value): the floor
    cfg = PPOConfig(total_steps=100_000_000, lr=1e-4, anneal_steps=1_000_000)
    assert close(lr_at(cfg, 6_800_000), 5e-6)
    # the planned 22:00 resume: 6.8M steps, old schedule over 32M vs new over 6.8M + 49,200 s x 700
    old = lr_at(PPOConfig(total_steps=32_000_000, lr=1e-4), 6_800_000)
    new = lr_at(PPOConfig(total_steps=100_000_000, lr=1e-4, anneal_steps=6_800_000 + 49_200 * 700), 6_800_000)
    assert close(old, 7.875e-5) and new / old < 1.10, (old, new)
    # fixed lr ignores anneal_steps
    assert lr_at(PPOConfig(lr=1e-4, anneal_lr=False, anneal_steps=10), 10**9) == 1e-4

    # through train(): the start log names the schedule; a resume takes anneal_steps from the cfg it is given
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        logs = []
        cfg = PPOConfig(total_steps=256, rollout=128, epochs=1, minibatch=64, save_every=1, threads=2, lr=1e-4)
        env, th = fake_env()
        res = train(env, cfg, run, log=logs.append)
        env.close()
        th.join(timeout=5)
        assert res["global_step"] == 256, res
        line = next(l for l in logs if l.startswith("lr "))
        assert line == "lr 0.0001 x max(1 - step/256, 0.05) (anneal_steps=total_steps), now 0.0001 at step 0", line

        logs2 = []
        cfg2 = PPOConfig(total_steps=512, rollout=128, epochs=1, minibatch=64, save_every=1, threads=2, lr=1e-4,
                         anneal_steps=1024)
        env, th = fake_env()
        res2 = train(env, cfg2, run, resume=run / "latest.pt", log=logs2.append)
        env.close()
        th.join(timeout=5)
        assert res2["global_step"] == 512, res2
        line2 = next(l for l in logs2 if l.startswith("lr "))
        assert line2 == "lr 0.0001 x max(1 - step/1024, 0.05) (anneal_steps=1024), now 7.5e-05 at step 256", line2
    print(f"ok: {n} default-schedule values equal to the old rule; anneal_steps decays, floors at 5%, resumes from "
          f"the given cfg; logs: '{line}' / '{line2}'")


if __name__ == "__main__":
    main()
