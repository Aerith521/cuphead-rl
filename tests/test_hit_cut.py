"""PPOConfig.hit_cut (train_ppo --hit-cut): a hit ends the value horizon. Checks that compute_gae is exactly the
GAE loop train() had inline before (2026-12-16), that a cut makes the advantages up to the hit blind to anything
after it, and, through train() on the toy env, that the done flags GAE sees are set at hits only with the switch
on (off: episode ends only, as before)."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from cuphead_rl import ppo  # noqa: E402
from cuphead_rl.ppo import PPOConfig, compute_gae, train  # noqa: E402
from cuphead_rl.toy_env import ToyGoopyEnv  # noqa: E402


def old_gae(segs, boot, b_rew, b_val, b_done, n, gamma, lam):
    """train()'s GAE before compute_gae existed."""
    adv = np.zeros(n, np.float32)
    for (positions, _), nv in zip(segs, boot):
        gae = 0.0
        for t in reversed(positions):
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + gamma * nv * nonterm - b_val[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
            nv = b_val[t]
    return adv


def check_gae():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(5, 200))
        rew = rng.normal(size=n).astype(np.float32)
        val = rng.normal(size=n).astype(np.float32)
        done = (rng.random(n) < 0.05).astype(np.float32)
        # interleaved games, as a multi-game rollout stores them
        k = int(rng.integers(1, 4))
        owner = rng.integers(0, k, n)
        segs = [([int(p) for p in np.flatnonzero(owner == g)], None) for g in range(k)]
        segs = [s for s in segs if s[0]]
        boot = [float(x) for x in rng.normal(size=len(segs))]
        a = compute_gae(segs, boot, rew, val, done, n, 0.99, 0.95)
        b = old_gae(segs, boot, rew, val, done, n, 0.99, 0.95)
        assert np.array_equal(a, b)

    # a cut at step 3: steps 0..3 do not see rewards, values or the bootstrap after it
    n, cut = 10, 3
    rew = rng.normal(size=n).astype(np.float32)
    val = rng.normal(size=n).astype(np.float32)
    done = np.zeros(n, np.float32)
    done[cut] = 1.0
    a = compute_gae([(list(range(n)), None)], [5.0], rew, val, done, n, 0.99, 0.95)
    rew2, val2 = rew.copy(), val.copy()
    rew2[cut + 1:] += 100.0
    val2[cut + 1:] -= 50.0
    b = compute_gae([(list(range(n)), None)], [-7.0], rew2, val2, done, n, 0.99, 0.95)
    assert np.array_equal(a[:cut + 1], b[:cut + 1])
    assert not np.allclose(a[cut + 1:], b[cut + 1:])
    assert np.isclose(a[cut], rew[cut] - val[cut])  # the value target at the hit is its own reward


class Recording(ToyGoopyEnv):
    """The toy env, noting per step whether the player was hit and whether the episode ended there."""

    def __init__(self):
        super().__init__(max_steps=120)
        self.hits, self.ends, self.terms = [], [], []

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if self.t % 7 == 0:  # a random toy player jumps so much it is rarely hit: add hits for the test
            info["hits_taken"] = 1.0
        self.hits.append(info["hits_taken"] > 0)
        self.ends.append(term or trunc)
        self.terms.append(term)
        return obs, r, term, trunc, info


def run(hit_cut: bool):
    seen = []
    real = ppo.compute_gae

    def spy(segs, boot, rew, val, done, n, gamma, lam):
        seen.append(done[:n].copy())
        return real(segs, boot, rew, val, done, n, gamma, lam)

    ppo.compute_gae = spy
    logs = []
    env = Recording()
    try:
        with tempfile.TemporaryDirectory() as d:
            cfg = PPOConfig(total_steps=512, rollout=128, epochs=1, minibatch=64, save_every=100, threads=2,
                            hit_cut=hit_cut)
            train(env, cfg, Path(d) / "run", log=logs.append)
    finally:
        ppo.compute_gae = real
    done = np.concatenate(seen) > 0
    hits = np.array(env.hits[:len(done)])
    ends = np.array(env.ends[:len(done)])
    terms = np.array(env.terms[:len(done)])
    return done, hits, ends, terms, logs


def check_train():
    done, hits, ends, _, logs = run(False)
    assert hits.sum() > 10, hits.sum()
    assert np.array_equal(done, ends)  # off: episode ends only
    assert not any("hit cuts" in m for m in logs)

    done, hits, ends, terms, logs = run(True)
    assert np.array_equal(done, ends | hits)  # on: every hit too (a hit that kills is an end anyway)
    cuts = sum(int(m.split("hit cuts ")[1].split()[0]) for m in logs if "hit cuts" in m)
    assert cuts == int((hits & ~terms).sum()), (cuts, int((hits & ~terms).sum()))  # a hit on the time limit cuts
    return int(hits.sum()), cuts


def main():
    check_gae()
    n_hits, cuts = check_train()
    print(f"ok compute_gae == old loop; cut hides the future; train(): {n_hits} hits, {cuts} cuts logged")


if __name__ == "__main__":
    main()
