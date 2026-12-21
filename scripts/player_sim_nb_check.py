"""Check player_sim_nb (numba) against player_sim's numpy rollout: the same boxes, bit for bit, on recorded stage-2
states with the S2Shield plans, random plans, and random plans with EX presses and a full meter.
  .venv/Scripts/python.exe scripts/player_sim_nb_check.py [n_files]"""
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl import salt_env as S  # noqa: E402
from cuphead_rl import player_sim_nb as NB  # noqa: E402
from cuphead_rl.player_sim import FRAMES, Tracker  # noqa: E402
from cuphead_rl.s2_shield import S2Shield  # noqa: E402


def main():
    nf = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    files = sorted(glob.glob("data/salt_s2_spec_v1/*.npz"), key=os.path.getmtime)[-nf:]
    rng = np.random.default_rng(0)
    sh = S2Shield()
    t0 = time.perf_counter()
    NB.rollout(NB.pack(Tracker().sim), np.zeros((1, 1, 7), np.int64), np.zeros(7, np.int64), FRAMES)
    print(f"compile / cache load {time.perf_counter() - t0:.1f} s")
    n_states = n_plans = bad = 0
    worst = 0.0
    tn, tb = [], []
    for f in files:
        z = np.load(f)
        raw = z["raw"].astype(np.float32)
        acts = S.masks_to_actions(z["masks"])
        tr = Tracker()
        for t in range(len(acts) - 1):
            if t > 0:
                tr.sent(acts[t - 1])
            tr.observe(raw[t])
            if raw[t, P.I_STAGE_ORD] != 1 or t % 2:
                continue
            rnd = np.stack([rng.integers(0, S.ACTION_NVEC[i], (64, 9)) for i in range(7)], -1)
            rnd[:, :, 5] = rng.random((64, 9)) < 0.15
            plans = np.concatenate([sh._plans(acts[t]), rnd]).astype(np.int64)
            for full in (False, True):
                if full:                       # EX presses with a full meter, mid-jump states too
                    keep = tr.sim.meter[0]
                    tr.sim.meter[0] = 50.0
                c = time.perf_counter()
                a = tr.rollout_np(plans)
                tn.append(time.perf_counter() - c)
                c = time.perf_counter()
                b = NB.rollout(NB.pack(tr.sim), plans, np.ascontiguousarray(tr.a_prev, np.int64), FRAMES)
                tb.append(time.perf_counter() - c)
                d = np.abs(a - b).max(axis=(1, 2))
                bad += int((d > 0).sum())
                worst = max(worst, float(d.max()))
                n_plans += len(plans)
                if full:
                    tr.sim.meter[0] = keep
            n_states += 1
    print(f"{n_states} states x 2 x {len(plans)} plans = {n_plans} rollouts: plans that differ {bad}, max difference {worst:.3g} px")
    print(f"rollout of {len(plans)} plans: numpy {1000 * np.median(tn):.2f} ms, numba {1000 * np.median(tb):.3f} ms")


if __name__ == "__main__":
    main()
