"""Offline test of the Transformer danger heatmap (no game, no recorded data).

    uv run python tests/test_danger_map.py

Synthetic fights: bullets fly at constant velocity across the arena (and are replaced when they leave),
reported like plugin 0.3.6 does (nearest first, with ids). Checks the tokens, the query labels, and that
a small model learns to tell where the bullets will be, plus the evaluation and the picture.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cuphead_rl import protocol as P  # noqa: E402
from cuphead_rl.danger_map import (BOXES, MapConfig, MapData, episode_tokens, evaluate, load, overlap,  # noqa: E402
                                   plot_heatmaps, report, train)


def fight(rng, T=200, n_bullets=6):
    raw = np.zeros((T, P.OBS_LEN), np.float32)
    pos = np.c_[rng.uniform(-800, 800, n_bullets), rng.uniform(-300, 500, n_bullets)]
    vel = np.c_[rng.uniform(-30, 30, n_bullets), rng.uniform(-12, 12, n_bullets)]
    ids = np.arange(1, n_bullets + 1, dtype=np.float64)
    next_id = n_bullets + 1
    px = 0.0
    for t in range(T):
        out = (np.abs(pos[:, 0]) > 880) | (pos[:, 1] < -350) | (pos[:, 1] > 560)
        for i in np.flatnonzero(out):      # a new bullet from the side
            pos[i] = (rng.choice([-860, 860]), rng.uniform(-300, 400))
            vel[i] = (-np.sign(pos[i, 0]) * rng.uniform(10, 30), rng.uniform(-8, 8))
            ids[i] = next_id
            next_id += 1
        px = float(np.clip(px + rng.uniform(-20, 20), -780, 780))
        r = raw[t]
        r[P.I_GLOBAL_SPEED], r[P.I_P_HP], r[P.I_P_VULNERABLE], r[P.I_P_GROUNDED] = 1, 4, 1, 1
        r[P.I_P_X], r[P.I_P_Y] = px, -293
        r[P.PBOX0:P.PBOX0 + 4] = (px, -293, 50, 105)
        r[P.I_BOSS_X], r[P.I_BOSS_Y], r[P.I_BOSS_HP], r[P.I_BOSS_HP_MAX] = 0, 300, 1000, 1000
        order = np.argsort(np.hypot(pos[:, 0] - px, pos[:, 1] + 293))   # nearest first, like the plugin
        r[P.I_N_HAZ] = n_bullets
        for k, i in enumerate(order):
            r[P.HEADER + k * 6:P.HEADER + k * 6 + 6] = (pos[i, 0], pos[i, 1], 56, 56, 2, 0)
            r[P.HAZ_ID0 + k] = ids[i]
        pos += vel
    return raw


def main():
    # labels: a standing box touches a 56x56 bullet when the centres are closer than (50+56)/2, (105+56)/2
    b = torch.tensor([[[100.0, 0.0, 56.0, 56.0]]])
    ok = torch.tensor([[True]])
    q = lambda x, y: overlap(torch.tensor([[x]]), torch.tensor([[y]]), torch.tensor([[50.0]]), torch.tensor([[105.0]]), b[:, None], ok[:, None]).item()  # noqa: E731
    assert q(100 + 52, 0) and not q(100 + 54, 0) and q(100, 80) and not q(100, 81.5)

    rng = np.random.default_rng(0)
    eps = [episode_tokens(fight(rng)) for _ in range(24)]
    e = eps[0]
    assert e["haz"].shape == (200, 16, 13) and e["hmask"][5].sum() == 6 and e["player"][0, 13] == 1
    # tracked velocities match the simulation (ids keep slots fixed even as the distance order changes)
    v = e["kin"][10, :16, 2:][e["hmask"][10]]
    assert np.all(np.abs(v[:, 0]) <= 30.01) and np.any(np.abs(v) > 1)

    tr, va = MapData(eps[:20]), MapData(eps[20:])
    gen = torch.Generator().manual_seed(0)
    idx = tr.samples_t[:8]
    qx, qy, hi, bw, bh, y, valid = tr.queries(idx, 64, (1, 2, 4), gen)
    assert qx.shape == (8, 64) and 0.1 < y.float().mean() < 0.9 and valid.all()
    assert set(bw.unique().tolist()) <= {b[0] for b in BOXES}

    cfg = MapConfig(d_model=32, heads=2, enc_layers=1, dec_layers=1, horizons=(1, 2, 4))
    with tempfile.TemporaryDirectory() as tmp:
        res = train(tr, va, cfg, Path(tmp), steps=400, batch=32, n_q=64, lr=2e-3, eval_every=200, log=lambda m: None)
        model = load(Path(tmp) / "danger_map.pt")
        try:
            plot_heatmaps(model, va, Path(tmp) / "heatmaps.png", n=2, horizons=(1, 4))
            assert (Path(tmp) / "heatmaps.png").stat().st_size > 10000
        except ImportError:
            print("(no matplotlib here: picture not tested)")
    res = evaluate(model, va, n_states=400, n_q=64, safe_states=300)
    print(report(res))
    a1 = res["by_horizon"]["1"]["auc"]
    assert a1 > 0.9, a1
    print(f"ok: labels, tokens, queries; small model AUC {a1:.3f} at 1 step, "
          f"{res['by_horizon']['4']['auc']:.3f} at 4 steps")


if __name__ == "__main__":
    main()
