"""Merges imitation arrays (make_teacher_data.py output) into one, each source teaching only its own action
heads, with a per-step head mask M that train_ppo --bc-arrays picks up (it overrides --bc-heads).

    .venv-gpu/Scripts/python.exe scripts/merge_bc.py --out runs/teacher_s4_mix/bc_arrays.npz \
        --src runs/teacher_human_s4/bc_arrays.npz:0,2:20 --src runs/teacher_dreamer_s4/bc_arrays.npz:4,5:1

--src PATH:HEADS:REPEAT. Heads (salt_env.ACTION_NVEC order): 0 left/right, 1 up/down, 2 jump, 3 shoot,
4 dash (Ms. Chalice's dash is her parry), 5 EX, 6 lock. REPEAT copies a small source's steps so the
uniform minibatch sampling sees it as often as a large one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

N_HEADS = 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True, help="PATH:HEADS:REPEAT, e.g. a.npz:0,2:20")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    xs, ys, ms = [], [], []
    for spec in args.src:
        path, heads, rep = spec.rsplit(":", 2)
        z = np.load(path)
        x, y = z["X"].astype(np.float32), z["Y"].astype(np.int64)
        m = np.zeros((len(x), N_HEADS), np.float32)
        m[:, [int(h) for h in heads.split(",")]] = 1.0
        r = int(rep)
        xs.append(np.repeat(x, r, 0)); ys.append(np.repeat(y, r, 0)); ms.append(np.repeat(m, r, 0))
        print(f"{path}: {len(x)} steps x{r} -> heads {heads}")
    X, Y, M = np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, Y=Y, M=M)
    print(f"{len(X)} steps x {X.shape[1]} inputs -> {args.out}; share teaching each head: "
          + ", ".join(f"{h}:{M[:, h].mean():.0%}" for h in range(N_HEADS)))


if __name__ == "__main__":
    main()
