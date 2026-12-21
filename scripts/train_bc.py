"""Behaviour cloning: a policy that imitates recorded human fights, observation -> buttons.

    uv run python scripts/train_bc.py --data demos --run-name bc_v1

It uses the same network as PPO (cuphead_rl.ppo.Agent; only the actor is trained here), so PPO
can start from it: train_ppo.py --init runs/bc_v1/bc.pt. Every 10th fight is held out; the best
epoch by held-out loss is saved to runs/<run-name>/bc.pt. Steps where the game is frozen (hit pause,
phase change; global speed 0) are skipped: the buttons pressed there have no effect.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cuphead_rl.dataset import bc_arrays, load_specs
from cuphead_rl.env import ACTION_NVEC, OBS_DIM
from cuphead_rl.ppo import Agent, PPOConfig

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["move", "aim/duck", "jump", "shoot", "dash", "super"]


def to_arrays(episodes):
    x, y = bc_arrays(episodes)
    return torch.from_numpy(x), torch.from_numpy(y)


def losses(agent: Agent, x, y):
    """Per-dimension cross-entropy (B, n_dims) and predicted-by-sampling-free argmax (B, n_dims)."""
    logits = agent.actor(x).split(agent.nvec, -1)
    ce = torch.stack([F.cross_entropy(lg, y[:, i], reduction="none") for i, lg in enumerate(logits)], -1)
    pred = torch.stack([lg.argmax(-1) for lg in logits], -1)
    return ce, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["demos"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--noise", type=float, default=0.01, help="Gaussian noise on observations (augmentation)")
    ap.add_argument("--hidden", type=int, default=PPOConfig().hidden)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    name = args.run_name or f"bc_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_eps, val_eps, n = load_specs(args.data, val_every=10)
    X, Y = to_arrays(train_eps)
    Xv, Yv = to_arrays(val_eps)
    print(f"{n} fights: train {len(train_eps)} ({len(X)} steps), held out {len(val_eps)} ({len(Xv)} steps)")
    freq = [np.bincount(Y[:, i].numpy(), minlength=k) / len(Y) for i, k in enumerate(ACTION_NVEC)]
    print("button frequencies in the demos: " + ", ".join(
        f"{nm} {np.round(f, 2).tolist()}" for nm, f in zip(NAMES, freq)))
    # "always the most common choice" baseline
    base_acc = [(Yv[:, i] == int(np.argmax(freq[i]))).float().mean().item() for i in range(len(NAMES))]

    cfg = PPOConfig(hidden=args.hidden)
    agent = Agent(OBS_DIM, ACTION_NVEC, cfg.hidden)
    opt = torch.optim.AdamW(agent.actor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_ep = float("inf"), 0
    for ep in range(1, args.epochs + 1):
        agent.train()
        perm = torch.randperm(len(X))
        tot = 0.0
        for s in range(0, len(X), args.batch):
            idx = perm[s:s + args.batch]
            x = X[idx] + args.noise * torch.randn_like(X[idx])
            ce, _ = losses(agent, x, Y[idx])
            loss = ce.sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        agent.eval()
        with torch.no_grad():
            ce, pred = losses(agent, Xv, Yv)
        vl = ce.sum(-1).mean().item()
        acc = (pred == Yv).float().mean(0).tolist()
        if vl < best:
            best, best_ep = vl, ep
            torch.save({"kind": "bc", "agent": agent.state_dict(), "cfg": asdict(cfg), "obs_dim": OBS_DIM,
                        "nvec": [int(k) for k in ACTION_NVEC], "state": {"global_step": 0, "update": 0,
                        "episode": 0, "best": -1e9, "wall_s": 0.0}, "data": [str(d) for d in args.data]},
                       run_dir / "bc.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d} | train loss {tot / len(X):.3f} | held-out loss {vl:.3f} (best {best:.3f} @ {best_ep}) | "
                  "accuracy " + " ".join(f"{nm} {a:.2f}" for nm, a in zip(NAMES, acc)), flush=True)

    ck = torch.load(run_dir / "bc.pt", weights_only=False)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    with torch.no_grad():
        ce, pred = losses(agent, Xv, Yv)
        probs = [lg.softmax(-1) for lg in agent.actor(Xv).split(agent.nvec, -1)]
    report = {"best_epoch": best_ep, "heldout_loss": best,
              "accuracy": dict(zip(NAMES, (pred == Yv).float().mean(0).tolist())),
              "always_most_common": dict(zip(NAMES, base_acc))}
    # rare buttons: does the policy press them at the right moments? (mean probability when pressed vs not)
    for i, nm in [(2, "jump"), (4, "dash")]:
        p1 = probs[i][:, 1]
        on = Yv[:, i] == 1
        report[f"{nm}_prob_when_pressed"] = p1[on].mean().item() if on.any() else float("nan")
        report[f"{nm}_prob_otherwise"] = p1[~on].mean().item()
    (run_dir / "bc_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"saved {run_dir / 'bc.pt'} (epoch {best_ep})")


if __name__ == "__main__":
    main()
