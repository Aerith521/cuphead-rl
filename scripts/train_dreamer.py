"""Stage B: train a policy purely inside a trained world model, starting from states of recorded
episodes. No game is needed while training; the result is then tested in the real game.

    # on the server; toy env: also plays the real toy env every --eval-every steps
    bash scripts/remote_train.sh 2 dreamer_toy train_dreamer.py --wm runs/wm_toy_v2/wm_best.pt \\
        --data data/toy_test --env toy
    # game (needs a world model trained on game data):
    bash scripts/remote_train.sh 3 dreamer_v1 train_dreamer.py --wm runs/wm_goopy_v2/wm_best.pt \\
        --data data/goopy_ppo_v1
    # then, on the laptop, in the real game (also records the fights):
    uv run python scripts/sync_server.py --pull dreamer_v1
    uv run python scripts/collect_data.py --policy runs/dreamer_v1/agent.pt --episodes 20

Output in runs/<run-name>/: agent.pt (world model + actor + critic; the latest), TensorBoard logs,
and for --env toy also agent_best.pt (best real return).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cuphead_rl.dataset import load_specs
from cuphead_rl.dreamer import ACConfig, ActorCritic, DreamerPolicy, evaluate_policy, load_agent, save_agent
from cuphead_rl.layouts import for_obs_dim
from cuphead_rl.world_model import SequenceData, WorldModel

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", type=Path, help="world model checkpoint (wm_best.pt)")
    ap.add_argument("--resume", type=Path,
                    help="continue from an agent.pt; with --wm too, its world model is replaced by that one")
    ap.add_argument("--data", nargs="+", required=True,
                    help="episodes to start imagining from; 'folder@N' repeats a folder N times")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--bc-data", nargs="+", default=None,
                    help="demo folders: the actor also imitates these actions in the model's states")
    ap.add_argument("--bc-coef", type=float, default=0.0)
    ap.add_argument("--bc-decay-steps", type=int, default=0, help="imitation weight fades to 0 over this many steps")
    ap.add_argument("--bc-batch", type=int, default=16, help="demo sequences per step")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64, help="sequences per step")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--skip", type=int, default=8,
                    help="ignore the first steps of each sequence as start states (the model has seen little)")
    ap.add_argument("--env", choices=["none", "toy"], default="none", help="real env to test on while training")
    ap.add_argument("--always-shoot", action="store_true",
                    help="Saltbaker: hold shoot (as the PPO runs with --always-shoot); also used in the game")
    ap.add_argument("--no-lock", action="store_true", help="Saltbaker: never press lock; also used in the game")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1, help="processes converting the recorded episodes")
    ap.add_argument("--hit-penalty", type=float, default=None,
                    help="imagined reward per hit (the world model's own setting, 3, if not given)")
    ap.add_argument("--keep-every", type=int, default=0,
                    help="also keep agent_<step>.pt every this many steps (no game to pick a best one by)")
    d = ACConfig()
    for name in ("horizon", "hidden", "layers"):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    for name in ("gamma", "lam", "actor_lr", "critic_lr", "ent_coef"):
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(d, name))
    args = ap.parse_args()
    if args.wm is None and args.resume is None:
        raise SystemExit("give --wm (new agent), --resume (continue), or both (continue with a newer world model)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(args.device)
    name = args.run_name or f"dreamer_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        wm, ac, ck = load_agent(args.resume, dev)
        start = ck.get("step", 0)
        print(f"resumed {args.resume} at step {start}")
        if args.wm:
            new_wm, _ = WorldModel.load(args.wm, dev)
            wm.load_state_dict(new_wm.state_dict())
            print(f"world model replaced by {args.wm}")
    else:
        wm, _ = WorldModel.load(args.wm, dev)
        lay = for_obs_dim(wm.obs_dim)
        fixed = []
        if (args.always_shoot or args.no_lock) and not lay.has_lock:
            raise SystemExit("--always-shoot / --no-lock are for Saltbaker models")
        if args.always_shoot:
            fixed.append([3, 1])
        if args.no_lock:
            fixed.append([6, 0])
        ac = ActorCritic(wm, ACConfig.from_dict(vars(args) | {"fixed": fixed})).to(dev)
        start = 0
    if args.resume and (args.always_shoot or args.no_lock):
        print("note: --always-shoot / --no-lock come from the resumed agent's own config")
    i_speed = for_obs_dim(wm.obs_dim).speed
    # the button rules this agent plays by, where collect_data / play_policy look for them
    fixed = {int(i): int(v) for i, v in ac.cfg.fixed}
    rules = {"always_shoot": fixed.get(3) == 1, "no_lock": fixed.get(6) == 0}
    (run_dir / "args.json").write_text(json.dumps(vars(args) | rules, indent=2, default=str))
    if args.hit_penalty is not None:
        print(f"imagined hit penalty {wm.cfg.hit_penalty} -> {args.hit_penalty}")
        wm.cfg.hit_penalty = float(args.hit_penalty)
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    feats = for_obs_dim(wm.obs_dim).features  # the world model's hazard encoding
    half = wm.obs_dim > 1000  # grid / ego features: float16 storage (a few million steps of 3187 floats)
    eps, _, n_files = load_specs(args.data, features=feats, half=half, workers=args.workers)
    data = SequenceData(eps, dev, half=half)
    print(f"{n_files} episodes ({data.n} steps incl. repeats) to start from; world model from "
          f"{args.wm or args.resume}; actor-critic {ac.cfg}", flush=True)

    bc_data = None
    if args.bc_data and args.bc_coef > 0:
        bc_eps, _, n_bc = load_specs(args.bc_data, features=feats, half=half, workers=args.workers)
        bc_data = SequenceData(bc_eps, dev, half=half)
        print(f"imitation: {n_bc} demo episodes ({bc_data.n} steps), weight {args.bc_coef}"
              + (f" fading to 0 over {args.bc_decay_steps} steps" if args.bc_decay_steps else ""), flush=True)

    env = None
    if args.env == "toy":
        from cuphead_rl.toy_env import ToyGoopyEnv
        env = ToyGoopyEnv()
        base = evaluate_policy(env, DreamerPolicy(wm, ac.actor, dev), args.eval_episodes, seed=10_000)
        print(f"real toy env before training: return {base['return']:.2f}, wins {base['win_rate']:.0%}", flush=True)

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run_dir))
    gen = torch.Generator().manual_seed(args.seed)
    best, agg, t_last = -1e9, {}, time.perf_counter()

    for step in range(start + 1, start + args.steps + 1):
        batch = data.sample(args.batch, args.seq_len, gen)
        with torch.no_grad():
            h, z, _, _, _ = wm.observe(batch["obs"], batch["act"], batch["first"])
        s = args.skip
        h, z = h[:, s:].reshape(-1, h.shape[-1]), z[:, s:].reshape(-1, z.shape[-1])
        cont = batch["cont"][:, s:].reshape(-1)
        bc_feat = bc_act = None
        bc_w = 0.0
        if bc_data is not None:
            bc_w = args.bc_coef * (max(0.0, 1.0 - (step - start - 1) / args.bc_decay_steps)
                                   if args.bc_decay_steps else 1.0)
        if bc_w > 0:
            db = bc_data.sample(args.bc_batch, args.seq_len, gen)
            with torch.no_grad():
                bh, bz, _, _, _ = wm.observe(db["obs"], db["act"], db["first"])
                # the state after seeing obs[t] chooses act[t+1]; skip episode boundaries and frozen frames
                feat = torch.cat([bh, bz], -1)[:, s:-1]
                target = db["act"][:, s + 1:]
                ok = (db["first"][:, s + 1:] == 0) & (db["obs"][:, s:-1, i_speed] > 0)
            bc_feat, bc_act = feat[ok], target[ok]
        m = ac.update(wm, h, z, cont, bc_feat, bc_act, bc_w)
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v

        if step % 50 == 0:
            for k, v in agg.items():
                tb.add_scalar(f"imagine/{k}", v / 50, step)
            dt = time.perf_counter() - t_last
            tb.add_scalar("time/steps_per_s", 50 / dt, step)
            if step % 250 == 0:
                print(f"step {step:6d} | imagined return {agg['imag_return'] / 50:7.3f} value "
                      f"{agg['imag_value'] / 50:7.3f} reward/step {agg['imag_reward'] / 50:7.4f} | entropy "
                      f"{agg['entropy'] / 50:5.2f} adv std {agg['adv_std'] / 50:5.2f}"
                      + (f" | bc {agg['bc_loss'] / 50:.2f} x{bc_w:.2f}" if "bc_loss" in agg else "")
                      + f" | {50 / dt:4.1f} steps/s",
                      flush=True)
            agg, t_last = {}, time.perf_counter()

        if step % args.eval_every == 0 or step == start + args.steps:
            save_agent(run_dir / "agent.pt", wm, ac, {"step": step, "wm_source": str(args.wm or args.resume)})
            if args.keep_every and step % args.keep_every == 0:
                save_agent(run_dir / f"agent_{step}.pt", wm, ac, {"step": step, "wm_source": str(args.wm or args.resume)})
            if env is not None:
                ev = evaluate_policy(env, DreamerPolicy(wm, ac.actor, dev), args.eval_episodes, seed=10_000)
                for k, v in ev.items():
                    tb.add_scalar(f"real/{k}", v, step)
                tag = ""
                if ev["return"] > best:
                    best = ev["return"]
                    save_agent(run_dir / "agent_best.pt", wm, ac, {"step": step, "real": ev})
                    tag = " (best)"
                print(f"--- step {step}: real toy env return {ev['return']:.2f}, wins {ev['win_rate']:.0%}, "
                      f"length {ev['length']:.0f}{tag}", flush=True)
                ac.actor.train()
            t_last = time.perf_counter()
    tb.close()
    print(f"done: {run_dir / 'agent.pt'}")


if __name__ == "__main__":
    main()
