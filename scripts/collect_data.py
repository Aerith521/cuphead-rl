"""Collect episode data (for world-model and imitation learning) by letting policies fight Goopy or
Saltbaker, fast and without drawing the game. Also the way to evaluate policies in the real game.

    uv run python scripts/collect_data.py --policy runs/goopy_ppo_v1/best.pt --episodes 200
    uv run python scripts/collect_data.py --policy random --episodes 50
    uv run python scripts/collect_data.py --policy runs/goopy_ppo_v1/best.pt --policy random --episodes 300
    uv run python scripts/collect_data.py --env toy --policy runs/toy_smoke/best.pt --policy random --episodes 500
    # Saltbaker, the real fight (stage 0, the game's own HP) - the acceptance test:
    uv run python scripts/collect_data.py --env saltbaker --policy runs/salt_ppo_v1/latest.pt --episodes 20 --name eval_salt_v1
    # practice from stage 3 with 9 HP
    uv run python scripts/collect_data.py --env saltbaker --policy runs/salt_ppo_v1/latest.pt --stage 3 --hp 9 --episodes 20
    # several games at once (scripts/launch_games.ps1, each in the fight): episodes split over the games,
    # one process per game, each pinned with its game to its own CPU block (cuphead_rl/affinity.py)
    uv run python scripts/collect_data.py --env saltbaker --policy runs/dreamer_salt_v1bc/agent.pt --episodes 120 --ports 50555-50558

A policy is a PPO checkpoint (runs/<ppo run>/best.pt), a Dreamer agent (runs/<dreamer run>/agent.pt)
or "random". Several --policy options take turns, one episode each; a summary per policy is printed
at the end, so this also serves to test policies in the real game. --epsilon swaps each step's action for a
random one with that probability, for more varied data. Files go to data/<name>/ in the format of
cuphead_rl/dataset.py. Start Cuphead and enter the fight first. Ctrl+C stops; finished
episodes are kept.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from cuphead_rl import CupheadGoopyEnv
from cuphead_rl import protocol as P
from cuphead_rl import train_envs
from cuphead_rl.client import BridgeError, CupheadClient
from cuphead_rl.dataset import EpisodeRecorder
from cuphead_rl.dreamer import load_policy

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["game", "saltbaker", "toy"], default="game",
                    help="game = Goopy, saltbaker = Saltbaker as Ms. Chalice, toy = no game (testing)")
    ap.add_argument("--stage", type=int, default=0, help="Saltbaker: start stage (0 = the real fight)")
    ap.add_argument("--live", action="store_true", help="Saltbaker: start the moment --stage begins (plugin >= 0.3.11)")
    ap.add_argument("--hp", type=int, default=0, help="Saltbaker: player HP (0 = the game's own)")
    # Saltbaker rewards recorded with the steps (defaults: the env's). Match the training runs' settings when
    # the fights are world-model data (rounds 3-5: --hit-penalty 3 --alive-bonus 0.005 --parry-bonus 1).
    ap.add_argument("--hit-penalty", type=float, default=None)
    ap.add_argument("--alive-bonus", type=float, default=None)
    ap.add_argument("--parry-bonus", type=float, default=None)
    ap.add_argument("--policy", action="append", required=True,
                    help="checkpoint path, or 'random'; repeat to alternate between several")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--name", default=None, help="data/<name>/ (default collect_<time>)")
    ap.add_argument("--greedy", action="store_true", help="most likely action instead of sampling")
    ap.add_argument("--epsilon", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--ports", default=None,
                    help="several games at once, e.g. 50555-50558: one process per game, episodes split between them")
    ap.add_argument("--pin", action="store_true", help="one game: pin it and this process to one CPU block")
    ap.add_argument("--pin-mask", default=None, help=argparse.SUPPRESS)   # set by --ports for each game
    ap.add_argument("--tag", default=None, help=argparse.SUPPRESS)        # file name tag (port) set by --ports
    ap.add_argument("--ep-offset", type=int, default=0, help=argparse.SUPPRESS)  # keeps policies alternating
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=None, help="episode time limit (Goopy 180, Saltbaker 300)")
    ap.add_argument("--render", action="store_true", help="draw the game (about 2.5x slower)")
    ap.add_argument("--transport", choices=["auto", "shm", "tcp"], default="auto")
    ap.add_argument("--no-enter", action="store_true",
                    help="Saltbaker: do not send a game that is not in the fight there (plugin >= 0.3.12 does it)")
    ap.add_argument("--enter-slot", type=int, default=2, help="save slot (0-2) a game is sent into the fight with")
    ap.add_argument("--enter-mode", type=int, default=1, choices=[0, 1, 2],
                    help="difficulty a game is sent into the fight on: 0 Simple, 1 Regular, 2 Expert")
    args = ap.parse_args()
    if args.ports is not None and args.env != "toy":
        from cuphead_rl.affinity import parse_ports
        ports = parse_ports(args.ports)
        if len(ports) > 1:
            return run_parallel(args, ports)
        args.port = ports[0]
    if args.env != "toy" and (args.pin_mask or args.pin):
        from cuphead_rl.affinity import blocks, pin_pair
        pin_pair(args.port, int(args.pin_mask, 16) if args.pin_mask else blocks(1)[0])
    import torch
    torch.set_num_threads(1)  # one observation at a time: extra threads only spin

    policies = []
    for p in args.policy:
        if p == "random":
            policies.append(("random", None))
        else:
            policies.append((str(Path(p)), load_policy(Path(p))))
    rules = {}  # Saltbaker: each checkpoint plays by the button rules its run trained with
    if args.env == "saltbaker":
        from cuphead_rl.salt_env import button_rules_for
        rules = {label: button_rules_for(label) for label, pol in policies if pol is not None}
    rng = np.random.default_rng(args.seed)

    name = args.name or f"{'toy' if args.env == 'toy' else 'collect'}_{time.strftime('%Y%m%d_%H%M%S')}"
    salt = args.env == "saltbaker"
    max_seconds = args.max_seconds or (300.0 if salt else 180.0)
    if args.env == "toy":
        from cuphead_rl.toy_env import ToyGoopyEnv
        env, how = ToyGoopyEnv(), "the toy env"
    else:
        client = CupheadClient(port=args.port, transport=args.transport)
        fight = "Saltbaker fight as Ms. Chalice" if salt else "Goopy fight"
        where = f" (port {args.port})" if args.tag else ""
        try:
            o = train_envs.enter_fight(client, client.observe(), salt, not args.no_enter, args.enter_slot,
                                       args.enter_mode, where)
        except train_envs.EnterRefused as e:
            client.close()
            raise SystemExit(str(e))
        if o is None:
            client.close()
            raise SystemExit(f"the game is not in the {fight}: start Cuphead, enter the fight, run again")
        if salt:
            from cuphead_rl.salt_env import N_STAGES, CupheadSaltbakerEnv
            probs = [1.0 if k == args.stage else 0.0 for k in range(N_STAGES)]
            rew = {k: getattr(args, k) for k in ("hit_penalty", "alive_bonus", "parry_bonus")
                   if getattr(args, k) is not None}
            env = CupheadSaltbakerEnv(port=args.port, frame_skip=args.frame_skip, max_seconds=max_seconds,
                                      render_game=args.render, hide_ui=not args.render, client=client,
                                      stage_probs=probs, start_hp=args.hp, live_starts=float(args.live), **rew)
        else:
            env = CupheadGoopyEnv(port=args.port, frame_skip=args.frame_skip, max_seconds=max_seconds,
                                  render_game=args.render, hide_ui=not args.render, client=client)
        how = f"the game over {client.transport}"
    meta = {"env": args.env, "greedy": args.greedy, "epsilon": args.epsilon}
    if salt:
        meta.update(stage=args.stage, hp=args.hp)
    prefix = f"{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}" if args.tag else None
    env = EpisodeRecorder(env, ROOT / "data" / name, source="policy", prefix=prefix, meta=meta)
    nvec = np.asarray(env.action_space.nvec)
    print(f"collecting from {how} into {env.out_dir}", flush=True)

    t0 = time.perf_counter()
    results: dict[str, list] = {label: [] for label, _ in policies}
    try:
        for ep in range(args.episodes):
            label, policy = policies[(ep + args.ep_offset) % len(policies)]
            env.source = "random" if policy is None else "policy"
            env.meta["policy"] = label
            if salt:
                r = rules.get(label, {"always_shoot": False, "no_lock": False})
                env.set_button_rules(**r)
                env.meta["button_rules"] = r
            obs, info = env.reset(seed=args.seed + ep) if args.env == "toy" else env.reset()
            if policy is not None:
                policy.reset()
            done, steps, ret = False, 0, 0.0
            while not done:
                a = None if policy is None else policy.act(obs, rng, args.greedy,
                                                           raw=getattr(env.unwrapped, "_raw", None))
                if a is None or rng.random() < args.epsilon:
                    a = rng.integers(nvec)
                    if policy is not None:
                        policy.set_last_action(a)  # a Dreamer agent tracks what was really pressed
                obs, r, term, trunc, info = env.step(a)
                steps += 1
                ret += r
                done = term or trunc
            results[label].append((ret, info["boss_hp_frac"], bool(info["won"]), info["phase"], steps))
            print(f"ep {ep + 1}/{args.episodes} [{Path(label).parent.name or label}] {steps} steps, "
                  f"return {ret:.2f}, boss hp {info['boss_hp_frac']:.0%}, phase {info['phase']}, "
                  f"{'WON' if info['won'] else 'lost'}", flush=True)
    except KeyboardInterrupt:
        print("stopped")
    except (BridgeError, OSError) as e:
        print(f"lost the game ({type(e).__name__}: {e})")
    finally:
        try:
            env.close()
        except Exception:
            pass
    dt = time.perf_counter() - t0
    summarize(results)
    print(f"saved {env.saved_episodes} episodes, {env.saved_steps} steps, "
          f"{env.saved_bytes / 1e6:.1f} MB in {dt:.0f}s -> {env.out_dir}", flush=True)
    if args.tag:  # a game of a --ports run: hand the numbers to the parent process
        print("RESULTS_JSON " + json.dumps({"results": results, "episodes": env.saved_episodes,
                                            "steps": env.saved_steps, "bytes": env.saved_bytes,
                                            "out_dir": str(env.out_dir)}, default=float), flush=True)


def summarize(results: dict) -> None:
    for label, rows in results.items():
        if rows:
            r = np.asarray([x[:2] for x in rows], float)
            print(f"{label}: {len(rows)} episodes, return {r[:, 0].mean():.2f}, boss hp left {r[:, 1].mean():.0%} "
                  f"(best {r[:, 1].min():.0%}), wins {sum(bool(x[2]) for x in rows)}, "
                  f"reached phase 1+ in {sum(x[3] >= 1 for x in rows)}")


def run_parallel(args, ports: list[int]) -> None:
    """One collect_data process per game; each gets its share of the episodes and its own CPU block."""
    from cuphead_rl.affinity import blocks, describe
    name = args.name or f"collect_{time.strftime('%Y%m%d_%H%M%S')}"
    n = len(ports)
    share = [args.episodes // n + (1 if i < args.episodes % n else 0) for i in range(n)]
    masks = blocks(n)
    procs, outs = [], [None] * n
    t0 = time.perf_counter()
    offset = 0
    for i, port in enumerate(ports):
        if share[i] == 0:
            continue
        cmd = [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:] + [
            "--ports", str(port), "--port", str(port), "--episodes", str(share[i]), "--name", name,
            "--seed", str(args.seed + 7919 * i), "--pin-mask", f"{masks[i]:x}", "--tag", f"p{port}",
            "--ep-offset", str(args.ep_offset + offset)]
        offset += share[i]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             encoding="utf-8", errors="replace")
        print(f"[p{port}] {share[i]} episodes on CPUs {describe(masks[i])}", flush=True)

        def pump(p=p, i=i, port=port):
            for line in p.stdout:
                if line.startswith("RESULTS_JSON "):
                    outs[i] = json.loads(line[len("RESULTS_JSON "):])
                else:
                    print(f"[p{port}] {line}", end="", flush=True)

        th = threading.Thread(target=pump, daemon=True)
        th.start()
        procs.append((port, p, th))
    try:
        for _, p, _ in procs:
            p.wait()
    except KeyboardInterrupt:  # the children got Ctrl+C too; let them save and finish
        for _, p, _ in procs:
            p.wait()
    for _, _, th in procs:
        th.join(timeout=5)
    dt = time.perf_counter() - t0
    results: dict[str, list] = {}
    eps = steps = nbytes = 0
    for port, p, _ in procs:
        i = ports.index(port)
        if outs[i] is None:
            print(f"[p{port}] finished without results (exit code {p.returncode})")
            continue
        for label, rows in outs[i]["results"].items():
            results.setdefault(label, []).extend(rows)
        eps, steps, nbytes = eps + outs[i]["episodes"], steps + outs[i]["steps"], nbytes + outs[i]["bytes"]
    print(f"===== all {n} games =====")
    summarize(results)
    print(f"saved {eps} episodes, {steps} steps, {nbytes / 1e6:.1f} MB in {dt:.0f}s "
          f"({steps / max(dt, 1e-9):.0f} steps/s) -> {ROOT / 'data' / name}")


if __name__ == "__main__":
    main()
