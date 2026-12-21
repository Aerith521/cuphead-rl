"""Train PPO on the Goopy Le Grande fight, the Saltbaker fight (DLC, as Ms. Chalice), or the toy stand-in.

    uv run python scripts/train_ppo.py --run-name goopy_ppo_v1            # real game, render off
    uv run python scripts/train_ppo.py --env toy --total-steps 100000     # no game needed
    uv run python scripts/train_ppo.py --run-name goopy_ppo_v1 --resume runs/goopy_ppo_v1/latest.pt
    # start from the imitation policy, keep imitating the demos for a while (pass the same flags on --resume)
    uv run python scripts/train_ppo.py --run-name goopy_ppo_bc_v1 --init runs/bc_v1/bc.pt --bc-data demos \
        --bc-coef 1 --bc-decay-steps 300000 --critic-warmup 10 --ent-coef 0.001 --lr 1e-4 --total-steps 500000
    # Saltbaker, no demos: each episode starts at a random stage with 9 HP, falling to 4 HP over 1.5M steps
    uv run python scripts/train_ppo.py --env saltbaker --run-name salt_ppo_v1         --stage-probs 1,1,1,1 --hp-start 9 --hp-end 4 --hp-anneal-steps 1500000 --total-steps 3000000
    # Saltbaker round 2: each start stage's HP adapts to its clear rate (cuphead_rl/salt_curriculum.py),
    # stages 1-2 practised more and paid for staying alive, network carried over from round 1
    uv run python scripts/train_ppo.py --env saltbaker --run-name salt_ppo_v2 --init runs/salt_ppo_v1/latest.pt         --critic-warmup 5 --stage-probs 3,3,1,2 --hp-adaptive --hp-init 9,9,4,5 --hit-penalty 3         --alive-bonus 0.005 --total-steps 3000000

    # several games at once (scripts/launch_games.ps1 starts them; enter the fight in each window first):
    # one worker process per game, each pinned with its game to its own CPU block; same flags otherwise
    uv run python scripts/train_ppo.py --env saltbaker --run-name salt_ppo_v7 --ports 50555-50558 ...

Progress: runs/<name>/episodes.csv, TensorBoard (uv run tensorboard --logdir runs), console lines.
Every finished game episode is also saved step by step to data/<name>/ (for world-model and imitation
learning; at most 1.2 KB per step before compression); --no-save-data turns that off.
If the game exits mid-run, progress is saved and the script waits for the game to come back
(restart Cuphead, enter the same fight) and continues; --no-wait turns that off.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cuphead_rl import train_envs
from cuphead_rl.client import BridgeError
from cuphead_rl.ppo import PPOConfig, train

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["game", "saltbaker", "toy"], default="game",
                    help="game = Goopy Le Grande, saltbaker = Chef Saltbaker as Ms. Chalice (plugin 0.3.1+)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", type=Path, default=None)
    # Saltbaker safety shield (cuphead_rl/danger.py): a danger model replaces risky actions while training
    ap.add_argument("--shield", type=Path, default=None,
                    help="MLP danger model (runs/danger_v1/danger.pt) or heatmap (runs/dmap_v1/danger_map.pt)")
    ap.add_argument("--shield-motion", type=Path, default=Path("runs/motion_v1/motion.pt"),
                    help="heatmap shield: the player motion model")
    ap.add_argument("--shield-tau", type=float, default=None,
                    help="replace the action if its risk is above this (default 0.25 MLP, 0.3 heatmap)")
    ap.add_argument("--shield-margin", type=float, default=None,
                    help="... and an alternative is safer by this much (default 0.1 MLP, 0.15 heatmap)")
    ap.add_argument("--shield-horizon", type=int, default=6, help="risk = hit within this many steps")
    ap.add_argument("--s2-shield", action="store_true",
                    help="Saltbaker stage 2: cuphead_rl/s2_shield.S2Shield decides instead of the heatmap shield "
                         "(the game's attack and movement rules); needs --shield with a heatmap for the other stages")
    ap.add_argument("--s1-shield", action="store_true",
                    help="Saltbaker stage 1: the same rule shield decides stage 1 too, with cuphead_rl/s1_predict "
                         "(alone or with --s2-shield; the --s2-horizon/-margin/-teacher/... options then apply to it)")
    ap.add_argument("--s3-shield", action="store_true",
                    help="Saltbaker stage 3: the same rule shield decides stage 3 too, with cuphead_rl/s3_predict "
                         "(the bouncing body, the cutter wheels, the turrets' parting shots)")
    ap.add_argument("--s4-shield", action="store_true",
                    help="Saltbaker stage 4: the same rule shield decides the last stage too, with cuphead_rl/s4_rules "
                         "(her movement on the sinking platforms, the pit, the pillars, the heart; touching the pink "
                         "heart with the parry dash is a parry, not a hit)")
    ap.add_argument("--s2-horizon", type=int, default=9, help="--s2-shield: steps it looks ahead")
    ap.add_argument("--s2-margin", type=float, default=8.0, help="--s2-shield: px from a hurt area that counts as a hit")
    ap.add_argument("--s2-teacher", type=float, default=0.0,
                    help="--s2-shield as a teacher: weight of minus the log-probability the policy gives the movement "
                         "sets that leave a way out (S2Shield.safe_moves), on vulnerable stage-2 steps where some do not")
    ap.add_argument("--s2-teacher-decay", type=int, default=0,
                    help="--s2-teacher fades linearly to 0 over this many env steps (0 = never fades)")
    ap.add_argument("--s2-doom-penalty", type=float, default=0.0,
                    help="--s2-shield: reward lost on each stage-2 step whose own buttons leave no way out (charged "
                         "at the mistake; ~0.7 = a hit penalty of 3 x the 0.22 hits one intervention saved in s2_spec_v3)")
    ap.add_argument("--s2-room", type=float, default=0.0,
                    help="--s2-shield: potential-based reward, phi = -c x share of the 24 movement sets with no way out")
    ap.add_argument("--s2-fade-steps", type=int, default=0,
                    help="--s2-shield: the chance it steps in on a doomed step falls linearly from 1 to "
                         "--s2-fade-end over this many env steps (0 = always steps in)")
    ap.add_argument("--s2-fade-end", type=float, default=0.0, help="--s2-fade-steps: the chance at the end")
    ap.add_argument("--shield-penalty", type=float, default=0.1, help="reward lost each time the shield steps in")
    ap.add_argument("--shield-blocked-cost", type=float, default=0.0,
                    help="also lose this x (risk of the policy's action - risk of the shield's), the expected "
                         "damage blocked; set it to --hit-penalty (and --shield-penalty 0) to charge exactly that")
    ap.add_argument("--shield-device", default="cpu", help="heatmap shield: where the heatmap runs (cpu or cuda)")
    ap.add_argument("--pit-features", action="store_true",
                    help="also append map_shield.pit_features (pit line, platform motion) after the danger "
                         "features; resuming a run without them widens its network with zero weights")
    ap.add_argument("--landing-features", action="store_true",
                    help="Saltbaker stage 4: also append platforms.landing_features (where 9 ways of moving over "
                         "the next second land: which platform, how much higher, or the pit) after the pit features; "
                         "a --init network without them gets them at zero weight")
    ap.add_argument("--climb-reward", type=float, default=0.0,
                    help="Saltbaker stage 4: potential-based reward for height above the pit line "
                         "(map_shield.climb_potential; needs the heatmap shield)")
    ap.add_argument("--map-features", action="store_true",
                    help="heatmap shield: also give the policy the danger features (map_shield.N_FEAT inputs)")
    ap.add_argument("--shield-bc", type=float, default=0.0,
                    help="heatmap shield: weight of imitating the shield's buttons where it replaced the action")
    ap.add_argument("--hp-init-from", type=Path, default=None,
                    help="--hp-adaptive: take the first HP per stage from this curriculum.json (e.g. the last run's)")
    ap.add_argument("--init", type=Path, default=None, help="start from this network (e.g. runs/bc_v1/bc.pt)")
    ap.add_argument("--bc-data", nargs="+", default=None, help="demo folders for the imitation loss (--bc-coef)")
    ap.add_argument("--bc-arrays", type=Path, default=None,
                    help="demo (X, Y) arrays in one .npz for the imitation loss, e.g. from scripts/make_teacher_data.py")
    ap.add_argument("--bc-heads", default="", help="imitate only these action heads, e.g. 1,5 (default all)")
    ap.add_argument("--shield-pg-skip", action="store_true",
                    help="leave the steps where the shield replaced the action out of the policy-gradient term")
    ap.add_argument("--snapshot-minutes", type=float, default=0.0,
                    help="also keep a copy of the network, runs/<run>/snap_MMDD_HHMM.pt, this often (0 = never)")
    ap.add_argument("--stop-at", default=None,
                    help="finish (and save) at this local time, 'YYYY-MM-DD HH:MM'; stops before --total-steps if earlier")
    # game
    ap.add_argument("--port", type=int, default=50555)
    ap.add_argument("--ports", default=None,
                    help="several games at once, e.g. 50555-50558 (one worker process per game; a game that "
                         "goes away is waited for while the others go on)")
    ap.add_argument("--pin", action="store_true",
                    help="one game: pin it and this process to one CPU block (~20%% faster on a 2-CCD Ryzen)")
    ap.add_argument("--no-pin", action="store_true", help="several games: leave CPU placement to Windows")
    ap.add_argument("--pin-slots", default=None,
                    help="'N:K': several runs sharing the machine: pin this run's games to CPU blocks K, K+1, ... of "
                         "the N blocks for N games (e.g. 8:2 for the second pair of 8 games), or 'N:i,j,...': blocks "
                         "i, j, ... in the order of --ports; default: blocks for this run's games alone")
    ap.add_argument("--render", action="store_true", help="draw the game while training (about 2.5x slower)")
    ap.add_argument("--show-ui", action="store_true", help="keep UI canvases on while render is off")
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=None, help="episode time limit (Goopy 180, Saltbaker 300)")
    # Saltbaker curriculum (plugin practice knobs; evaluation always uses stage 0 and the game's own HP)
    ap.add_argument("--stage-probs", default="1,1,1,1", help="weights for starting at stage 0,1,2,3")
    ap.add_argument("--hp-start", type=int, default=9, help="player HP at the start of training (0 = game default)")
    ap.add_argument("--hp-end", type=int, default=4, help="player HP once --hp-anneal-steps have passed")
    ap.add_argument("--hp-anneal-steps", type=int, default=0, help="0 = keep --hp-start for the whole run")
    ap.add_argument("--settle", type=float, default=0.0, help="seconds per skipped stage transition (0 = plugin's 10)")
    ap.add_argument("--live-starts", type=float, default=0.0,
                    help="fraction of later-stage starts that begin the moment the stage begins, so its opening "
                         "(stage 4: the floor collapsing) is played; the rest start 10 s later (plugin >= 0.3.11)")
    ap.add_argument("--chaser-s4", action="store_true",
                    help="Saltbaker: fight the last stage with Chaser, the save slot's secondary weapon "
                         "(plugin >= 0.3.13 switches when that stage begins; older plugins keep Crackshot)")
    ap.add_argument("--reset-speed", type=int, default=4,
                    help="Saltbaker: game time per frame while resetting, in 1/60 s (1 = as before; plugin >= 0.3.4)")
    ap.add_argument("--hp-adaptive", action="store_true",
                    help="per start stage HP that follows that stage's clear rate (replaces --hp-start/-end)")
    ap.add_argument("--hp-init", default="9,9,4,5", help="--hp-adaptive: first HP for start stages 1,2,3,4")
    ap.add_argument("--hp-min", type=int, default=4, help="--hp-adaptive: lowest HP (the game's own is 4)")
    ap.add_argument("--hp-max", type=int, default=20, help="--hp-adaptive: highest HP")
    ap.add_argument("--hp-block", type=int, default=40, help="--hp-adaptive: episodes per stage between HP changes")
    ap.add_argument("--hp-lower-at", type=float, default=0.5, help="--hp-adaptive: clear rate that removes 1 HP")
    ap.add_argument("--hp-raise-below", type=float, default=0.15, help="--hp-adaptive: clear rate that adds 1 HP")
    ap.add_argument("--hit-penalty", type=float, default=2.0, help="Saltbaker: reward per HP lost (negated)")
    ap.add_argument("--hit-penalty-stages", default=None,
                    help="Saltbaker: one hit penalty per boss stage, e.g. 6,6,6,3 (replaces --hit-penalty)")
    ap.add_argument("--hp-choices", default=None,
                    help="Saltbaker: resets at a start stage draw the HP from a list, e.g. '4:1,2,2,3' (stage from 1; "
                         "repeat a value to weight it); overrides --hp-start / the HP curriculum for that stage")
    ap.add_argument("--end-after-stage", type=int, default=None,
                    help="Saltbaker: end the episode the moment the fight goes past this stage (from 1), e.g. 2 for a "
                         "stage-2 specialist trained with --stage-probs 0,1,0,0")
    ap.add_argument("--clear-hp-bonus", default=None,
                    help="Saltbaker: reward on a stage clear by the HP left then, one value per HP from 0, e.g. "
                         "20 x the full-fight win rate after entering the next stage with that HP")
    ap.add_argument("--clear-hp-bonus-stage", type=int, default=None,
                    help="Saltbaker: pay --clear-hp-bonus only when this stage (from 1) is cleared, e.g. 3 for the HP "
                         "taken into stage 4; default every clear")
    ap.add_argument("--death-penalty", type=float, default=0.0, help="Saltbaker: reward subtracted on death")
    ap.add_argument("--dash-cost", type=float, default=0.0,
                    help="Saltbaker: reward subtracted each time a dash (not a roll) starts")
    ap.add_argument("--proximity", default=None,
                    help="Saltbaker: 'c,G': potential shaping -c*max(0, 1-gap/G) for the gap (px) to the nearest "
                         "damaging hazard, e.g. 2,120")
    ap.add_argument("--alive-bonus", type=float, default=0.0, help="Saltbaker: reward per step alive in stages 1-2")
    ap.add_argument("--always-shoot", action="store_true", help="Saltbaker: hold shoot whatever the policy picks")
    ap.add_argument("--no-lock", action="store_true", help="Saltbaker: never press lock (stand still and aim)")
    ap.add_argument("--parry-bonus", type=float, default=0.0, help="Saltbaker: reward per successful parry")
    ap.add_argument("--transport", choices=["auto", "shm", "tcp"], default="auto")
    ap.add_argument("--no-enter", action="store_true",
                    help="Saltbaker: do not send a game that is not in the fight there (plugin >= 0.3.12 does it)")
    ap.add_argument("--enter-slot", type=int, default=2, help="save slot (0-2) a game is sent into the fight with")
    ap.add_argument("--enter-mode", type=int, default=1, choices=[0, 1, 2],
                    help="difficulty a game is sent into the fight on: 0 Simple, 1 Regular, 2 Expert")
    ap.add_argument("--no-wait", action="store_true", help="exit instead of waiting when the game goes away")
    ap.add_argument("--no-save-data", action="store_true", help="do not save episode data to data/<run-name>/")
    # PPO
    d = PPOConfig()
    for name in ("total_steps", "anneal_steps", "rollout", "epochs", "minibatch", "hidden", "seed", "threads",
                 "save_every", "critic_warmup", "bc_decay_steps", "bc_batch"):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    for name in ("lr", "gamma", "gae_lambda", "clip", "ent_coef", "vf_coef", "target_kl", "bc_coef"):
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(d, name))
    ap.add_argument("--hit-cut", action="store_true",
                    help="a hit ends the value horizon (no return past it; the game goes on): the critic learns "
                         "damage until the next hit (OC-STORM). Pair with a small or zero --hit-penalty")
    ap.add_argument("--no-norm-reward", action="store_true")
    ap.add_argument("--no-anneal-lr", action="store_true")
    args = ap.parse_args()

    cfg = PPOConfig.from_dict(vars(args))
    cfg.norm_reward = not args.no_norm_reward
    cfg.anneal_lr = not args.no_anneal_lr
    cfg.bc_heads = tuple(int(h) for h in args.bc_heads.split(",") if h.strip())
    cfg.shield_pg_skip = args.shield_pg_skip
    cfg.teacher_coef, cfg.teacher_decay_steps = args.s2_teacher, args.s2_teacher_decay
    if args.stop_at:
        cfg.stop_at = time.mktime(time.strptime(args.stop_at.replace("T", " "), "%Y-%m-%d %H:%M"))
        print(f"stops at {args.stop_at} (or at {cfg.total_steps} steps if that comes first)")

    name = args.run_name or f"{args.env}_ppo_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "runs" / name
    print(f"run dir: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    args_file = run_dir / ("args.json" if args.resume is None else f"args_resume_{time.strftime('%Y%m%d_%H%M%S')}.json")
    args_file.write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                    indent=1), encoding="utf-8")
    log = lambda m: print(m, flush=True)  # noqa: E731
    demos = None
    if args.bc_data:
        from cuphead_rl.dataset import bc_arrays, load_specs
        demos = bc_arrays(load_specs(args.bc_data)[0])
    if args.bc_arrays:
        import numpy as np
        z = np.load(args.bc_arrays)
        demos = (z["X"].astype(np.float32), z["Y"].astype(np.int64))
        if "M" in z:  # per-step head mask (scripts/merge_bc.py)
            demos = demos + (z["M"].astype(np.float32),)
        print(f"imitation data: {len(demos[0])} steps x {demos[0].shape[1]} inputs from {args.bc_arrays}"
              + (", heads per step (M)" if "M" in z else f", heads {cfg.bc_heads}" if cfg.bc_heads else ""))
    if args.resume is None and args.init is not None:
        kw = {"init": args.init}
        if args.env == "saltbaker":  # an older network with fewer inputs can start a new run
            import torch
            from cuphead_rl.salt_env import OBS_DIM, OBS_DIM_V1, v1_columns
            old = torch.load(args.init, map_location="cpu", weights_only=False).get("obs_dim")
            if old == OBS_DIM_V1:      # rounds 1-3: no hazard velocities
                kw["init_columns"] = v1_columns()
            elif old == OBS_DIM:       # rounds 4-5: no danger features
                kw["init_columns"] = list(range(OBS_DIM))
            elif args.landing_features and old is not None and old < OBS_DIM + 92 + 5 + 36:  # rounds 6-7: no landing map
                kw["init_columns"] = list(range(old))
    else:
        kw = {}
    if args.resume is not None and args.pit_features:   # a round 6 run from before the pit inputs
        from cuphead_rl.map_shield import N_FEAT
        from cuphead_rl.salt_env import OBS_DIM
        kw["resume_columns"] = list(range(OBS_DIM + N_FEAT))

    if args.env == "toy":
        from cuphead_rl.toy_env import ToyGoopyEnv
        print("done:", train(ToyGoopyEnv(), cfg, run_dir, resume=args.resume, log=log, demos=demos, **kw))
        return

    from cuphead_rl import CupheadGoopyEnv
    from cuphead_rl.dataset import EpisodeRecorder
    from cuphead_rl.salt_env import CupheadSaltbakerEnv

    salt = args.env == "saltbaker"
    fight = "Saltbaker fight as Ms. Chalice" if salt else "Goopy fight"
    max_seconds = args.max_seconds or (300.0 if salt else 180.0)
    stage_probs = [float(x) for x in args.stage_probs.split(",")]
    on_reset = None
    if salt and args.hp_adaptive:
        from cuphead_rl.salt_curriculum import StageCurriculum
        hp_init = [int(x) for x in args.hp_init.split(",")]
        if args.hp_init_from is not None and args.resume is None:
            hp_init = [int(x) for x in json.loads(Path(args.hp_init_from).read_text(encoding="utf-8"))["hp"]]
            print(f"first HP per stage from {args.hp_init_from}: {hp_init}")
        cur = StageCurriculum(hp_init, hp_min=args.hp_min, hp_max=args.hp_max,
                              block=args.hp_block, lower_at=args.hp_lower_at, raise_below=args.hp_raise_below)
        cur_path = run_dir / "curriculum.json"
        if args.resume is not None and cur.load(cur_path):
            print(f"curriculum resumed from {cur_path}: {cur.summary()}")
        else:
            print(f"adaptive HP per start stage: {cur.summary()}")
        seen = [None]

        def on_reset(env, step):  # noqa: F811
            res = getattr(env, "episode_result", None)
            if res is not None and res is not seen[0]:
                seen[0] = res
                if res["stage"] == res["asked_stage"]:
                    msg = cur.record(res["stage"], res["hp"], res["cleared"], step)
                    if msg:
                        print(f"curriculum @ {step}: {msg} | now {cur.summary()}", flush=True)
                run_dir.mkdir(parents=True, exist_ok=True)
                cur.save(cur_path)
            env.set_curriculum(start_hp=cur.hp)
    elif salt:
        def on_reset(env, step):  # noqa: F811
            if args.hp_anneal_steps > 0:
                f = min(step / args.hp_anneal_steps, 1.0)
                hp = int(round(args.hp_start + (args.hp_end - args.hp_start) * f))
            else:
                hp = args.hp_start
            env.set_curriculum(start_hp=hp)
    if args.s2_fade_steps > 0:
        if not (salt and (args.s2_shield or args.s1_shield or args.s3_shield or args.s4_shield)):
            raise SystemExit("--s2-fade-steps needs --env saltbaker and --s2-shield or --s1-shield")
        inner_reset = on_reset

        def on_reset(env, step):  # noqa: F811
            if inner_reset is not None:
                inner_reset(env, step)
            f = min(step / args.s2_fade_steps, 1.0)
            env.set_curriculum(s2_intervene=1.0 + (args.s2_fade_end - 1.0) * f)
        print(f"the rule shield steps in on doomed steps with a chance falling from 1 to {args.s2_fade_end} "
              f"over {args.s2_fade_steps} steps")

    data_dir = ROOT / "data" / name
    if not args.no_save_data:
        print(f"episode data: {data_dir}")

    opts = dict(vars(args), salt=salt, max_seconds=max_seconds, stage_probs_list=stage_probs,
                data_dir=None if args.no_save_data else data_dir, run_name=name)
    only = lambda resume: ((lambda k: k == "resume_columns") if resume else (lambda k: k != "resume_columns"))  # noqa: E731

    from cuphead_rl.affinity import blocks, parse_ports, pin_pair
    ports = parse_ports(args.ports) if args.ports else [args.port]
    if len(ports) > 1:
        from functools import partial
        from cuphead_rl.vec_env import EnvPool
        masks = None if args.no_pin else blocks(len(ports))
        if masks is not None and args.pin_slots:
            n_all, which = args.pin_slots.split(":")
            idx = [int(x) for x in which.split(",")]
            every = blocks(int(n_all))
            masks = every[idx[0]:idx[0] + len(ports)] if len(idx) == 1 else [every[i] for i in idx]
            assert len(masks) == len(ports), f"--pin-slots {args.pin_slots}: not enough blocks for {len(ports)} games"
        pool = EnvPool([partial(train_envs.connect, opts, port, True, f"p{port}") for port in ports], ports,
                       masks, log=log)
        try:
            result = train(pool, cfg, run_dir, resume=args.resume, log=log, demos=demos, on_reset=on_reset,
                           **{k: v for k, v in kw.items() if only(args.resume)(k)})
            print("done:", result)
        finally:
            pool.close()
        return
    args.port = ports[0]

    def connect(wait: bool):
        env = train_envs.connect(opts, args.port, wait, log=log)
        if args.pin:
            pin_pair(args.port, blocks(1)[0], log=log)
        return env

    resume = args.resume
    env = connect(wait=False)
    while True:
        try:
            result = train(env, cfg, run_dir, resume=resume, log=log, demos=demos, on_reset=on_reset,
                           **{k: v for k, v in kw.items() if only(resume)(k)})
            print("done:", result)
            break
        except (BridgeError, OSError) as e:
            if args.no_wait:
                raise
            print(f"lost the game ({type(e).__name__}: {e}); progress saved, will continue when it is back",
                  flush=True)
            resume = run_dir / "latest.pt"
            try:
                env.close()
            except Exception:
                pass
            time.sleep(10)  # let a closing game finish exiting
            env = connect(wait=True)
    env.close()


if __name__ == "__main__":
    main()
