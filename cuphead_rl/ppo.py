"""PPO (clipped objective, GAE) for lockstep environments with a MultiDiscrete action space.

train() takes one env, or an EnvPool (cuphead_rl/vec_env.py) of several games played side by side:
each game gets its next action as soon as its last step is back, so the games never wait for each
other; GAE runs over each game's own steps. While the network updates, the games simply wait
(lockstep), which costs wall-clock time but no game time. The log reports how the time splits between
collecting and updating.
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

torch.distributions.Distribution.set_default_validate_args(False)  # ~3x faster per-step sampling


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000
    rollout: int = 2048          # env steps per update (2048 x 4 frames = 2.3 game-minutes)
    epochs: int = 10
    minibatch: int = 256
    lr: float = 3e-4
    anneal_lr: bool = True
    anneal_steps: int = 0        # lr decays linearly to 5% over this many env steps (0 = over total_steps); lets
                                 # a run end by stop_at with a large total_steps and still reach the low lr
    gamma: float = 0.99          # one step = 4 frames = 1/15 s, so the horizon is ~7 s
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03      # stop the epoch loop early when the policy moves too far
    norm_reward: bool = True
    # a hit ends the value horizon (OC-STORM, ICLR 2026, appendix E.5): on a step whose info has hits_taken > 0
    # the return and GAE do not bootstrap past it, so the critic learns "damage until the next hit"; the game
    # goes on, the episode is not reset or logged. Pair with a small or zero hit penalty: losing everything
    # after the hit is already the cost. Potential shaping (proximity / room / climb) stays as is across a cut.
    hit_cut: bool = False
    hidden: int = 256
    seed: int = 0
    threads: int = 4             # leave the other cores to the game
    save_every: int = 5          # updates between checkpoints
    # starting from an imitation policy (train(..., init=bc.pt, demos=...))
    critic_warmup: int = 0       # first updates train only the value net, so a fresh critic does not wreck the actor
    bc_coef: float = 0.0         # weight of an extra imitation loss on the demos...
    bc_decay_steps: int = 0      # ...fading linearly to 0 over this many env steps (0 = never fades)
    bc_batch: int = 256
    bc_heads: tuple = ()         # imitate only these action heads (empty = all)
    # learning from a safety shield (map_shield.MapWrapper): where the shield replaced the policy's
    # action, an imitation loss on the buttons it pressed instead (only the heads it chooses)
    shield_bc: float = 0.0
    shield_bc_heads: tuple = (0, 1, 2, 4)
    # steps where the shield pressed other buttons than the policy picked: the policy's buttons were not
    # what happened, so leave those steps out of the policy-gradient term (they still train the critic,
    # and teach the shield's buttons through shield_bc)
    shield_pg_skip: bool = False
    # learning from the stage-2 shield as a teacher (map_shield.MapWrapper teacher=True): on steps whose info
    # has "teacher_safe" (which of the 24 movement sets leave a way out), minus the log of the probability the
    # policy gives the safe sets, so it moves its movement buttons onto them and is free among them
    teacher_coef: float = 0.0
    teacher_decay_steps: int = 0  # fading linearly to 0 over this many env steps (0 = never fades)
    stop_at: float = 0.0         # unix time: finish (and save) after the first update past it (0 = never)
    snapshot_minutes: float = 0.0  # also keep a copy snap_MMDD_HHMM.pt this often (0 = never)

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def lr_at(cfg: PPOConfig, step: int) -> float:
    """Learning rate of the update that starts at env step `step`: cfg.lr, or with anneal_lr cfg.lr decaying
    linearly to 5% of it over anneal_steps (0 = total_steps)."""
    if not cfg.anneal_lr:
        return cfg.lr
    frac = max(1.0 - step / (cfg.anneal_steps or cfg.total_steps), 0.05)
    return cfg.lr * frac


def compute_gae(segs, boot, rew: np.ndarray, val: np.ndarray, done: np.ndarray, n: int,
                gamma: float, lam: float) -> np.ndarray:
    """GAE advantages for buffer positions 0..n-1. segs: each game's (positions in order, obs after the last);
    boot: the value of that obs (0 when there is none). done[t] = 1 where nothing after step t counts
    (episode end, or a hit with hit_cut)."""
    adv = np.zeros(n, np.float32)
    for (positions, _), nv in zip(segs, boot):
        gae = 0.0
        for t in reversed(positions):
            nonterm = 1.0 - done[t]
            delta = rew[t] + gamma * nv * nonterm - val[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
            nv = val[t]
    return adv


def _layer(i: int, o: int, std: float = float(np.sqrt(2))) -> nn.Linear:
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


class Agent(nn.Module):
    """Separate actor and critic MLPs; one categorical head per action dimension."""

    def __init__(self, obs_dim: int, nvec, hidden: int = 256):
        super().__init__()
        self.nvec = [int(n) for n in nvec]
        self.critic = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, 1, 1.0))
        self.actor = nn.Sequential(
            _layer(obs_dim, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(),
            _layer(hidden, sum(self.nvec), 0.01))

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def dists(self, x: torch.Tensor) -> list[Categorical]:
        return [Categorical(logits=lg) for lg in self.actor(x).split(self.nvec, dim=-1)]

    def act(self, x: torch.Tensor, action: torch.Tensor | None = None):
        ds = self.dists(x)
        if action is None:
            action = torch.stack([d.sample() for d in ds], dim=-1)
        logp = torch.stack([d.log_prob(a) for d, a in zip(ds, action.unbind(-1))], dim=-1).sum(-1)
        ent = torch.stack([d.entropy() for d in ds], dim=-1).sum(-1)
        return action, logp, ent, self.value(x)

    def bc_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Imitation loss: cross-entropy of the demonstrated buttons, summed over action dimensions."""
        logits = self.actor(x).split(self.nvec, dim=-1)
        return sum(nn.functional.cross_entropy(lg, y[:, i]) for i, lg in enumerate(logits))

    def head_nll(self, x: torch.Tensor, y: torch.Tensor, heads) -> torch.Tensor:
        """Per sample: minus the log-probability of y's buttons on the given action heads."""
        logits = self.actor(x).split(self.nvec, dim=-1)
        return sum(nn.functional.cross_entropy(logits[i], y[:, i], reduction="none") for i in heads)

    def masked_nll(self, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Per sample: minus the log-probability of y's buttons on the heads where m (samples, heads) is 1,
        so each demo step can teach its own heads (e.g. movement from one teacher, EX from another)."""
        logits = self.actor(x).split(self.nvec, dim=-1)
        return sum(nn.functional.cross_entropy(logits[i], y[:, i], reduction="none") * m[:, i]
                   for i in range(len(logits)))

    def safe_set_nll(self, x: torch.Tensor, safe: torch.Tensor) -> torch.Tensor:
        """Per sample: minus the log-probability that the policy's movement buttons fall in the safe sets.
        safe (samples, 24) in s2_shield.plan_parts order (index horizontal*8 + down*4 + jump*2 + dash); vertical
        none and up (aim) move her the same, so both count as "not down"."""
        lg = self.actor(x).split(self.nvec, dim=-1)
        ph, pv, pj, pd = lg[0].softmax(-1), lg[1].softmax(-1), lg[2].softmax(-1), lg[4].softmax(-1)
        pdown = torch.stack([pv[:, 0] + pv[:, 1], pv[:, 2]], -1)
        joint = (ph[:, :, None, None, None] * pdown[:, None, :, None, None]
                 * pj[:, None, None, :, None] * pd[:, None, None, None, :]).reshape(len(x), 24)
        return -torch.log((joint * safe).sum(-1).clamp_min(1e-8))

    def greedy(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([d.probs.argmax(-1) for d in self.dists(x)], dim=-1)

    @torch.inference_mode()
    def policy_step(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
        """Samples one action for a single observation: (action, log-prob, value).
        Same distribution as act(), but sampled in numpy: building six torch Categoricals per step
        cost ~1.5 ms, about a fifth of a game step."""
        self._prep_sampling()
        x = torch.from_numpy(obs)[None]
        logits = self.actor(x)[0].numpy().astype(np.float64)
        v = float(self.critic(x)[0, 0])
        lg = np.where(self._valid, logits[self._idx], -np.inf)
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=1, keepdims=True)
        k = (np.cumsum(p, axis=1) < rng.random(len(self.nvec))[:, None]).sum(axis=1)
        k = np.minimum(k, self._nmax)
        logp = float(np.log(p[np.arange(len(self.nvec)), k]).sum())
        return k, logp, v

    def _prep_sampling(self) -> None:
        if not hasattr(self, "_idx"):
            h, m = len(self.nvec), max(self.nvec)
            self._idx = np.zeros((h, m), np.int64)
            self._valid = np.zeros((h, m), bool)
            off = 0
            for i, n in enumerate(self.nvec):
                self._idx[i, :n] = np.arange(off, off + n)
                self._valid[i, :n] = True
                off += n
            self._nmax = np.asarray(self.nvec) - 1

    @torch.inference_mode()
    def policy_step_batch(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """policy_step for a batch of observations [n, obs_dim]: actions [n, heads], log-probs [n], values [n]."""
        self._prep_sampling()
        x = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32))
        logits = self.actor(x).numpy().astype(np.float64)
        v = self.critic(x)[:, 0].numpy().astype(np.float32)
        lg = np.where(self._valid[None], logits[:, self._idx], -np.inf)
        lg -= lg.max(axis=2, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=2, keepdims=True)
        u = rng.random((len(x), len(self.nvec)))
        k = (np.cumsum(p, axis=2) < u[:, :, None]).sum(axis=2)
        k = np.minimum(k, self._nmax[None])
        logp = np.log(np.take_along_axis(p, k[:, :, None], axis=2)[:, :, 0]).sum(axis=1)
        return k.astype(np.int64), logp.astype(np.float32), v


class RunningMeanStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: float) -> None:
        self.count += 1.0
        d = x - self.mean
        self.mean += d / self.count
        self.var += (d * (x - self.mean) - self.var) / self.count


class RewardScaler:
    """Divides rewards by the running std of the discounted return (as gymnasium's NormalizeReward)."""

    def __init__(self, gamma: float):
        self.gamma, self.rms = gamma, RunningMeanStd()
        self.rets: dict[int, float] = {}  # running discounted return per game (one std for all)

    def __call__(self, r: float, done: bool, i: int = 0) -> float:
        ret = self.rets.get(i, 0.0) * self.gamma + r
        self.rms.update(ret)
        self.rets[i] = 0.0 if done else ret
        return r / float(np.sqrt(self.rms.var + 1e-8))

    def end(self, i: int = 0) -> None:
        """Game i's episode was cut off (the game went away)."""
        self.rets[i] = 0.0


class _Ep:
    """Running totals of one game's current episode."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.ret, self.len, self.hits, self.parries, self.shield, self.phase = 0.0, 0, 0.0, 0, 0, 0

    def add(self, r: float, info: dict) -> None:
        self.ret += r
        self.len += 1
        self.hits += info.get("hits_taken", 0.0)
        self.parries += info.get("parries", 0)
        self.shield += info.get("shielded", 0)
        self.phase = max(self.phase, info.get("phase", 0))


class _CurriculumProxy:
    """What the on_reset hook sees for one game of an EnvPool: the result of the episode that just ended
    (episode_result) and a set_curriculum() whose settings go to that game with its next reset."""

    def __init__(self):
        self.episode_result = None
        self._kw: dict = {}

    def set_curriculum(self, **kw) -> None:
        self._kw.update(kw)

    def take(self) -> dict:
        kw, self._kw = self._kw, {}
        return kw


class EpisodeLog:
    FIELDS = ["episode", "global_step", "wall_s", "return", "length", "boss_hp_frac", "won", "hits", "max_phase",
              "start_stage", "start_hp", "parries", "shielded"]

    def __init__(self, path: Path):
        new = not path.exists() or path.stat().st_size == 0
        fields = self.FIELDS
        if not new:  # keep the columns of a file written by an older version (resumed runs)
            with open(path, newline="", encoding="utf-8") as f:
                fields = next(csv.reader(f), None) or self.FIELDS
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def write(self, row: dict) -> None:
        self.w.writerow(row)
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def train(env, cfg: PPOConfig, run_dir: Path, resume: Path | None = None, log=print,
          init: Path | None = None, demos: tuple[np.ndarray, np.ndarray] | None = None,
          on_reset=None, init_columns=None, resume_columns=None) -> dict:
    """Runs PPO until cfg.total_steps env steps. Returns summary stats. Checkpoints go to run_dir.
    init: start from another checkpoint's network (e.g. a behaviour-cloning policy) with a fresh
    optimizer and step count. demos: (obs, actions) for the extra imitation loss (cfg.bc_coef).
    init_columns: when init's network takes fewer features than this env gives, where each of its
    features sits in this env's (e.g. salt_env.v1_columns()); the new inputs start with zero weight,
    so the network first acts exactly as before and learns to use them. resume_columns: the same for
    resume (step count, optimizer and reward scale kept; the optimizer's moments widened the same way)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(cfg.threads)

    obs_dim = int(env.observation_space.shape[0])
    nvec = np.asarray(env.action_space.nvec)
    agent = Agent(obs_dim, nvec, cfg.hidden)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    scaler = RewardScaler(cfg.gamma)
    st = {"global_step": 0, "update": 0, "episode": 0, "best": -1e9, "wall_s": 0.0}

    if resume is not None:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        old = int(ck.get("obs_dim", obs_dim))
        if old != obs_dim:
            if resume_columns is None or len(resume_columns) != old:
                raise ValueError(f"{resume} was made for {old} features, this env gives {obs_dim}")
            ck["agent"] = widen_inputs(ck["agent"], old, obs_dim, resume_columns)
            for s in ck["opt"]["state"].values():
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in s and s[k].ndim == 2 and s[k].shape[1] == old:
                        s[k] = widen_inputs({k: s[k]}, old, obs_dim, resume_columns)[k]
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        st.update(ck["state"])
        scaler.rms.mean, scaler.rms.var, scaler.rms.count = ck["reward_rms"]
        log(f"resumed from {resume} at step {st['global_step']}"
            + (f" ({old} -> {obs_dim} features, new inputs at zero weight)" if old != obs_dim else ""))
    elif init is not None:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        state = ck["agent"]
        widen = (ck["obs_dim"] != obs_dim and init_columns is not None and len(init_columns) == ck["obs_dim"])
        if (ck["obs_dim"] != obs_dim and not widen) or list(ck["nvec"]) != nvec.tolist():
            raise ValueError(f"{init} was made for obs {ck['obs_dim']} / actions {ck['nvec']}, "
                             f"this env has {obs_dim} / {nvec.tolist()}")
        if widen:
            state = widen_inputs(state, ck["obs_dim"], obs_dim, init_columns)
        agent.load_state_dict(state)
        log(f"started from the network in {init}"
            + (f" ({ck['obs_dim']} -> {obs_dim} features, new inputs at zero weight)" if widen else ""))
    DX = DY = DM = None
    if demos is not None and cfg.bc_coef > 0:
        DX, DY = torch.from_numpy(demos[0]), torch.from_numpy(demos[1])
        if len(demos) > 2 and demos[2] is not None:  # per-step head mask: overrides cfg.bc_heads
            DM = torch.from_numpy(demos[2]).float()
        log(f"imitation loss on {len(DX)} demo steps, weight {cfg.bc_coef}"
            + (f" fading to 0 by step {cfg.bc_decay_steps}" if cfg.bc_decay_steps else ""))
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(run_dir))
    except Exception:  # tensorboard missing: CSV + console only
        tb = None
    eplog = EpisodeLog(run_dir / "episodes.csv")

    def save(name: str) -> None:
        # Written to a temporary file, flushed to disk, then swapped in: a crash or power cut in the
        # middle of a save leaves the previous checkpoint intact instead of a half-written one.
        path = run_dir / name
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            torch.save({
                "agent": agent.state_dict(), "opt": opt.state_dict(), "cfg": asdict(cfg), "state": dict(st),
                "reward_rms": (scaler.rms.mean, scaler.rms.var, scaler.rms.count),
                "obs_dim": obs_dim, "nvec": nvec.tolist(),
            }, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    pool = env if hasattr(env, "poll") else None    # several games (vec_env.EnvPool)
    N = pool.num_envs if pool is not None else 1
    T = cfg.rollout
    cap = T + N   # a multi-game rollout lets the steps already on their way finish
    b_obs = np.zeros((cap, obs_dim), np.float32)
    b_act = np.zeros((cap, len(nvec)), np.int64)
    b_logp = np.zeros(cap, np.float32)
    b_val = np.zeros(cap, np.float32)
    b_rew = np.zeros(cap, np.float32)
    b_done = np.zeros(cap, np.float32)
    b_sh = np.zeros(cap, np.float32)                  # 1 where the shield replaced the action
    b_sha = np.zeros((cap, len(nvec)), np.int64)      # the buttons it pressed instead
    b_tv = np.zeros(cap, np.float32)                  # 1 where the stage-2 teacher labelled the step
    b_ts = np.zeros((cap, 24), np.float32)            # its safe movement sets

    rng = np.random.default_rng(cfg.seed + st["update"])
    recent = deque(maxlen=20)
    eps = [_Ep() for _ in range(N)]
    t_start = time.perf_counter() - st["wall_s"]
    rollout_start = st["global_step"]
    n_cut = [0]  # hit_cut: hits that ended the value horizon in this rollout

    def record(pos: int, i: int, o, a, lp, v, r, term, trunc, info, next_obs) -> bool:
        """Stores game i's step at buffer position pos; logs the episode if it ended. Returns done."""
        done = term or trunc
        cut = cfg.hit_cut and not term and info.get("hits_taken", 0.0) > 0  # hit: no value past this step
        if cut:
            n_cut[0] += 1
        ep = eps[i]
        ep.add(r, info)
        rs = scaler(r, done or cut, i) if cfg.norm_reward else r
        if trunc and not term and not cut:  # time limit, not a real ending: bootstrap from the value estimate
            with torch.inference_mode():
                rs += cfg.gamma * float(agent.value(torch.from_numpy(next_obs)[None])[0])
        b_obs[pos], b_act[pos], b_logp[pos], b_val[pos] = o, a, lp, v
        b_rew[pos], b_done[pos] = rs, float(done or cut)
        sa = info.get("shield_action")
        b_sh[pos] = 0.0 if sa is None else 1.0
        if sa is not None:
            b_sha[pos] = sa
        ts = info.get("teacher_safe")
        b_tv[pos] = 0.0 if ts is None else 1.0
        if ts is not None:
            b_ts[pos] = ts
        st["global_step"] += 1
        if done:
            st["episode"] += 1
            row = {
                "episode": st["episode"], "global_step": st["global_step"],
                "wall_s": round(time.perf_counter() - t_start, 1), "return": round(ep.ret, 4),
                "length": int(ep.len), "boss_hp_frac": round(info.get("boss_hp_frac", 0.0), 4),
                "won": int(bool(info.get("won", False))), "hits": int(ep.hits), "max_phase": ep.phase,
                "start_stage": int(info.get("start_stage", 0)),
                "start_hp": int(info.get("start_hp", 0)), "parries": int(ep.parries),
                "shielded": int(ep.shield),
            }
            eplog.write(row)
            recent.append(row)
            if tb is not None:
                for k in ("return", "length", "boss_hp_frac", "won", "hits", "max_phase", "parries"):
                    tb.add_scalar(f"episode/{k}", row[k], st["global_step"])
                tb.add_scalar("episode/stages_cleared", row["max_phase"] - row["start_stage"] + row["won"],
                              st["global_step"])
            ep.clear()
        return done

    if pool is None:
        if on_reset is not None:  # curriculum: lets the caller change what the next reset asks for
            on_reset(env, st["global_step"])
        obs, info = env.reset()
    else:
        proxies = [_CurriculumProxy() for _ in range(N)]
        status = ["resetting"] * N       # resetting / ready (cur_obs waits for an action) / busy / lost
        cur_obs: list = [None] * N
        pending: dict = {}               # game -> (obs, action, logp, value) of the step on its way
        for i in range(N):
            if on_reset is not None:
                on_reset(proxies[i], st["global_step"])
            pool.send(i, "reset", proxies[i].take())

        def collect_pool():
            """Plays all games until T steps are in (plus those already sent). Returns (n, segments):
            each segment is one game's buffer positions in order and the observation after the last."""
            pos = 0
            seg_pos: list[list[int]] = [[] for _ in range(N)]
            segs = []
            announced = False

            def act(ids):
                k, lp, v = agent.policy_step_batch(np.stack([cur_obs[i] for i in ids]), rng)
                for j, i in enumerate(ids):
                    pending[i] = (cur_obs[i], k[j], float(lp[j]), float(v[j]))
                    pool.send(i, "step", k[j])
                    status[i] = "busy"

            ready = [i for i in range(N) if status[i] == "ready"]
            if ready:
                act(ready)
            while pos < T or "busy" in status:
                msgs = pool.poll(timeout=30.0)
                if not msgs:
                    if all(x == "lost" for x in status) and not announced:
                        log("all games are gone: waiting for them to come back")
                        announced = True
                    continue
                to_act = []
                for i, m in msgs:
                    kind = m[0]
                    if kind == "step":
                        _, nobs, r, term, trunc, info = m
                        o, a, lp, v = pending.pop(i)
                        done = record(pos, i, o, a, lp, v, r, term, trunc, info, nobs)
                        seg_pos[i].append(pos)
                        pos += 1
                        if done:
                            proxies[i].episode_result = info.get("episode_result")
                            if on_reset is not None:
                                on_reset(proxies[i], st["global_step"])
                            proxies[i].episode_result = None
                            pool.send(i, "reset", proxies[i].take())
                            status[i], cur_obs[i] = "resetting", None
                        else:
                            status[i], cur_obs[i] = "ready", nobs
                            to_act.append(i)
                    elif kind == "reset":
                        status[i], cur_obs[i] = "ready", m[1]
                        to_act.append(i)
                    elif kind == "lost":
                        o = pending.pop(i, (None,))[0]
                        if seg_pos[i]:  # cut here: bootstrapped from the observation before the lost step
                            segs.append((seg_pos[i], o))
                            seg_pos[i] = []
                        eps[i].clear()
                        scaler.end(i)
                        status[i], cur_obs[i] = "lost", None
                        log(f"port {pool.ports[i]}: lost the game ({m[1]}); the other games go on, "
                            "this one waits for its game to be back in the fight")
                    elif kind == "back":
                        if on_reset is not None:
                            on_reset(proxies[i], st["global_step"])
                        pool.send(i, "reset", proxies[i].take())
                        status[i] = "resetting"
                        log(f"port {pool.ports[i]}: the game is back")
                        announced = False
                if pos < T and to_act:
                    act(to_act)
            for i in range(N):
                if seg_pos[i]:
                    segs.append((seg_pos[i], cur_obs[i]))
            return pos, segs

    if cfg.anneal_lr:
        log(f"lr {cfg.lr:g} x max(1 - step/{cfg.anneal_steps or cfg.total_steps}, 0.05) "
            f"(anneal_steps={cfg.anneal_steps or 'total_steps'}), now {lr_at(cfg, st['global_step']):.4g} "
            f"at step {st['global_step']}")
    else:
        log(f"lr fixed at {cfg.lr:g}")
    last_snap = time.time()
    try:
        while st["global_step"] < cfg.total_steps and not (cfg.stop_at and time.time() >= cfg.stop_at):
            lr_now = lr_at(cfg, st["global_step"])   # fixed lr: cfg.lr, not the lr saved in a resumed optimizer
            for g in opt.param_groups:
                g["lr"] = lr_now

            # ---------------------------------------------------------------- collect
            # one thread while playing: a batch of one gains nothing from more, and idle OpenMP
            # threads spin between steps (salt_ppo_v3: 3 threads at ~78% of a core each)
            torch.set_num_threads(1)
            t0 = time.perf_counter()
            rollout_start = st["global_step"]
            n_cut[0] = 0
            if pool is None:
                for t in range(T):
                    a_np, lp, v = agent.policy_step(obs, rng)
                    next_obs, r, term, trunc, info = env.step(a_np)
                    if record(t, 0, obs, a_np, lp, v, r, term, trunc, info, next_obs):
                        if on_reset is not None:
                            on_reset(env, st["global_step"])
                        next_obs, info = env.reset()
                    obs = next_obs
                n, segs = T, [(list(range(T)), obs)]
            else:
                n, segs = collect_pool()
            t_collect = time.perf_counter() - t0

            # ---------------------------------------------------------------- GAE (per game)
            with torch.inference_mode():
                boot = [0.0 if o is None else float(agent.value(torch.from_numpy(o)[None])[0]) for _, o in segs]
            adv = compute_gae(segs, boot, b_rew, b_val, b_done, n, cfg.gamma, cfg.gae_lambda)
            ret = adv + b_val[:n]

            # ---------------------------------------------------------------- update
            torch.set_num_threads(cfg.threads)
            t1 = time.perf_counter()
            warm = st["update"] < cfg.critic_warmup
            bc_w = 0.0
            if DX is not None and not warm:
                bc_w = cfg.bc_coef * (max(0.0, 1.0 - st["global_step"] / cfg.bc_decay_steps)
                                      if cfg.bc_decay_steps else 1.0)
            bc_l, sb_l, tc_l = [], [], []
            tc_w = 0.0
            if cfg.teacher_coef > 0 and not warm:
                tc_w = cfg.teacher_coef * (max(0.0, 1.0 - st["global_step"] / cfg.teacher_decay_steps)
                                           if cfg.teacher_decay_steps else 1.0)
            TV, TS = torch.from_numpy(b_tv[:n]), torch.from_numpy(b_ts[:n])
            SH, SHA = torch.from_numpy(b_sh[:n]), torch.from_numpy(b_sha[:n])
            O, A = torch.from_numpy(b_obs[:n]), torch.from_numpy(b_act[:n])
            LP, ADV, RET = torch.from_numpy(b_logp[:n]), torch.from_numpy(adv), torch.from_numpy(ret)
            kls, clipfracs, pg_l, v_l, ent_l = [], [], [], [], []
            stop = False
            # equal-sized minibatches (a multi-game rollout is a few steps over T: no tiny leftover batch,
            # whose advantage std would be 0 or NaN); for n = T = 2048 and 256 exactly as before
            n_mb = max(1, round(n / cfg.minibatch))
            for _ in range(cfg.epochs):
                perm = torch.randperm(n)
                for mb in torch.tensor_split(perm, n_mb):
                    _, newlp, ent, newv = agent.act(O[mb], A[mb])
                    logratio = newlp - LP[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        kl = ((ratio - 1) - logratio).mean().item()
                        clipfracs.append(((ratio - 1).abs() > cfg.clip).float().mean().item())
                    mb_adv = ADV[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_t = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip))
                    if cfg.shield_pg_skip:
                        keep = 1.0 - SH[mb]
                        pg = (pg_t * keep).sum() / keep.sum().clamp(min=1.0)
                    else:
                        pg = pg_t.mean()
                    vloss = 0.5 * (newv - RET[mb]).pow(2).mean()
                    entropy = ent.mean()
                    if warm:  # actor frozen: no policy-gradient or entropy term reaches it
                        loss = cfg.vf_coef * vloss
                    else:
                        loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * entropy
                        if bc_w > 0:
                            j = torch.randint(len(DX), (cfg.bc_batch,))
                            if DM is not None:
                                bcl = agent.masked_nll(DX[j], DY[j], DM[j]).mean()
                            elif cfg.bc_heads:
                                bcl = agent.head_nll(DX[j], DY[j], tuple(cfg.bc_heads)).mean()
                            else:
                                bcl = agent.bc_loss(DX[j], DY[j])
                            loss = loss + bc_w * bcl
                            bc_l.append(bcl.item())
                        if cfg.shield_bc > 0 and SH[mb].sum() > 0:
                            nll = agent.head_nll(O[mb], SHA[mb], cfg.shield_bc_heads)
                            sbl = (nll * SH[mb]).sum() / SH[mb].sum()
                            loss = loss + cfg.shield_bc * sbl * SH[mb].mean()
                            sb_l.append(sbl.item())
                        if tc_w > 0 and TV[mb].sum() > 0:
                            tnll = agent.safe_set_nll(O[mb], TS[mb])
                            tcl = (tnll * TV[mb]).sum() / TV[mb].sum()
                            loss = loss + tc_w * tcl * TV[mb].mean()
                            tc_l.append(tcl.item())
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    opt.step()
                    kls.append(kl)
                    pg_l.append(pg.item())
                    v_l.append(vloss.item())
                    ent_l.append(entropy.item())
                if cfg.target_kl and np.mean(kls[-n_mb:]) > cfg.target_kl:
                    stop = True
                    break
            t_update = time.perf_counter() - t1
            st["update"] += 1
            st["wall_s"] = time.perf_counter() - t_start

            var_y = np.var(ret)
            expl_var = float("nan") if var_y == 0 else float(1 - np.var(ret - b_val[:n]) / var_y)
            sps = n / max(t_collect, 1e-9)
            stats = {
                "loss/policy": float(np.mean(pg_l)), "loss/value": float(np.mean(v_l)),
                "loss/entropy": float(np.mean(ent_l)), "loss/approx_kl": float(np.mean(kls)),
                "loss/clipfrac": float(np.mean(clipfracs)), "loss/explained_var": expl_var,
                "time/collect_s": t_collect, "time/update_s": t_update, "time/steps_per_s": sps,
                "time/update_share": t_update / (t_collect + t_update), "lr": opt.param_groups[0]["lr"],
            }
            if bc_l:
                stats["loss/bc"], stats["bc_weight"] = float(np.mean(bc_l)), bc_w
            stats["shield/replaced_share"] = float(b_sh[:n].mean())
            if sb_l:
                stats["loss/shield_bc"] = float(np.mean(sb_l))
            if b_tv[:n].any():
                stats["teacher/labelled_share"] = float(b_tv[:n].mean())
            if tc_l:
                stats["loss/teacher"], stats["teacher_weight"] = float(np.mean(tc_l)), tc_w
            if cfg.hit_cut:
                stats["hit_cut/cuts"] = n_cut[0]
            if tb is not None:
                for k, val in stats.items():
                    tb.add_scalar(k, val, st["global_step"])

            mean_ret = float(np.mean([r["return"] for r in recent])) if recent else float("nan")
            mean_hp = float(np.mean([r["boss_hp_frac"] for r in recent])) if recent else float("nan")
            wins = sum(r["won"] for r in recent)
            clears = (float(np.mean([r["max_phase"] - r["start_stage"] + r["won"] for r in recent]))
                      if recent else float("nan"))
            log(f"upd {st['update']:4d} step {st['global_step']:8d} ep {st['episode']:5d} | "
                f"last{len(recent)}: return {mean_ret:7.2f} boss_hp {mean_hp:.3f} wins {wins} clears {clears:.2f} | "
                f"ent {stats['loss/entropy']:.2f} kl {stats['loss/approx_kl']:.4f} ev {expl_var:.2f}"
                f"{' (kl stop)' if stop else ''}{' (critic warm-up)' if warm else ''}"
                f"{f' bc {np.mean(bc_l):.2f}x{bc_w:.2f}' if bc_l else ''}"
                f"{f' | shield {b_sh[:n].mean():.1%}' if b_sh[:n].any() else ''}"
                f"{f' imitate {np.mean(sb_l):.2f}' if sb_l else ''}"
                f"{f' teach {np.mean(tc_l):.2f}x{tc_w:.2f} on {b_tv[:n].mean():.1%}' if tc_l else ''}"
                f"{f' | hit cuts {n_cut[0]}' if cfg.hit_cut else ''}"
                f" | collect {t_collect:5.1f}s ({sps:.0f}/s) update {t_update:4.1f}s")

            if len(recent) >= 10 and mean_ret > st["best"]:
                st["best"] = mean_ret
                save("best.pt")
            if st["update"] % cfg.save_every == 0:
                save("latest.pt")
            if cfg.snapshot_minutes and time.time() - last_snap >= cfg.snapshot_minutes * 60:
                last_snap = time.time()
                save(time.strftime("snap_%m%d_%H%M.pt"))
    except BaseException:
        # Game closed, connection lost or Ctrl+C: keep the progress, then let the error through.
        st["wall_s"] = time.perf_counter() - t_start
        st["global_step"] = rollout_start  # the unfinished rollout is discarded, so don't count it
        save("latest.pt")
        log(f"stopped at step {st['global_step']}; saved {run_dir / 'latest.pt'} (resume with --resume)")
        raise
    finally:
        eplog.close()
        if tb is not None:
            tb.close()

    save("latest.pt")
    return {
        "global_step": st["global_step"], "episodes": st["episode"],
        "recent_return": float(np.mean([r["return"] for r in recent])) if recent else float("nan"),
        "recent_boss_hp": float(np.mean([r["boss_hp_frac"] for r in recent])) if recent else float("nan"),
    }


def widen_inputs(state: dict, old_dim: int, new_dim: int, columns) -> dict:
    """A network state for old_dim input features turned into one for new_dim: the first layers'
    weights move to `columns`, the other inputs get zero weight."""
    cols = torch.as_tensor(np.asarray(columns), dtype=torch.long)
    out = {}
    for k, w in state.items():
        if w.ndim == 2 and w.shape[1] == old_dim:
            nw = torch.zeros(w.shape[0], new_dim, dtype=w.dtype)
            nw[:, cols] = w
            w = nw
        out[k] = w
    return out


def load_agent(path: Path) -> Agent:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    agent = Agent(ck["obs_dim"], ck["nvec"], PPOConfig.from_dict(ck["cfg"]).hidden)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent
