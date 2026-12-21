"""Stage B: learn to fight inside the world model (DreamerV3-style actor-critic).

From real states (the world model's posterior over recorded episodes) the actor imagines `horizon`
steps ahead in the model; the model supplies rewards and whether the fight goes on. The critic
learns lambda-returns of those imagined trajectories, the actor maximizes them (REINFORCE with
normalized advantages, as DreamerV3 does for discrete actions). The world model is not changed
here: gradients never flow through the imagined dynamics.

Both networks read the model state feat = [h, z], not raw observations. To act in the real game,
DreamerPolicy keeps that state up to date from each new observation (the posterior), see below.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .world_model import TwoHot, WorldModel, mlp, symlog


@dataclass
class ACConfig:
    horizon: int = 15          # imagined steps per trajectory (15 = 1 s of game time)
    gamma: float = 0.99        # same as PPO: about 100 steps (6.7 s) of foresight
    lam: float = 0.95          # lambda-return mixing
    hidden: int = 512
    layers: int = 2
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    ent_coef: float = 3e-4     # entropy bonus on normalized advantages
    unimix: float = 0.01       # 1% uniform mixed into the action distribution
    critic_ema: float = 0.02   # update rate of the slow critic
    slow_reg: float = 1.0      # pull the critic towards the slow critic
    ret_decay: float = 0.99    # EMA of the return range used to normalize advantages
    clip: float = 100.0
    # action heads held at a fixed value, as [head, value] pairs: Saltbaker runs with button rules,
    # e.g. [[3, 1], [6, 0]] = always shoot, never lock. They are not learnt (no log-prob, no entropy),
    # and imagination feeds the world model the actions the game would really get.
    fixed: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "ACConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class Actor(nn.Module):
    """Factored categorical policy over a MultiDiscrete action, reading model states."""

    def __init__(self, feat_dim: int, nvec, cfg: ACConfig):
        super().__init__()
        self.nvec = [int(n) for n in nvec]
        self.unimix = cfg.unimix
        self.fixed = {int(i): int(v) for i, v in cfg.fixed}
        self.net = mlp(feat_dim, cfg.hidden, cfg.layers, sum(self.nvec))

    def _apply_fixed(self, a: torch.Tensor) -> torch.Tensor:
        for i, v in self.fixed.items():
            a[..., i] = v
        return a

    def logits(self, feat: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for x in self.net(feat).split(self.nvec, -1):
            p = (1 - self.unimix) * x.softmax(-1) + self.unimix / x.shape[-1]
            out.append(p.log())
        return out

    def sample(self, feat: torch.Tensor) -> torch.Tensor:
        a = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in self.logits(feat)], -1)
        return self._apply_fixed(a)

    def mode(self, feat: torch.Tensor) -> torch.Tensor:
        return self._apply_fixed(torch.stack([lg.argmax(-1) for lg in self.logits(feat)], -1))

    def log_prob_entropy(self, feat: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lp, ent = 0.0, 0.0
        for i, lg in enumerate(self.logits(feat)):
            if i in self.fixed:
                continue
            lp = lp + lg.gather(-1, a[..., i:i + 1].long()).squeeze(-1)
            ent = ent - (lg.exp() * lg).sum(-1)
        return lp, ent


class Critic(nn.Module):
    def __init__(self, feat_dim: int, cfg: ACConfig, bins: int = 255):
        super().__init__()
        self.net = mlp(feat_dim, cfg.hidden, cfg.layers, bins, zero_last=True)
        self.twohot = TwoHot(bins)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:  # logits
        return self.net(feat)

    def value(self, feat: torch.Tensor) -> torch.Tensor:
        return self.twohot.mean(self.net(feat))

    def loss(self, feat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return -(self.twohot.target(target) * self.net(feat).log_softmax(-1)).sum(-1)


def lambda_returns(rew: torch.Tensor, disc: torch.Tensor, values: torch.Tensor, lam: float) -> torch.Tensor:
    """rew, disc (H, N): reward and gamma * P(continue) on arriving at state t+1; values (H+1, N) for
    states 0..H. Returns R (H, N): R_t = r_t + disc_t * ((1 - lam) V_{t+1} + lam R_{t+1}), R_H = V_H."""
    H = rew.shape[0]
    out = torch.empty_like(rew)
    nxt = values[H]
    for t in reversed(range(H)):
        nxt = rew[t] + disc[t] * ((1 - lam) * values[t + 1] + lam * nxt)
        out[t] = nxt
    return out


class ActorCritic(nn.Module):
    def __init__(self, wm: WorldModel, cfg: ACConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ACConfig()
        self.actor = Actor(wm.feat_dim, wm.nvec, cfg)
        self.critic = Critic(wm.feat_dim, cfg)
        self.slow_critic = Critic(wm.feat_dim, cfg)
        self.slow_critic.load_state_dict(self.critic.state_dict())
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)
        self.register_buffer("ret_scale", torch.ones(()))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5)

    @torch.no_grad()
    def imagine(self, wm: WorldModel, h: torch.Tensor, z: torch.Tensor):
        """Rolls the actor forward in the model from N start states. Returns feats (H+1, N, F),
        actions (H, N, n_dims), rewards (H, N), cont (H, N)."""
        feats, acts = [torch.cat([h, z], -1)], []
        for _ in range(self.cfg.horizon):
            a = self.actor.sample(feats[-1])
            h, z, _ = wm.rssm.img_step(h, z, wm.onehot_actions(a))
            feats.append(torch.cat([h, z], -1))
            acts.append(a)
        feats = torch.stack(feats)
        heads = wm.heads(feats[1:])
        return feats, torch.stack(acts), heads["reward"], heads["cont"]

    def update(self, wm: WorldModel, h: torch.Tensor, z: torch.Tensor, start_cont: torch.Tensor,
               bc_feat: torch.Tensor | None = None, bc_act: torch.Tensor | None = None, bc_w: float = 0.0) -> dict:
        """One actor and one critic step from start states h, z (N, ...); start_cont (N,) is 0 for
        terminal start states (nothing follows them). With bc_w > 0 the actor also imitates
        demonstrated actions bc_act (M, n_dims) in model states bc_feat (M, F)."""
        c = self.cfg
        feats, acts, rew, cont = self.imagine(wm, h, z)
        H = c.horizon
        with torch.no_grad():
            disc = c.gamma * cont
            values = self.critic.value(feats)
            ret = lambda_returns(rew, disc, values, c.lam)                     # (H, N)
            # weight of each imagined step: probability the fight is still on when it is reached
            weight = torch.cumprod(torch.cat([start_cont[None], disc[:-1]], 0), 0)  # (H, N)
            lo, hi = torch.quantile(ret.flatten()[:100_000], torch.tensor([0.05, 0.95], device=ret.device))
            self.ret_scale.mul_(c.ret_decay).add_((1 - c.ret_decay) * (hi - lo))
            adv = (ret - values[:H]) / self.ret_scale.clamp(min=1.0)

        # actor: REINFORCE on normalized advantages + entropy bonus
        lp, ent = self.actor.log_prob_entropy(feats[:H], acts)
        actor_loss = -(weight * (lp * adv + c.ent_coef * ent)).mean()
        bc_loss = None
        if bc_w > 0 and bc_feat is not None and len(bc_feat):
            bc_loss = -self.actor.log_prob_entropy(bc_feat, bc_act)[0].mean()
            actor_loss = actor_loss + bc_w * bc_loss
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), c.clip)
        self.actor_opt.step()

        # critic: two-hot regression onto lambda-returns, regularized towards the slow critic
        f = feats[:H]
        with torch.no_grad():
            slow = self.slow_critic.value(f)
        critic_loss = (weight * (self.critic.loss(f, ret) + c.slow_reg * self.critic.loss(f, slow))).mean()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), c.clip)
        self.critic_opt.step()
        with torch.no_grad():
            for ps, pc in zip(self.slow_critic.parameters(), self.critic.parameters()):
                ps.lerp_(pc, c.critic_ema)

        out = {"bc_loss": bc_loss.item()} if bc_loss is not None else {}
        return out | {
            "actor_loss": actor_loss.item(), "critic_loss": critic_loss.item(),
            "entropy": ent.mean().item(), "imag_return": ret[0].mean().item(),
            "imag_reward": rew.mean().item(), "imag_value": values[0].mean().item(),
            "imag_cont": cont.mean().item(), "ret_scale": self.ret_scale.item(),
            "adv_std": adv.std().item(),
        }


def save_agent(path, wm: WorldModel, ac: ActorCritic, extra: dict | None = None) -> None:
    torch.save({
        "kind": "dreamer", "wm": wm.state_dict(), "wm_cfg": asdict(wm.cfg), "obs_dim": wm.obs_dim,
        "nvec": wm.nvec, "ac": ac.state_dict(), "ac_cfg": asdict(ac.cfg),
        "actor_opt": ac.actor_opt.state_dict(), "critic_opt": ac.critic_opt.state_dict(), **(extra or {}),
    }, path)


def load_agent(path, device="cpu") -> tuple[WorldModel, ActorCritic, dict]:
    from .world_model import WMConfig
    ck = torch.load(path, map_location=device, weights_only=False)
    wm = WorldModel(ck["obs_dim"], ck["nvec"], WMConfig.from_dict(ck["wm_cfg"])).to(device)
    wm.load_state_dict(ck["wm"])
    ac = ActorCritic(wm, ACConfig.from_dict(ck["ac_cfg"])).to(device)
    ac.load_state_dict(ck["ac"])
    if "actor_opt" in ck:
        ac.actor_opt.load_state_dict(ck["actor_opt"])
        ac.critic_opt.load_state_dict(ck["critic_opt"])
    return wm, ac, ck


class DreamerPolicy:
    """Acts in a real environment: updates the model state from each observation (posterior), then
    asks the actor. Call reset() at the start of every episode."""

    def __init__(self, wm: WorldModel, actor: Actor, device="cpu"):
        from .hazard_repr import LiveConverter
        from .layouts import _BY_DIM, is_saltbaker
        self.wm, self.actor = wm.eval(), actor.eval()
        self.device = torch.device(device)
        lay = _BY_DIM.get(wm.obs_dim)
        # the env's features converted step by step to the model's hazard encoding (and to the round 1-3
        # features for a model trained on those)
        self.convert = LiveConverter(lay.features) if lay is not None and is_saltbaker(lay) else None
        self.reset()

    @classmethod
    def load(cls, path, device="cpu") -> "DreamerPolicy":
        wm, ac, _ = load_agent(path, device)
        return cls(wm, ac.actor, device)

    def reset(self) -> None:
        self.h, self.z = self.wm.rssm.initial(1, self.device)
        self.prev = torch.zeros(1, len(self.wm.nvec), dtype=torch.long, device=self.device)
        self.keep = torch.zeros(1, 1, device=self.device)  # 0 = episode start
        if self.convert is not None:
            self.convert.reset()

    @torch.no_grad()
    def act(self, obs: np.ndarray, rng=None, greedy: bool = False, raw: np.ndarray | None = None) -> np.ndarray:
        """raw: the env's raw plugin observation (env.unwrapped._raw); needed by hazard-converting models."""
        if self.convert is not None:
            obs = self.convert(obs, raw)
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
        embed = self.wm.encoder(symlog(x))
        self.h, self.z, _ = self.wm.rssm.post_step(self.h, self.z, self.wm.onehot_actions(self.prev),
                                                   embed, self.keep)
        feat = torch.cat([self.h, self.z], -1)
        a = self.actor.mode(feat) if greedy else self.actor.sample(feat)
        self.prev = a
        self.keep = torch.ones(1, 1, device=self.device)
        return a[0].cpu().numpy()

    def set_last_action(self, a) -> None:
        """Use when the action actually taken differs from the one act() returned."""
        self.prev = torch.as_tensor(np.asarray(a), dtype=torch.long, device=self.device)[None]


class PPOPolicy:
    """The PPO agent behind the same reset()/act() interface."""

    def __init__(self, agent):
        self.agent = agent
        self.in_dim = agent.actor[0].in_features

    def reset(self) -> None:
        pass

    def set_last_action(self, a) -> None:
        pass

    def act(self, obs: np.ndarray, rng=None, greedy: bool = False, raw=None) -> np.ndarray:
        if obs.shape[-1] != self.in_dim:  # a round 1-3 Saltbaker policy in today's env
            from .salt_env import OBS_DIM_V1, to_v1
            if self.in_dim != OBS_DIM_V1:
                raise ValueError(f"policy takes {self.in_dim} features, the env gives {obs.shape[-1]}")
            obs = np.ascontiguousarray(to_v1(obs), dtype=np.float32)
        if greedy:
            with torch.inference_mode():
                return self.agent.greedy(torch.from_numpy(obs)[None])[0].numpy()
        return self.agent.policy_step(obs, rng if rng is not None else np.random.default_rng())[0]


def load_policy(path, device="cpu"):
    """Any saved policy (PPO checkpoint or Dreamer agent) as an object with reset() and act()."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") == "dreamer":
        return DreamerPolicy.load(path, device)
    from .ppo import load_agent as load_ppo
    return PPOPolicy(load_ppo(path))


def evaluate_policy(env, policy, episodes: int, seed: int = 0, greedy: bool = False) -> dict[str, float]:
    """Plays real episodes (any env with the gym API). Returns mean return, win rate and length."""
    rng = np.random.default_rng(seed)
    rets, wins, lens = [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        policy.reset()
        done, ret, n = False, 0.0, 0
        while not done:
            obs, r, term, trunc, info = env.step(policy.act(obs, rng, greedy))
            ret += r
            n += 1
            done = term or trunc
        rets.append(ret)
        wins.append(float(info.get("won", False)))
        lens.append(n)
    return {"return": float(np.mean(rets)), "win_rate": float(np.mean(wins)), "length": float(np.mean(lens))}
