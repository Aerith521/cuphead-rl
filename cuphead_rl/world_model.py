"""World model for the Goopy fight: a DreamerV3-style recurrent state-space model (RSSM) for vector
observations.

It learns, from recorded episodes, what happens next: given the history so far and the next action,
the distribution of the next observation, its reward and whether the fight ends there. Later a policy
can be trained inside the model ("imagination"), thousands of fights in parallel on a GPU.

Time convention (as in DreamerV3), for one episode with T actions:
    obs[t]     observation t (t = 0..T)
    act[t]     the action that led to obs[t] (zeros at t = 0)
    rew[t]     reward received on arriving at obs[t] (0 at t = 0)
    cont[t]    0 if obs[t] ends the fight (win or death), else 1
    first[t]   1 at the start of an episode (the recurrent state resets there)

Model state at step t: h[t] (deterministic, GRU) and z[t] (stochastic: `stoch` categorical variables
with `classes` values each). Prior p(z[t] | h[t]) is what the model imagines; posterior q(z[t] | h[t],
obs[t]) also sees the observation. Observations and rewards are learnt in symlog space, rewards as
two-hot classification over exponentially spaced bins, so large rare rewards (a win) and small
frequent ones (chip damage) both train well.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


@dataclass
class WMConfig:
    deter: int = 512          # GRU state size
    stoch: int = 32           # number of categorical latent variables
    classes: int = 16         # values per latent variable
    hidden: int = 512
    layers: int = 2           # hidden layers in encoder, decoder and heads
    unimix: float = 0.01      # mix 1% uniform into latent distributions (keeps KL finite)
    free_nats: float = 1.0    # KL below this is not penalized
    kl_dyn: float = 0.5       # trains the prior towards the posterior
    kl_rep: float = 0.1       # keeps the posterior close to what the prior can predict
    reward_bins: int = 255
    # [start, stop, weight] feature ranges with their own observation-loss weight (e.g. a hazard grid)
    group_weights: list = field(default_factory=list)
    # Observation features that matter far more than their share of the 177 (HP, phase), and the
    # loss weight they get. Without it the model barely tracks boss HP: one feature among many.
    key_features: list[int] = field(default_factory=list)
    key_weight: float = 50.0
    # Direct hit prediction (Saltbaker diagnosis 2026-12-13: through the reward head alone, imagination
    # predicted half the real hits). The hit head gives P(the player loses HP on arriving at step t) from
    # h[t], the state *before* obs[t] is seen, so it means the same in training as in imagination, where
    # the sampled z of rare joint events comes up too seldom. -1 = no hit head (models before it).
    hit_feature: int = -1        # the observation feature holding the player's HP (a drop = a hit)
    hit_weight: float = 20.0     # loss weight; a plain BCE scale, so probabilities stay calibrated
    # The reward head learns the reward without hit penalties and heads() charges hit_penalty * p_hit
    # instead (the penalty each episode paid is read from its own rewards at hit steps).
    split_hit_reward: bool = False
    hit_penalty: float = 3.0     # reward per hit in imagination (salt_ppo_v2..v5 trained with 3)
    # Multi-step prediction ("overshooting"): from posterior states every overshoot_stride steps, imagine
    # `overshoot` steps with the real actions and score the decoded observations and the hit head against
    # what really happened, so that imagination itself is trained, not only one-step predictions.
    overshoot: int = 0
    overshoot_stride: int = 4
    overshoot_weight: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "WMConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def mlp(inp: int, hidden: int, layers: int, out: int | None = None, zero_last: bool = False) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    if out is not None:
        last = nn.Linear(d, out)
        if zero_last:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        mods.append(last)
    return nn.Sequential(*mods)


class TwoHot(nn.Module):
    """Two-hot encoding of symlog(y) over bins evenly spaced in symlog space; the prediction is
    symexp of the expected bin (DreamerV3). Averaging in symlog space keeps it exact in float32:
    in real units the outer bins would be +-5e8 and swamp small rewards with rounding noise."""

    def __init__(self, bins: int = 255, low: float = -20.0, high: float = 20.0):
        super().__init__()
        self.register_buffer("bins", torch.linspace(low, high, bins))

    def target(self, y: torch.Tensor) -> torch.Tensor:
        b = self.bins
        y = symlog(y).clamp(b[0], b[-1])
        hi = torch.bucketize(y, b).clamp(1, len(b) - 1)
        lo = hi - 1
        w_hi = ((y - b[lo]) / (b[hi] - b[lo])).clamp(0, 1)
        t = torch.zeros(*y.shape, len(b), device=y.device)
        t.scatter_(-1, lo.unsqueeze(-1), (1 - w_hi).unsqueeze(-1))
        t.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return t

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        return symexp((logits.softmax(-1) * self.bins).sum(-1))

    def prob_at_most(self, logits: torch.Tensor, y: float) -> torch.Tensor:
        """Probability mass of the bins at or below y (in real units)."""
        return logits.softmax(-1)[..., self.bins <= float(symlog(torch.tensor(y)))].sum(-1)


class RSSM(nn.Module):
    def __init__(self, act_dim: int, embed_dim: int, cfg: WMConfig):
        super().__init__()
        self.cfg = cfg
        S, C, H = cfg.stoch, cfg.classes, cfg.hidden
        self.img_in = mlp(S * C + act_dim, H, 1)
        self.gru = nn.GRUCell(H, cfg.deter)
        self.prior_net = mlp(cfg.deter, H, 1, S * C)
        self.post_net = mlp(cfg.deter + embed_dim, H, 1, S * C)

    def initial(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        return (torch.zeros(batch, c.deter, device=device),
                torch.zeros(batch, c.stoch * c.classes, device=device))

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        x = x.view(*x.shape[:-1], c.stoch, c.classes)
        probs = (1 - c.unimix) * x.softmax(-1) + c.unimix / c.classes
        return probs.log()

    @staticmethod
    def sample(logits: torch.Tensor) -> torch.Tensor:
        """One-hot sample (Gumbel-max) with straight-through gradients, flattened to (B, S * C)."""
        probs = logits.exp()
        gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-10, 1.0 - 1e-7)))
        onehot = F.one_hot((logits.detach() + gumbel).argmax(-1), logits.shape[-1]).to(probs.dtype)
        return (onehot + probs - probs.detach()).flatten(-2)

    @staticmethod
    def mode(logits: torch.Tensor) -> torch.Tensor:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).float().flatten(-2)

    def img_step(self, h, z, a, sample: bool = True):
        h = self.gru(self.img_in(torch.cat([z, a], -1)), h)
        prior = self._logits(self.prior_net(h))
        z = self.sample(prior) if sample else self.mode(prior)
        return h, z, prior

    def post_step(self, h, z, a, embed, keep):
        """One observed step; keep = 0 resets the state (episode start). The prior is not needed
        here: it depends on h alone, so observe() computes it for all steps at once afterwards."""
        h, z, a = h * keep, z * keep, a * keep
        h = self.gru(self.img_in(torch.cat([z, a], -1)), h)
        post = self._logits(self.post_net(torch.cat([h, embed], -1)))
        return h, self.sample(post), post

    def prior(self, h: torch.Tensor) -> torch.Tensor:
        return self._logits(self.prior_net(h))


def kl_categorical(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) summed over the latent variables: (..., stoch, classes) -> (...)."""
    return (p_logits.exp() * (p_logits - q_logits)).sum((-2, -1))


class WorldModel(nn.Module):
    def __init__(self, obs_dim: int, nvec, cfg: WMConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or WMConfig()
        self.obs_dim = obs_dim
        self.nvec = [int(n) for n in nvec]
        self.act_dim = sum(self.nvec)
        self.encoder = mlp(obs_dim, cfg.hidden, cfg.layers)
        self.rssm = RSSM(self.act_dim, cfg.hidden, cfg)
        self.feat_dim = cfg.deter + cfg.stoch * cfg.classes
        self.decoder = mlp(self.feat_dim, cfg.hidden, cfg.layers, obs_dim)
        self.reward_head = mlp(self.feat_dim, cfg.hidden, cfg.layers, cfg.reward_bins, zero_last=True)
        self.cont_head = mlp(self.feat_dim, cfg.hidden, cfg.layers, 1)
        self.hit_head = mlp(cfg.deter, cfg.hidden, cfg.layers, 1) if cfg.hit_feature >= 0 else None
        self.twohot = TwoHot(cfg.reward_bins)
        w = torch.ones(obs_dim)
        for start, stop, gw in cfg.group_weights:
            w[int(start):int(stop)] = float(gw)
        w[list(cfg.key_features)] = cfg.key_weight
        self.register_buffer("obs_weight", w)
        self._compiled_step = None
        self._compiled_img = None

    def compile_step(self) -> None:
        """Fuses the per-time-step work into a few GPU kernels (torch.compile). Training on a GPU
        is otherwise limited by launching hundreds of tiny kernels per sequence."""
        self._compiled_step = torch.compile(self.rssm.post_step, dynamic=False)
        if self.cfg.overshoot > 0:
            self._compiled_img = torch.compile(self.rssm.img_step, dynamic=False)

    # ------------------------------------------------------------------ helpers
    def onehot_actions(self, a: torch.Tensor) -> torch.Tensor:
        """MultiDiscrete integer actions (..., n_dims) -> concatenated one-hots (..., act_dim)."""
        return torch.cat([F.one_hot(a[..., i].long(), n).float() for i, n in enumerate(self.nvec)], -1)

    def heads(self, feat: torch.Tensor, low_reward: float = -1.0) -> dict[str, torch.Tensor]:
        """Predictions in real units: obs, reward (mean), p_low (probability that the reward is at or
        below low_reward, e.g. the player gets hit), cont (probability the fight goes on)."""
        logits = self.reward_head(feat)
        out = {
            "obs": symexp(self.decoder(feat)),
            "reward": self.twohot.mean(logits),
            "p_low": self.twohot.prob_at_most(logits, low_reward),
            "cont": torch.sigmoid(self.cont_head(feat).squeeze(-1)),
        }
        # P(hit on arriving here): the hit head if the model has one, else what the reward head implies
        if self.hit_head is not None:
            out["p_hit"] = torch.sigmoid(self.hit_head(feat[..., :self.cfg.deter]).squeeze(-1))
            if self.cfg.split_hit_reward:
                out["reward"] = out["reward"] - self.cfg.hit_penalty * out["p_hit"]
        else:
            out["p_hit"] = out["p_low"]
        return out

    def observe(self, obs, act, first, state=None):
        """Runs the posterior over a batch of sequences. obs (B,T,D), act (B,T,n_dims) ints,
        first (B,T). Returns h (B,T,deter), z (B,T,S*C), prior and post logits (B,T,S,C), last state."""
        B, T = obs.shape[:2]
        embed = self.encoder(symlog(obs.float()))
        a1h = self.onehot_actions(act)
        keep = (1.0 - first.float()).unsqueeze(-1)
        h, z = state if state is not None else self.rssm.initial(B, obs.device)
        step = self._compiled_step if (self._compiled_step is not None and self.training) else self.rssm.post_step
        hs, zs, posts = [], [], []
        for t in range(T):
            h, z, post = step(h, z, a1h[:, t], embed[:, t], keep[:, t])
            hs.append(h)
            zs.append(z)
            posts.append(post)
        hs = torch.stack(hs, 1)
        return hs, torch.stack(zs, 1), self.rssm.prior(hs), torch.stack(posts, 1), (h, z)

    def loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        obs = batch["obs"].float()
        h, z, prior, post, _ = self.observe(obs, batch["act"], batch["first"])
        feat = torch.cat([h, z], -1)
        target = symlog(obs)
        obs_loss = (self.obs_weight * (self.decoder(feat) - target) ** 2).sum(-1)
        rew = batch["rew"] + batch["hitpen"] if c.split_hit_reward else batch["rew"]
        rew_logits = self.reward_head(feat)
        rew_loss = -(self.twohot.target(rew) * rew_logits.log_softmax(-1)).sum(-1)
        cont_loss = F.binary_cross_entropy_with_logits(self.cont_head(feat).squeeze(-1), batch["cont"],
                                                       reduction="none")
        dyn = kl_categorical(post.detach(), prior)
        rep = kl_categorical(post, prior.detach())
        loss = (obs_loss + rew_loss + cont_loss
                + c.kl_dyn * dyn.clamp(min=c.free_nats) + c.kl_rep * rep.clamp(min=c.free_nats)).mean()
        with torch.no_grad():
            rew_err = (self.twohot.mean(rew_logits) - rew).abs().mean()
        metrics = {
            "obs": obs_loss.mean().item(), "reward": rew_loss.mean().item(),
            "cont": cont_loss.mean().item(), "kl": dyn.mean().item(), "reward_abs_err": rew_err.item(),
        }
        if self.hit_head is not None:
            # step t's hit from h[t] (obs up to t-1, action t-1); a window's or episode's first step has no past
            keep = 1.0 - batch["first"].float()
            bce = F.binary_cross_entropy_with_logits(self.hit_head(h).squeeze(-1), batch["hit"], reduction="none")
            hit_loss = (bce * keep).sum() / keep.sum().clamp(min=1.0)
            loss = loss + c.hit_weight * hit_loss
            metrics["hit"] = hit_loss.item()
        if c.overshoot > 0:
            os_obs, os_hit = self._overshoot(h, z, batch, target)
            loss = loss + c.overshoot_weight * os_obs
            metrics["os_obs"] = os_obs.item()
            if os_hit is not None:
                loss = loss + c.hit_weight * os_hit
                metrics["os_hit"] = os_hit.item()
        metrics["loss"] = loss.item()
        return loss, metrics

    OS_BURN = 4  # overshooting starts this many steps into a window, so the state has seen some history

    def overshoot_plan(self, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Start steps (S,) and the step each imagined state stands for (S, K), clamped to the window."""
        c = self.cfg
        starts = torch.arange(min(self.OS_BURN, T - 2), T - 1, c.overshoot_stride, device=device)
        steps = starts[:, None] + torch.arange(1, c.overshoot + 1, device=device)[None]
        return starts, steps

    @staticmethod
    def overshoot_mask(first: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """(B, S, K): 1 for imagined steps inside the window that have not crossed into another episode
        (an episode starts at a step with first = 1: that step and all after it no longer count)."""
        T = first.shape[1]
        f = first.float()[:, steps.clamp(max=T - 1)]
        crossed = torch.cumsum(f, -1) > 0
        return ((steps < T)[None] & ~crossed).float()

    def _overshoot(self, h, z, batch, target):
        """Imagines cfg.overshoot steps with the real actions from posterior states inside the window and
        scores them against the real data. An imagined step past the window's end or into the next episode
        does not count. Returns (observation loss, hit loss or None), each a mean over counted steps."""
        B, T = h.shape[:2]
        starts, steps = self.overshoot_plan(T, h.device)
        S, K = steps.shape
        steps_c = steps.clamp(max=T - 1)
        a1h = self.onehot_actions(batch["act"])                       # (B, T, A)
        hs = h[:, starts].reshape(B * S, -1)
        zs = z[:, starts].reshape(B * S, -1)
        step = self._compiled_img if (self._compiled_img is not None and self.training) else self.rssm.img_step
        feats = []
        for k in range(K):
            hs, zs, _ = step(hs, zs, a1h[:, steps_c[:, k]].reshape(B * S, -1))
            feats.append(torch.cat([hs, zs], -1))
        feat = torch.stack(feats, 1).view(B, S, K, -1)
        mask = self.overshoot_mask(batch["first"], steps)            # (B, S, K)
        n = mask.sum().clamp(min=1.0)
        err = (self.obs_weight * (self.decoder(feat) - target[:, steps_c]) ** 2).sum(-1)
        os_obs = (err * mask).sum() / n
        os_hit = None
        if self.hit_head is not None:
            logit = self.hit_head(feat[..., :self.cfg.deter]).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(logit, batch["hit"][:, steps_c], reduction="none")
            os_hit = (bce * mask).sum() / n
        return os_obs, os_hit

    @torch.no_grad()
    def open_loop(self, obs, act, first, context: int, sample: bool = True) -> dict[str, torch.Tensor]:
        """Watches the first `context` steps, then imagines the rest from the actions alone.
        obs/act/first (B, T, ...). Returns predictions for steps context..T-1: obs (B,H,D),
        reward (B,H), cont (B,H)."""
        _, _, _, _, (h, z) = self.observe(obs[:, :context], act[:, :context], first[:, :context])
        a1h = self.onehot_actions(act[:, context:])
        feats = []
        for t in range(a1h.shape[1]):
            h, z, _ = self.rssm.img_step(h, z, a1h[:, t], sample=sample)
            feats.append(torch.cat([h, z], -1))
        return self.heads(torch.stack(feats, 1))

    # ------------------------------------------------------------------ checkpoints
    def save(self, path, extra: dict | None = None) -> None:
        torch.save({"model": self.state_dict(), "cfg": asdict(self.cfg), "obs_dim": self.obs_dim,
                    "nvec": self.nvec, **(extra or {})}, path)

    @classmethod
    def load(cls, path, device="cpu") -> tuple["WorldModel", dict]:
        ck = torch.load(path, map_location=device, weights_only=False)
        wm = cls(ck["obs_dim"], ck["nvec"], WMConfig.from_dict(ck["cfg"])).to(device)
        missing, unexpected = wm.load_state_dict(ck["model"], strict=False)
        if set(missing) - {"obs_weight"} or unexpected:  # obs_weight: checkpoints from before it existed
            raise RuntimeError(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
        return wm, ck


# --------------------------------------------------------------------------- data
class SequenceData:
    """All episodes laid end to end in one stream (on CPU or GPU), sampled as fixed-length windows.
    A window may cross episode boundaries; `first` resets the model state there.

    hit_feature: the observation feature holding the player's HP; hit[t] = 1 when it dropped from
    obs[t-1] to obs[t] (labels for the hit head), and hitpen[t] = the hit penalty that step's reward
    paid (read per episode from its rewards at hit steps), so reward + hitpen = the reward without
    hits. half: keep observations as float16 (large hazard grids); batches come out as float32."""

    def __init__(self, episodes: list[dict], device="cpu", hit_feature: int = -1, half: bool = False):
        obs, act, rew, cont, first, hit, hitpen = [], [], [], [], [], [], []
        self.lengths = []
        for ep in episodes:
            T = len(ep["actions"])
            a = np.zeros((T + 1, ep["actions"].shape[1]), np.int64)
            a[1:] = ep["actions"]
            r = np.zeros(T + 1, np.float32)
            r[1:] = ep["rewards"]
            c = np.ones(T + 1, np.float32)
            if ep["terminated"]:
                c[T] = 0.0
            f = np.zeros(T + 1, np.float32)
            f[0] = 1.0
            hl, hp_ = hit_labels(ep["obs"], r, hit_feature)
            obs.append(ep["obs"].astype(np.float16 if half else np.float32, copy=False))
            act.append(a)
            rew.append(r)
            cont.append(c)
            first.append(f)
            hit.append(hl)
            hitpen.append(hp_)
            self.lengths.append(T + 1)
        self.device = torch.device(device)
        t = lambda xs: torch.from_numpy(np.concatenate(xs)).to(self.device)  # noqa: E731
        self.obs = _stack_rows(obs, self.device)
        self.act, self.rew, self.cont, self.first = t(act), t(rew), t(cont), t(first)
        self.hit, self.hitpen = t(hit), t(hitpen)
        self.n = len(self.obs)
        starts = np.cumsum([0] + self.lengths[:-1])
        self.ep_start = starts
        self.ep_len = np.asarray(self.lengths)

    def _gather(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        b = {"obs": self.obs[idx].float(), "act": self.act[idx], "rew": self.rew[idx], "cont": self.cont[idx],
             "first": self.first[idx].clone(), "hit": self.hit[idx], "hitpen": self.hitpen[idx], "pos": idx[:, 0]}
        b["first"][:, 0] = 1.0  # every window starts from a fresh state
        return b

    def sample(self, batch: int, length: int, gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        starts = torch.randint(0, self.n - length + 1, (batch,), generator=gen, device="cpu").to(self.device)
        return self._gather(starts[:, None] + torch.arange(length, device=self.device))

    def episode_windows(self, length: int, count: int, seed: int = 0) -> dict[str, torch.Tensor]:
        """`count` windows that lie inside single episodes (for open-loop evaluation). "pos" is each
        window's first step in the stream."""
        rng = np.random.default_rng(seed)
        ok = np.flatnonzero(self.ep_len >= length)
        if len(ok) == 0:
            raise ValueError(f"no episode has {length} steps")
        eps = rng.choice(ok, count)
        starts = self.ep_start[eps] + rng.integers(0, self.ep_len[eps] - length + 1)
        idx = torch.from_numpy(starts[:, None] + np.arange(length)).to(self.device)
        return self._gather(idx)


def _stack_rows(xs: list[np.ndarray], device: torch.device) -> torch.Tensor:
    """np.concatenate(xs) as a tensor on `device`, filled episode by episode: no second copy of the whole
    set in host memory (a few million steps of the 3187 ego features are ~18 GB, and allocating that
    much on the server ran at ~50 MB/s)."""
    n = sum(len(x) for x in xs)
    out = torch.empty((n, xs[0].shape[1]), dtype=torch.from_numpy(xs[0][:0]).dtype, device=device)
    i = 0
    for x in xs:
        out[i:i + len(x)] = torch.from_numpy(np.ascontiguousarray(x))
        i += len(x)
    return out


def hit_labels(obs: np.ndarray, rew: np.ndarray, hit_feature: int) -> tuple[np.ndarray, np.ndarray]:
    """Per step of one episode (T+1 rows, rew[0] = 0): 1 where the HP feature dropped, and the hit penalty
    paid there: minus the median reward of the episode's hit steps, to the nearest 0.5 (other rewards
    of those steps are small: chip damage, the alive bonus)."""
    hit = np.zeros(len(obs), np.float32)
    pen = np.zeros(len(obs), np.float32)
    if hit_feature < 0:
        return hit, pen
    hp = obs[:, hit_feature].astype(np.float32)
    hit[1:] = hp[1:] < hp[:-1] - 1e-3
    if hit.any():
        p = max(0.0, -float(np.median(rew[hit > 0])))
        pen = hit * (round(p * 2) / 2)
    return hit, pen
