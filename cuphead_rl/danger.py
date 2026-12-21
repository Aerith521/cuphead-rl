"""Supervised danger model for Saltbaker: will the player be hit within the next few steps?

Every recorded step says whether the player lost HP soon after, so the recordings label themselves.
Input: the env's features with hazard velocities (331) of this step and the step before (so the model
also sees how velocities change), plus up to K planned actions: the buttons of the next K steps, any
number of which may be left out. Output: one logit per horizon, "HP lost within h steps".

Trained with a random number of the planned actions given, one model answers three questions:
  - given nothing: how dangerous is this moment, whatever the player does next (as the policy plays)?
  - given the next action: how dangerous is pressing this now?  (a safety critic / action shield)
  - given K actions: how dangerous is this short plan?           (for searching dodges)
How much better the last two predict than the first measures how much of getting hit the player's own
next moves decide, which is what a dodging policy can change.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import protocol as P
from . import salt_env as S

HORIZONS = (2, 4, 6, 8, 12)    # steps of 4 frames: 0.13, 0.27, 0.4, 0.53, 0.8 s
MAIN_H = 6                     # 0.4 s: the horizon reported first
FREE_HEADS = (0, 1, 2, 4, 5)   # left/right, up/down, jump, dash, EX (shoot and lock are fixed by the button rules)
HEAD_SIZES = tuple(int(S.ACTION_NVEC[h]) for h in FREE_HEADS)
ACT_DIM = sum(HEAD_SIZES)      # 12
_OFFS = np.cumsum((0,) + HEAD_SIZES[:-1])


def encode_actions(a: np.ndarray) -> np.ndarray:
    """(..., 7) actions -> (..., 12) one-hot over the free heads."""
    a = np.asarray(a)
    out = np.zeros(a.shape[:-1] + (ACT_DIM,), np.float32)
    for k, h in enumerate(FREE_HEADS):
        np.put_along_axis(out, (_OFFS[k] + a[..., h].astype(np.int64))[..., None], 1.0, axis=-1)
    return out


def candidate_plans(k: int) -> np.ndarray:
    """Every combination of left/right, up/down, jump and dash (no EX), each held for k steps:
    (36, k, 7) actions."""
    out = []
    for x in range(HEAD_SIZES[0]):
        for y in range(HEAD_SIZES[1]):
            for jump in range(2):
                for dash in range(2):
                    a = np.zeros(len(S.ACTION_NVEC), np.int64)
                    a[0], a[1], a[2], a[4] = x, y, jump, dash
                    out.append(np.repeat(a[None], k, 0))
    return np.stack(out)


@dataclass
class DangerConfig:
    obs_dim: int = S.OBS_DIM
    stack: int = 2             # this step's features and the previous step's
    k_plan: int = 4            # planned actions the model can be given (4 steps = 0.27 s)
    horizons: tuple = HORIZONS
    hidden: int = 512
    layers: int = 3

    @classmethod
    def from_dict(cls, d: dict) -> "DangerConfig":
        names = {f.name for f in fields(cls)}
        c = cls(**{k: v for k, v in d.items() if k in names})
        c.horizons = tuple(c.horizons)
        return c


class DangerModel(nn.Module):
    def __init__(self, cfg: DangerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.obs_dim * cfg.stack + cfg.k_plan * (ACT_DIM + 1)
        layers = []
        for _ in range(cfg.layers):
            layers += [nn.Linear(d, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.SiLU()]
            d = cfg.hidden
        layers.append(nn.Linear(d, len(cfg.horizons)))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """state (B, obs_dim * stack), plan (B, k_plan, 13): one-hot buttons + 'given' flag -> logits (B, H)."""
        return self.net(torch.cat([state, plan.flatten(1)], -1))


def plan_tensor(actions_enc: torch.Tensor, given: torch.Tensor) -> torch.Tensor:
    """(B, K, 12) encoded actions and (B, K) 0/1 'given' -> (B, K, 13) model input."""
    g = given.float()[..., None]
    return torch.cat([actions_enc * g, g], -1)


class DangerData:
    """All episodes laid end to end. Samples are steps with an action while the game runs (not frozen
    by a hit pause or a stage change) and the player is alive."""

    def __init__(self, episodes: list[dict], cfg: DangerConfig, device="cpu"):
        H = cfg.horizons
        obs, act, left, first, lab, val, stage, live = [], [], [], [], [], [], [], []
        for ep in episodes:
            o, raw, a = ep["obs"], ep["raw"], ep["actions"]
            T = len(a)
            if o.shape[1] != cfg.obs_dim:
                raise ValueError(f"episode has {o.shape[1]} features, the model takes {cfg.obs_dim}")
            hp = raw[:, P.I_P_HP].astype(np.float64)
            t = np.arange(T + 1)
            ae = np.zeros((T + 1, ACT_DIM), np.float32)
            ae[:T] = encode_actions(a)
            y = np.zeros((T + 1, len(H)), np.float32)
            ok = np.zeros((T + 1, len(H)), np.float32)
            low = hp.copy()  # lowest HP over the next d steps
            d = 0
            for i, h in enumerate(H):
                while d < h:
                    d += 1
                    low[:T + 1 - d] = np.minimum(low[:T + 1 - d], hp[d:])
                hit = low < hp
                # a window cut off by the end of a truncated episode is unknown, unless the hit came first
                y[:, i] = hit
                ok[:, i] = (t + h <= T) | bool(ep.get("terminated", False)) | hit
            ok[T] = 0
            obs.append(o.astype(np.float32))
            act.append(ae)
            left.append(T - t)
            f = np.zeros(T + 1, bool)
            f[0] = True
            first.append(f)
            lab.append(y)
            val.append(ok)
            stage.append(raw[:, P.I_STAGE_ORD].astype(np.int64))
            live.append((t < T) & (raw[:, P.I_GLOBAL_SPEED] > 0) & (hp > 0))
        self.cfg = cfg
        self.device = torch.device(device)
        to = lambda xs, dt=None: torch.from_numpy(np.concatenate(xs) if dt is None else np.concatenate(xs).astype(dt)).to(self.device)  # noqa: E731
        self.obs, self.act = to(obs), to(act)
        self.left, self.first = to(left, np.int64), to(first)
        self.y, self.ok = to(lab), to(val)
        self.stage = np.concatenate(stage)
        live = np.concatenate(live) & (np.concatenate(val).sum(1) > 0)
        self.samples = np.flatnonzero(live)
        self.samples_t = torch.from_numpy(self.samples).to(self.device)
        self.n_episodes = len(episodes)

    def __len__(self) -> int:
        return len(self.samples)

    def state(self, idx: torch.Tensor) -> torch.Tensor:
        parts, cur = [], idx
        for s in range(self.cfg.stack):
            if s:
                cur = torch.where(self.first[cur], cur, cur - 1)
            parts.append(self.obs[cur])
        return torch.cat(parts, -1)

    def plan_actions(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The K actions really pressed from idx on, and which of them exist (same episode)."""
        ks = torch.arange(self.cfg.k_plan, device=self.device)
        pi = (idx[:, None] + ks).clamp(max=len(self.obs) - 1)
        exists = ks[None] < self.left[idx][:, None]
        return self.act[pi], exists

    def batch(self, idx: torch.Tensor, n_given: torch.Tensor):
        acts, exists = self.plan_actions(idx)
        given = exists & (torch.arange(self.cfg.k_plan, device=self.device)[None] < n_given[:, None])
        return self.state(idx), plan_tensor(acts, given), self.y[idx], self.ok[idx]


def masked_bce(logits: torch.Tensor, y: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    l = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (l * ok).sum() / ok.sum().clamp(min=1.0)


# ---------------------------------------------------------------- metrics
def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.empty(len(p))
    r[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    if y.sum() == 0:
        return float("nan")
    ys = y[np.argsort(-p, kind="mergesort")]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float(prec[ys].mean())


@torch.no_grad()
def predict(model: DangerModel, data: DangerData, idx: np.ndarray, n_given: int, chunk: int = 16384) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(idx), chunk):
        i = torch.as_tensor(idx[s:s + chunk], device=data.device)
        st, pl, _, _ = data.batch(i, torch.full((len(i),), n_given, device=data.device))
        out.append(torch.sigmoid(model(st, pl)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(model.cfg.horizons)))


@torch.no_grad()
def plan_risk(model: DangerModel, data: DangerData, idx: np.ndarray, plans: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Risk (B, n_plans, H) of each candidate plan (n_plans, K, 7) in each sampled state."""
    model.eval()
    K = model.cfg.k_plan
    pe = torch.as_tensor(encode_actions(plans), device=data.device)                       # (n, K, 12)
    pl = plan_tensor(pe, torch.ones(pe.shape[:2], device=data.device))                    # (n, K, 13)
    out = []
    for s in range(0, len(idx), chunk):
        i = torch.as_tensor(idx[s:s + chunk], device=data.device)
        st = data.state(i)                                                                # (b, D)
        b, n = len(i), len(plans)
        logits = model(st[:, None].expand(b, n, st.shape[-1]).reshape(b * n, -1),
                       pl[None].expand(b, n, K, pl.shape[-1]).reshape(b * n, K, -1))
        out.append(torch.sigmoid(logits).reshape(b, n, -1).cpu().numpy())
    return np.concatenate(out)


def evaluate(model: DangerModel, data: DangerData, max_samples: int = 200_000, avoid_samples: int = 20_000) -> dict:
    """Metrics on (a stride of) the data's samples: per horizon and number of planned actions given."""
    cfg = model.cfg
    idx = data.samples[np.linspace(0, len(data.samples) - 1, min(max_samples, len(data.samples))).astype(np.int64)]
    y, ok = data.y[torch.as_tensor(idx, device=data.device)].cpu().numpy(), data.ok[torch.as_tensor(idx, device=data.device)].cpu().numpy()
    st1 = data.stage[idx] == 0
    res = {"samples": int(len(idx)), "horizons": list(cfg.horizons), "by_given": {}}
    for g in sorted({0, 1, cfg.k_plan}):
        p = predict(model, data, idx, g)
        rows = {}
        for i, h in enumerate(cfg.horizons):
            m = ok[:, i] > 0
            for name, sel in (("all", m), ("stage1", m & st1)):
                yy, pp = y[sel, i], p[sel, i]
                if len(yy) == 0:
                    continue
                pos = pp >= 0.5
                rows[f"{name}@{h}"] = {
                    "rate": float(yy.mean()), "auc": auc(yy, pp), "ap": average_precision(yy, pp),
                    "recall": float((pos & (yy > 0)).sum() / max((yy > 0).sum(), 1)),
                    "precision": float((pos & (yy > 0)).sum() / max(pos.sum(), 1)),
                    "brier": float(np.mean((pp - yy) ** 2)), "n": int(len(yy))}
        res["by_given"][str(g)] = rows
    # could another short plan have avoided it? (stage 1, the player not invincible)
    hi = list(cfg.horizons).index(MAIN_H) if MAIN_H in cfg.horizons else len(cfg.horizons) // 2
    vul = data.obs[torch.as_tensor(idx, device=data.device), 10].cpu().numpy() > 0   # player feature 10: vulnerable
    cand = idx[st1 & vul & (ok[:, hi] > 0)]
    if len(cand):
        cand = cand[np.linspace(0, len(cand) - 1, min(avoid_samples, len(cand))).astype(np.int64)]
        r = plan_risk(model, data, cand, candidate_plans(cfg.k_plan))[:, :, hi]               # (b, 36)
        actual = predict(model, data, cand, cfg.k_plan)[:, hi]
        yc = data.y[torch.as_tensor(cand, device=data.device), hi].cpu().numpy() > 0
        res["avoid"] = {
            "horizon": cfg.horizons[hi], "n": int(len(cand)), "hit_rate": float(yc.mean()),
            "risk_actual_plan": float(actual.mean()), "risk_best_plan": float(r.min(1).mean()),
            "risk_mean_plan": float(r.mean(1).mean()),
            "hits_with_a_safe_plan": float((r[yc].min(1) < 0.2).mean()) if yc.any() else float("nan"),
            "states_where_all_plans_risky": float((r.min(1) > 0.5).mean()),
        }
    return res


def report(res: dict) -> str:
    lines = [f"{res['samples']} validation samples; columns: rate of hits / ROC AUC / average precision / "
             f"recall, precision at p >= 0.5"]
    for g, rows in res["by_given"].items():
        lines.append(f"-- given {g} planned action{'s' if g != '1' else ''}")
        for key, m in rows.items():
            lines.append(f"  {key:10s} rate {m['rate']:.3f}  AUC {m['auc']:.3f}  AP {m['ap']:.3f}  "
                         f"recall {m['recall']:.2f}  precision {m['precision']:.2f}")
    a = res.get("avoid")
    if a:
        lines.append(f"-- stage 1, player vulnerable, hit within {a['horizon']} steps ({a['n']} states, "
                     f"{a['hit_rate']:.1%} hit): risk of the plan actually played {a['risk_actual_plan']:.3f}, "
                     f"of the safest of 36 held plans {a['risk_best_plan']:.3f}, average plan {a['risk_mean_plan']:.3f}; "
                     f"hits where some plan had risk < 0.2: {a['hits_with_a_safe_plan']:.0%}; "
                     f"states where every plan has risk > 0.5: {a['states_where_all_plans_risky']:.1%}")
    return "\n".join(lines)


# ---------------------------------------------------------------- training
def train(train_data: DangerData, val_data: DangerData, cfg: DangerConfig, run_dir: Path, steps: int = 20000,
          batch: int = 4096, lr: float = 3e-4, eval_every: int = 2000, seed: int = 0, log=print) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    dev = train_data.device
    model = DangerModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(s / max(steps, 1), 1.0))))
    gen = torch.Generator(device=dev).manual_seed(seed)
    vidx = val_data.samples[np.linspace(0, len(val_data) - 1, min(100_000, len(val_data))).astype(np.int64)]
    vidx_t = torch.as_tensor(vidx, device=dev)
    best, t0, run = float("inf"), time.perf_counter(), 0.0

    def val_loss() -> float:
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for g in sorted({0, 1, cfg.k_plan}):
                for s in range(0, len(vidx_t), 16384):
                    i = vidx_t[s:s + 16384]
                    st, pl, y, ok = val_data.batch(i, torch.full((len(i),), g, device=dev))
                    tot += masked_bce(model(st, pl), y, ok).item() * len(i)
        model.train()
        return tot / (len(vidx_t) * len({0, 1, cfg.k_plan}))

    for step in range(1, steps + 1):
        j = torch.randint(len(train_data), (batch,), device=dev, generator=gen)
        idx = train_data.samples_t[j]
        n_given = torch.randint(cfg.k_plan + 1, (batch,), device=dev, generator=gen)
        st, pl, y, ok = train_data.batch(idx, n_given)
        loss = masked_bce(model(st, pl), y, ok)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 200 == 0:
            log(f"step {step:6d} | loss {run:.4f} | lr {sched.get_last_lr()[0]:.1e} | {step / (time.perf_counter() - t0):.1f} steps/s")
        if step % eval_every == 0 or step == steps:
            v = val_loss()
            if v < best:
                best = v
                save(model, run_dir / "danger.pt", {"step": step, "val_loss": v})
            log(f"--- step {step}: val loss {v:.4f} (best {best:.4f})")
    model = load(run_dir / "danger.pt", dev)
    res = evaluate(model, val_data)
    res["best_val_loss"] = best
    return res


def save(model: DangerModel, path: Path, extra: dict | None = None) -> None:
    torch.save({"kind": "danger", "cfg": asdict(model.cfg), "model": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> DangerModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DangerModel(DangerConfig.from_dict(ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# ---------------------------------------------------------------- shield for live play
class Shield:
    """Overrides risky actions while playing. Each step the model scores the policy's action held for
    its K planned steps and 36 held alternatives (P(hit within `horizon` steps)); when the policy's is
    above tau and an alternative is safer by at least margin, the safest alternative's first buttons
    are pressed instead (shoot and lock stay as the policy's, which the button rules fix anyway)."""

    def __init__(self, model: "DangerModel", horizon: int = 6, tau: float = 0.25, margin: float = 0.1):
        self.model = model.eval()
        cfg = model.cfg
        self.hidx = cfg.horizons.index(horizon) if horizon in cfg.horizons else len(cfg.horizons) // 2
        self.horizon = cfg.horizons[self.hidx]
        self.tau, self.margin, self.K = tau, margin, cfg.k_plan
        self.cands = candidate_plans(self.K)
        self.cand_enc = torch.as_tensor(encode_actions(self.cands))
        self.given = torch.ones(len(self.cands) + 1, self.K)
        self.reset()

    def reset(self) -> None:
        self.prev = None

    @torch.no_grad()
    def risks(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Risk of `action` held, then of each of the 36 candidate plans: (37,)."""
        prev = obs if self.prev is None else self.prev
        parts = [obs, prev][:self.model.cfg.stack]
        state = torch.as_tensor(np.concatenate(parts), dtype=torch.float32)[None]
        own = torch.as_tensor(encode_actions(np.repeat(np.asarray(action)[None], self.K, 0)))[None]
        plans = plan_tensor(torch.cat([own, self.cand_enc]), self.given)
        p = torch.sigmoid(self.model(state.expand(len(plans), -1), plans))[:, self.hidx]
        return p.numpy()

    def __call__(self, obs: np.ndarray, action: np.ndarray, raw=None) -> tuple[np.ndarray, float, bool]:
        """(action to press, its risk, whether the shield replaced the policy's action). raw is unused
        (map_shield.MapShield needs it)."""
        p = self.risks(obs, action)
        self.prev = np.asarray(obs, np.float32)
        self.own_risk = float(p[0])  # the policy's own action, for blocked_cost
        j = int(np.argmin(p[1:]))
        if p[0] > self.tau and p[1 + j] < p[0] - self.margin:
            a = self.cands[j, 0].copy()
            a[3], a[6] = action[3], action[6]
            return a, float(p[1 + j]), True
        return np.asarray(action), float(p[0]), False

    def observe(self, obs: np.ndarray, action: np.ndarray, raw=None) -> float:
        """Risk of the policy's own action, without changing it (for the unshielded comparison)."""
        p = self.risks(obs, action)[0]
        self.prev = np.asarray(obs, np.float32)
        return float(p)


def shield_cost(shield, risk: float, replaced: bool, penalty: float, blocked_cost: float, info: dict) -> float:
    """Reward taken from the policy when the shield replaced its action: a flat penalty plus blocked_cost
    times the risk the shield took away (policy's action minus the one pressed). info gets "blocked_risk"."""
    if not replaced:
        return 0.0
    blocked = max(0.0, float(getattr(shield, "own_risk", risk)) - float(risk))
    info["blocked_risk"] = blocked
    return penalty + blocked_cost * blocked


class ShieldWrapper:
    """Puts a Shield between a policy and the env, for training or evaluation. The policy's action
    (after the env's button rules) is checked; if the shield replaces it, the replacement is played and
    the reward drops by `penalty`, so a policy trained behind the shield still learns to stop picking
    actions the shield has to catch. The shield counts as part of the environment: PPO keeps the
    policy's own action and log-probability. Wrap it around the EpisodeRecorder, so recordings hold the
    buttons really pressed and the env's own reward. info gets "shielded" (0/1) and "risk".

    blocked_cost: the reward also drops by blocked_cost x (risk of the policy's action - risk of the action
    pressed instead), the expected damage the shield saved it from (use the env's hit penalty). A flat
    `penalty` alone told the policy a risky action costs almost nothing."""

    def __init__(self, env, shield, penalty: float = 0.1, blocked_cost: float = 0.0):  # Shield or MapShield
        self.env, self.shield, self.penalty, self.blocked_cost = env, shield, float(penalty), float(blocked_cost)
        self._obs = None

    def __getattr__(self, name):  # client, observation_space, action_space, set_curriculum, ...
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.shield.reset()
        self._obs = obs
        return obs, info

    def step(self, action):
        a = self.env.effective_action(action)
        a2, risk, replaced = self.shield(self._obs, a, raw=getattr(self.env, "_raw", None))
        obs, r, term, trunc, info = self.env.step(a2)
        self._obs = obs
        info = dict(info)
        info["shielded"], info["risk"] = int(replaced), risk
        return obs, r - shield_cost(self.shield, risk, replaced, self.penalty, self.blocked_cost, info), term, trunc, info

    def close(self):
        self.env.close()
