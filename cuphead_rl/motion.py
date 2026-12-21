"""Where will Ms. Chalice be? A small network that predicts the player's position (and collider height)
over the next STEPS steps, given her state now and the buttons pressed in those steps.

The danger heatmap (danger_map.py) says which points will be touched; to judge an action, the shield also
needs where that action takes the player. Movement in Cuphead is not a constant speed: jumps follow the
hold time, the double jump needs a new press, dashes last a fixed time, ducking shrinks the collider,
walls stop her. The recordings hold every (state, buttons, next positions), so the network learns it.

Input: position, velocity of this and the previous step, grounded / dashing / parrying / ducking /
vulnerable / double-jumped / rolling, collider height, stage, the buttons of the last two steps (a new
press differs from a held one) and the buttons of the next STEPS steps. Output per step k = 1..STEPS:
dx, dy from now and the collider height.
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
from .danger import ACT_DIM, encode_actions

STEPS = 6                 # 0.4 s: the default horizon (MotionConfig.steps; the planner uses 15 = 1 s)
UNIT = 100.0              # px per output unit
BOX_H = 105.0             # standing collider height
STATE_DIM = 6 + 7 + 2 + 4 + 2 * ACT_DIM


def state_features(raw: np.ndarray, prev: np.ndarray, prev2: np.ndarray, a_prev: np.ndarray, a_prev2: np.ndarray) -> np.ndarray:
    """(..., STATE_DIM) from the raw observations of this step and the two before it, and the actions
    (7 heads) pressed in the two steps before this one."""
    x, y = raw[..., P.I_P_X], raw[..., P.I_P_Y]
    vx, vy = x - prev[..., P.I_P_X], y - prev[..., P.I_P_Y]
    vx2, vy2 = prev[..., P.I_P_X] - prev2[..., P.I_P_X], prev[..., P.I_P_Y] - prev2[..., P.I_P_Y]
    flags = [raw[..., i] for i in (P.I_P_GROUNDED, P.I_P_DASHING, P.I_P_PARRYING, P.I_P_DUCKING,
                                   P.I_P_VULNERABLE, P.I_P_DJUMPED, P.I_P_ROLLING)]
    has_box = raw.shape[-1] >= P.OBS_LEN_V036
    bh = raw[..., P.PBOX0 + 3] if has_box else np.zeros(raw.shape[:-1], np.float32)
    stage = raw[..., P.I_STAGE_ORD].astype(np.int64)
    st = np.eye(4, dtype=np.float32)[np.clip(stage, 0, 3)] * (stage >= 0)[..., None]
    parts = [np.stack([x / 640, y / 360, np.clip(vx / 40, -3, 3), np.clip(vy / 40, -3, 3),
                       np.clip(vx2 / 40, -3, 3), np.clip(vy2 / 40, -3, 3)], -1),
             np.stack(flags, -1), np.stack([bh / BOX_H, (bh > 0).astype(np.float32)], -1), st,
             encode_actions(a_prev), encode_actions(a_prev2)]
    return np.concatenate(parts, -1).astype(np.float32)


def episode_samples(raw: np.ndarray, actions: np.ndarray, STEPS: int = STEPS) -> dict:
    """One recorded episode (raw (T+1, ...), pressed actions (T, 7)) -> per start step t: state, the
    actions of steps t..t+STEPS-1, targets (dx, dy, box h) at t+1..t+STEPS and which targets count
    (the game runs, the player is alive, the stage does not change, the box is known for box h)."""
    T = len(actions)
    raw = raw[:T + 1].astype(np.float32)
    zero = np.zeros((1, actions.shape[1]), actions.dtype)
    a_prev = np.concatenate([zero, actions[:-1]])
    a_prev2 = np.concatenate([zero, zero, actions[:-2]])[:T]
    prev = np.concatenate([raw[:1], raw[:-1]])
    prev2 = np.concatenate([raw[:1], raw[:1], raw[:-2]])
    state = state_features(raw[:T], prev[:T], prev2[:T], a_prev, a_prev2)
    pad = np.concatenate([actions, np.repeat(actions[-1:], STEPS, 0)])
    plan = np.stack([pad[t:t + STEPS] for t in range(T)]) if T else np.zeros((0, STEPS, 7), actions.dtype)
    fut = np.minimum(np.arange(T)[:, None] + np.arange(1, STEPS + 1)[None], T)        # (T, STEPS)
    x, y = raw[:, P.I_P_X], raw[:, P.I_P_Y]
    has_box = raw.shape[1] >= P.OBS_LEN_V036
    bh = raw[:, P.PBOX0 + 3] if has_box else np.zeros(T + 1, np.float32)
    tgt = np.stack([(x[fut] - x[:T, None]) / UNIT, (y[fut] - y[:T, None]) / UNIT, bh[fut] / BOX_H], -1)
    live = (raw[:, P.I_GLOBAL_SPEED] > 0) & (raw[:, P.I_P_HP] > 0)
    stage = raw[:, P.I_STAGE_ORD]
    inside = np.arange(T)[:, None] + np.arange(1, STEPS + 1)[None] <= T
    ok = inside & live[:T, None] & np.minimum.accumulate(live[fut], 1) & (stage[fut] == stage[:T, None])
    ok &= (np.abs(tgt[..., 0]) < 12) & (np.abs(tgt[..., 1]) < 12)                     # no teleports
    box_ok = ok & (bh[fut] > 0)
    return {"state": state, "plan": encode_actions(plan).reshape(T, -1), "tgt": tgt.astype(np.float32),
            "ok": ok, "box_ok": box_ok, "stage": stage[:T].astype(np.int64)}


def _from_file(path: str, steps: int = STEPS) -> dict:
    with np.load(path) as z:
        return episode_samples(z["raw"], S.masks_to_actions(z["masks"]), steps)


def load(specs, val_every: int = 10, max_episodes: int | None = None, workers: int = 8, steps: int = STEPS):
    """Train and validation sample dicts; the validation episodes are the same as the danger models'."""
    from concurrent.futures import ProcessPoolExecutor

    from .dataset import episode_files, parse_spec
    tr, va = [], []
    for spec in specs:
        d, _ = parse_spec(spec)
        files = episode_files(d)[:max_episodes] if max_episodes else episode_files(d)
        for i, f in enumerate(files):
            (va if val_every and i % val_every == 0 else tr).append(str(f))
    with ProcessPoolExecutor(workers) as ex:
        out = [list(ex.map(_from_file, fs, [steps] * len(fs), chunksize=8)) for fs in (tr, va)]
    cat = lambda eps: {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}  # noqa: E731
    return cat(out[0]), cat(out[1])


@dataclass
class MotionConfig:
    hidden: int = 256
    layers: int = 3
    steps: int = STEPS  # steps ahead it predicts, from as many planned actions

    @classmethod
    def from_dict(cls, d: dict) -> "MotionConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class MotionModel(nn.Module):
    def __init__(self, cfg: MotionConfig):
        super().__init__()
        self.cfg = cfg
        self.steps = cfg.steps
        d, layers = STATE_DIM + self.steps * ACT_DIM, []
        for _ in range(cfg.layers):
            layers += [nn.Linear(d, cfg.hidden), nn.SiLU()]
            d = cfg.hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, self.steps * 3))

    def forward(self, state, plan):
        """(B, STATE_DIM), (B, steps * ACT_DIM) -> (B, steps, 3): dx, dy in UNIT px, box h / BOX_H."""
        return self.net(torch.cat([state, plan], -1)).view(-1, self.steps, 3)

    @torch.no_grad()
    def predict_px(self, state: np.ndarray, plans: np.ndarray) -> np.ndarray:
        """One state (STATE_DIM,) and n plans (n, steps, 7) -> (n, steps, 3): dx, dy in px, box h in px."""
        s = torch.as_tensor(state, dtype=torch.float32)[None].expand(len(plans), -1)
        p = torch.as_tensor(encode_actions(plans).reshape(len(plans), -1))
        out = self.forward(s, p).numpy().copy()
        out[..., :2] *= UNIT
        out[..., 2] = np.clip(out[..., 2], 0.3, 1.2) * BOX_H
        return out


def loss_fn(out, tgt, ok, box_ok):
    pos = nn.functional.smooth_l1_loss(out[..., :2], tgt[..., :2], reduction="none", beta=0.1).sum(-1)
    box = nn.functional.smooth_l1_loss(out[..., 2], tgt[..., 2], reduction="none", beta=0.1)
    return (pos * ok).sum() / ok.sum().clamp(min=1) + (box * box_ok).sum() / box_ok.sum().clamp(min=1)


@torch.no_grad()
def evaluate(model: MotionModel, va: dict, n: int = 200000) -> dict:
    """Position error (px) per step ahead: the model against 'keeps the current velocity'."""
    model.eval()
    idx = np.linspace(0, len(va["state"]) - 1, min(n, len(va["state"]))).astype(np.int64)
    s, p = torch.as_tensor(va["state"][idx]), torch.as_tensor(va["plan"][idx])
    out = torch.cat([model(s[i:i + 8192], p[i:i + 8192]) for i in range(0, len(idx), 8192)]).numpy()
    tgt, ok, box_ok = va["tgt"][idx], va["ok"][idx], va["box_ok"][idx]
    err = np.linalg.norm(out[..., :2] - tgt[..., :2], axis=-1) * UNIT
    vel = va["state"][idx][:, 2:4] * 40
    STEPS = model.steps
    k = np.arange(1, STEPS + 1)[None, :, None]
    cv = np.linalg.norm(vel[:, None] * k / UNIT - tgt[..., :2], axis=-1) * UNIT
    berr = np.abs(out[..., 2] - tgt[..., 2]) * BOX_H
    res = {}
    for j in range(STEPS):
        m, mb = ok[:, j], box_ok[:, j]
        res[j + 1] = {"median": float(np.median(err[m, j])), "p90": float(np.percentile(err[m, j], 90)),
                      "const_vel_median": float(np.median(cv[m, j])), "const_vel_p90": float(np.percentile(cv[m, j], 90)),
                      "box_h_mae": float(berr[mb, j].mean()) if mb.any() else float("nan")}
    return res


def report(res: dict) -> str:
    lines = ["position error in px (median / 90th percentile): model | keeps its velocity; collider height error"]
    for k, r in res.items():
        lines.append(f"  {k} step{'s' if int(k) > 1 else ' '}  {r['median']:5.1f} / {r['p90']:5.1f}  |  "
                     f"{r['const_vel_median']:5.1f} / {r['const_vel_p90']:5.1f}   box h {r['box_h_mae']:.1f}")
    return "\n".join(lines)


def train(tr: dict, va: dict, run_dir: Path, cfg: MotionConfig | None = None, steps: int = 6000,
          batch: int = 4096, lr: float = 1e-3, seed: int = 0, log=print) -> MotionModel:
    cfg = cfg or MotionConfig()
    torch.manual_seed(seed)
    model = MotionModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    keep = np.flatnonzero(tr["ok"][:, 0])
    rng = np.random.default_rng(seed)
    T = {k: torch.as_tensor(v) for k, v in tr.items() if k != "stage"}
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        i = torch.as_tensor(rng.choice(keep, batch))
        loss = loss_fn(model(T["state"][i], T["plan"][i]), T["tgt"][i], T["ok"][i].float(), T["box_ok"][i].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps:
            log(f"step {step:6d} | loss {loss.item():.4f} | {time.perf_counter() - t0:.0f}s")
    run_dir.mkdir(parents=True, exist_ok=True)
    save(model, run_dir / "motion.pt")
    return model


def save(model: MotionModel, path: Path) -> None:
    torch.save({"kind": "motion", "cfg": asdict(model.cfg), "model": model.state_dict()}, path)


def load_model(path) -> MotionModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MotionModel(MotionConfig.from_dict(ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.eval()
