"""How well does the world model predict the fight? Open-loop tests on held-out episodes.

The model watches `context` real steps, then imagines `horizon` more from the real actions alone
(no further observations). Its predictions are compared with what really happened, and with the
simplest baseline, "nothing changes" (repeat the last observation). At frame_skip 4, 15 steps are
1 second of game time.
"""
from __future__ import annotations

import numpy as np
import torch

from .env import SX, SY  # the same scale in every fight's features
from .layouts import GOOPY, Layout, for_obs_dim
from .world_model import SequenceData, WorldModel

# Goopy names, kept for older callers; the code below uses the layout of the model's features
I_PLAYER_HP = GOOPY.player_hp
I_BOSS_HP = GOOPY.boss_hp
KEY_FEATURES = list(GOOPY.key_features)
HIT_REWARD = -1.0             # a step reward at or below this means the player was hit (Goopy -1, Saltbaker -2/-3)


def groups(lay: Layout) -> dict[str, slice]:
    return {"player": lay.player, "boss": lay.boss, "hazards": lay.hazards}


def rollouts(wm: WorldModel, data: SequenceData, context: int, horizon: int, count: int,
             seed: int = 0, sample: bool = True, chunk: int = 256) -> dict[str, torch.Tensor]:
    w = data.episode_windows(context + horizon, count, seed)
    out = {"obs": [], "reward": [], "p_low": [], "p_hit": [], "cont": []}
    torch.manual_seed(seed)
    for i in range(0, count, chunk):
        part = {k: v[i:i + chunk] for k, v in w.items()}
        p = wm.open_loop(part["obs"], part["act"], part["first"], context, sample=sample)
        for k in out:
            out[k].append(p[k])
    pred = {k: torch.cat(v) for k, v in out.items()}
    return {"pred_obs": pred["obs"], "pred_rew": pred["reward"], "pred_cont": pred["cont"],
            "pred_p_hit": pred["p_hit"], "pos": w["pos"],
            "real_obs": w["obs"][:, context:], "real_rew": w["rew"][:, context:],
            "real_cont": w["cont"][:, context:], "last_obs": w["obs"][:, context - 1:context],
            "context_obs": w["obs"][:, :context]}


def evaluate(wm: WorldModel, data: SequenceData, context: int = 32, horizon: int = 60, count: int = 512,
             seed: int = 0, sample: bool = True, steps=(1, 5, 15, 30, 60)) -> dict[str, float]:
    was_training = wm.training
    wm.eval()
    r = rollouts(wm, data, context, horizon, count, seed, sample)
    wm.train(was_training)
    po, ro, lo = r["pred_obs"], r["real_obs"], r["last_obs"].expand_as(r["real_obs"])
    lay = for_obs_dim(wm.obs_dim)
    i_bhp = lay.boss_hp
    m: dict[str, float] = {}
    for h in steps:
        if h > horizon:
            continue
        i = h - 1
        for g, sl in groups(lay).items():
            m[f"mse_{g}@{h}"] = ((po[:, i, sl] - ro[:, i, sl]) ** 2).mean().item()
            m[f"mse_{g}@{h}_still"] = ((lo[:, i, sl] - ro[:, i, sl]) ** 2).mean().item()
        pos = lambda o: torch.stack([o[:, i, 0] * SX, o[:, i, 1] * SY], -1)  # noqa: E731
        m[f"player_pos_err@{h}"] = (pos(po) - pos(ro)).norm(dim=-1).mean().item()
        m[f"player_pos_err@{h}_still"] = (pos(lo) - pos(ro)).norm(dim=-1).mean().item()
        m[f"boss_hp_err@{h}"] = (po[:, i, i_bhp] - ro[:, i, i_bhp]).abs().mean().item()
        m[f"boss_hp_err@{h}_still"] = (lo[:, i, i_bhp] - ro[:, i, i_bhp]).abs().mean().item()

    # "will the player be hit within the next second?" (15 steps), from imagination alone: yes when
    # the model expects at least half a hit (sum over steps of P(reward <= -1))
    k = min(15, horizon)
    real_hit = (r["real_rew"][:, :k] <= HIT_REWARD).any(1)
    pred_hit = r["pred_p_hit"][:, :k].sum(1) >= 0.5
    tp = (real_hit & pred_hit).sum().item()
    m["hit_1s_base_rate"] = real_hit.float().mean().item()
    m["hit_1s_recall"] = tp / max(real_hit.sum().item(), 1)
    m["hit_1s_precision"] = tp / max(pred_hit.sum().item(), 1)
    # damage dealt over the next second (positive reward), predicted vs real
    dmg = lambda x: x[:, :k].clamp(min=0).sum(1)  # noqa: E731
    m["damage_1s_abs_err"] = (dmg(r["pred_rew"]) - dmg(r["real_rew"])).abs().mean().item()
    m["damage_1s_mean"] = dmg(r["real_rew"]).mean().item()
    if lay.hit_hp >= 0:
        m.update(hit_metrics(r, lay))
    return m


HIT_HORIZONS = (6, 12)  # 0.4 s and 0.8 s: the danger models report the same


def real_hits(r: dict, lay: Layout) -> torch.Tensor:
    """(N, H) 1 where the player's HP feature dropped on arriving at that imagined step."""
    hp = torch.cat([r["last_obs"], r["real_obs"]], 1)[..., lay.hit_hp]
    return (hp[:, 1:] < hp[:, :-1] - 1e-3).float()


def live_windows(r: dict, lay: Layout) -> torch.Tensor:
    """Windows whose last observed step has the game running and the player alive (the danger models'
    samples are the same kind of step)."""
    last = r["last_obs"][:, 0]
    return (last[:, lay.speed] > 0) & (last[:, lay.hit_hp] > 0)


def window_stage(r: dict, lay: Layout) -> np.ndarray:
    if lay.stage < 0:
        return np.full(len(r["last_obs"]), -1)
    oh = r["last_obs"][:, 0, lay.stage:lay.stage + 4].cpu().numpy()
    return np.where(oh.sum(1) > 0, oh.argmax(1), -1)


def risk(p_hit: torch.Tensor, h: int) -> torch.Tensor:
    """P(at least one hit in the first h steps) from per-step hit probabilities."""
    return 1.0 - torch.prod(1.0 - p_hit[:, :h].clamp(0, 1), 1)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (rank form, ties averaged); nan without both classes."""
    y = np.asarray(y, bool)
    p = np.asarray(p, np.float64)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    sp = p[order]
    ranks = np.empty(len(p))
    # average rank of each run of equal scores
    bounds = np.flatnonzero(np.r_[True, sp[1:] != sp[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        ranks[order[a:b]] = (a + b - 1) / 2 + 1
    n1 = y.sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, bool)
    if not y.any():
        return float("nan")
    o = np.argsort(-np.asarray(p), kind="mergesort")
    tp = np.cumsum(y[o])
    prec = tp / np.arange(1, len(y) + 1)
    return float(prec[y[o]].mean())


def recall_at_precision(y: np.ndarray, p: np.ndarray, prec: float = 0.5) -> float:
    y = np.asarray(y, bool)
    o = np.argsort(-np.asarray(p), kind="mergesort")
    tp = np.cumsum(y[o])
    ok = np.flatnonzero(tp / np.arange(1, len(y) + 1) >= prec)
    return float(tp[ok[-1]] / max(y.sum(), 1)) if len(ok) else 0.0


def hit_metrics(r: dict, lay: Layout, horizons=HIT_HORIZONS) -> dict[str, float]:
    """Will the player lose HP within h steps? Imagined risk vs what happened, over live windows:
    AUC (ranking), AP, recall at precision 0.5, and calibration (predicted vs real hits per step over
    the first 15 steps), and the AUC at the first horizon per boss stage."""
    live = live_windows(r, lay).cpu().numpy()
    real = real_hits(r, lay).cpu()
    p = r["pred_p_hit"].float().cpu()
    stage = window_stage(r, lay)
    m: dict[str, float] = {"hit_windows": float(live.sum())}
    if not live.any():
        return m
    k = min(15, real.shape[1])
    m["hit_rate_real"] = real[live, :k].mean().item()
    m["hit_rate_pred"] = p[live, :k].mean().item()
    for h in horizons:
        if h > real.shape[1]:
            continue
        y = (real[:, :h].sum(1) > 0).numpy()[live]
        sc = risk(p, h).numpy()[live]
        m[f"hit_base@{h}"] = float(y.mean())
        m[f"hit_auc@{h}"] = auc(y, sc)
        m[f"hit_ap@{h}"] = average_precision(y, sc)
        m[f"hit_recall_p50@{h}"] = recall_at_precision(y, sc)
        m[f"hit_risk_mean@{h}"] = float(sc.mean())
        if h == horizons[0]:
            for s in range(4):
                sel = stage[live] == s
                if sel.sum() and y[sel].sum() >= 5:
                    m[f"hit_auc@{h}_stage{s + 1}"] = auc(y[sel], sc[sel])
                    m[f"hit_n@{h}_stage{s + 1}"] = float(sel.sum())
    return m


def report(m: dict[str, float]) -> str:
    """A small table: model vs. 'nothing changes' at each horizon."""
    hs = sorted({int(k.split("@")[1].split("_")[0]) for k in m if k.startswith("player_pos_err@")})
    lines = ["steps ahead (15 = 1 s)    " + "".join(f"{h:>16d}" for h in hs)]
    rows = [("player position error", "player_pos_err", "{:.1f}"), ("boss HP error", "boss_hp_err", "{:.3f}"),
            ("player features MSE", "mse_player", "{:.4f}"), ("boss features MSE", "mse_boss", "{:.4f}"),
            ("hazard features MSE", "mse_hazards", "{:.4f}")]
    for label, key, fmt in rows:
        cells = "".join(f"{(fmt.format(m[f'{key}@{h}']) + ' / ' + fmt.format(m[f'{key}@{h}_still'])):>16s}"
                        for h in hs)
        lines.append(f"{label:26s}" + cells)
    lines.append("(each cell: model / 'nothing changes' baseline; position in game units, arena ~1280 wide)")
    lines.append(f"hit within 1 s: recall {m['hit_1s_recall']:.2f}, precision {m['hit_1s_precision']:.2f} "
                 f"(happens in {m['hit_1s_base_rate']:.0%} of windows); damage over 1 s: abs err "
                 f"{m['damage_1s_abs_err']:.3f} (mean {m['damage_1s_mean']:.3f})")
    if m.get("hit_windows", 0) > 0:
        lines.append(hit_report(m))
    return "\n".join(lines)


def hit_report(m: dict[str, float]) -> str:
    hs = [h for h in HIT_HORIZONS if f"hit_auc@{h}" in m]
    parts = [f"{h / 15:.1f} s: AUC {m[f'hit_auc@{h}']:.3f} AP {m[f'hit_ap@{h}']:.3f} "
             f"recall@prec0.5 {m[f'hit_recall_p50@{h}']:.2f} (base {m[f'hit_base@{h}']:.1%})" for h in hs]
    out = ["HP lost within " + " | ".join(parts),
           f"hits per step (first 15 steps): predicted {m['hit_rate_pred']:.4f} vs real {m['hit_rate_real']:.4f} "
           f"({m['hit_rate_pred'] / max(m['hit_rate_real'], 1e-9):.2f}x), {m['hit_windows']:.0f} live windows"]
    st = [f"stage {s}: {m[f'hit_auc@{hs[0]}_stage{s}']:.3f}" for s in range(1, 5) if hs and f"hit_auc@{hs[0]}_stage{s}" in m]
    if st:
        out.append(f"AUC at {hs[0] / 15:.1f} s by stage: " + ", ".join(st))
    return "\n".join(out)


def plot(wm: WorldModel, data: SequenceData, path, context: int = 32, horizon: int = 60, count: int = 4,
         seed: int = 1) -> None:
    """Real vs imagined traces for a few windows: player x/y, boss HP, reward."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wm.eval()
    r = rollouts(wm, data, context, horizon, count, seed, sample=True)
    full = torch.cat([r["context_obs"], r["real_obs"]], 1).cpu().numpy()
    pred = r["pred_obs"].cpu().numpy()
    t_ctx = np.arange(context + horizon) - context + 1
    t_img = np.arange(1, horizon + 1)
    lay = for_obs_dim(wm.obs_dim)
    rows = [("player x", lambda o: o[..., 0] * SX), ("player y", lambda o: o[..., 1] * SY),
            ("boss HP", lambda o: o[..., lay.boss_hp]),
            ("player HP", lambda o: o[..., lay.player_hp] * lay.player_hp_scale)]
    fig, ax = plt.subplots(len(rows) + 1, count, figsize=(4 * count, 11), squeeze=False)
    for j in range(count):
        for i, (label, f) in enumerate(rows):
            ax[i, j].plot(t_ctx, f(full[j]), "k-", lw=1.2, label="real")
            ax[i, j].plot(t_img, f(pred[j]), "C1-", lw=1.2, label="imagined")
            ax[i, j].axvspan(t_ctx[0], 0, color="0.9")
            if j == 0:
                ax[i, j].set_ylabel(label)
        ax[-1, j].plot(t_img, r["real_rew"][j].cpu().numpy(), "k.", ms=4, label="real")
        ax[-1, j].plot(t_img, r["pred_rew"][j].cpu().numpy(), "C1.", ms=4, label="imagined")
        ax[-1, j].set_xlabel("steps after the model stops seeing the game (15 = 1 s)")
        if j == 0:
            ax[-1, j].set_ylabel("reward")
    ax[0, 0].legend(loc="best")
    fig.suptitle("world model: grey = observed context, then imagined from actions only")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
