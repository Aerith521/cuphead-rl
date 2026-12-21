"""Danger heatmap for Saltbaker: a Transformer that reads every hazard the plugin reports and tells, for
any point of the arena, whether the player standing there would be touched within the next k steps.

The plugin gives the game's own state, so the input is a set of entities rather than pixels: one token
per tracked hazard (position, size, velocity, acceleration, class, parryable, how long it has existed),
one for the player and one for the boss (stage, current attack). A Transformer encoder lets the tokens
attend to each other (a bullet's path depends on the attack, the boss and where the player is). A query
decoder then answers "is point (x, y) touched within k steps by a player-sized box?": each query attends
to the tokens through attention whose keys and values also see where the token is relative to the query,
now and after k steps at its current velocity, so the network starts from simple physics and learns
what physics misses: bounces, turns, aimed shots and hazards that do not exist yet.

Training labels come from the recordings themselves: the hazard boxes the plugin reported k steps later.
Queries are drawn uniformly over the arena and around the hazards of the future step (where the edges of
danger are). The danger at a point also depends on the player's box (standing 50x105, smaller ducking or
rolling), which each query carries.

Asking a grid of queries gives a heatmap; asking the points the player can reach gives the safest place
to be (evaluate() measures both, against the plugin's boxes moved by their velocity).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import protocol as P
from .hazard_repr import CLASS_ENEMY, CLASS_OWN, CLASS_PROJ, HazardTracker, _classes

HORIZONS = (1, 2, 4, 6, 8)                     # steps of 4 frames: 0.07 .. 0.53 s
BOXES = ((50.0, 105.0), (50.0, 75.0), (50.0, 50.0))  # player collider: standing, then smaller (plugin 0.3.6)
BOX_P = (0.6, 0.2, 0.2)
X_RANGE, Y_RANGE = (-900.0, 900.0), (-480.0, 760.0)  # where queries are drawn (the arena, all stages)
SX, SY = 640.0, 360.0
REL = 200.0                                    # unit of relative offsets in the decoder
N_HAZ = P.MAX_HAZ
FH, FP, FB = 13, 14, 14                        # features of a hazard, player and boss token


# ---------------------------------------------------------------- tokens from raw observations
def _haz_features(tr: HazardTracker) -> tuple[np.ndarray, np.ndarray]:
    """The hazard tokens (16, FH) and their x, y, vx, vy (16, 4) after the tracker's latest update."""
    s, u = tr.state, tr.used
    f = np.zeros((N_HAZ, FH), np.float32)
    f[:, 0], f[:, 1], f[:, 2], f[:, 3] = s[:, 0] / SX, s[:, 1] / SY, s[:, 2] / SX, s[:, 3] / SY
    f[:, 4], f[:, 5] = np.clip(s[:, 6] / 64, -3, 3), np.clip(s[:, 7] / 64, -3, 3)
    f[:, 6], f[:, 7] = np.clip(tr.acc[:, 0] / 16, -3, 3), np.clip(tr.acc[:, 1] / 16, -3, 3)
    f[:, 8], f[:, 9], f[:, 10] = s[:, 4] == CLASS_ENEMY, s[:, 4] == CLASS_PROJ, s[:, 4] == CLASS_OWN
    f[:, 11] = s[:, 5] > 0
    f[:, 12] = np.minimum(tr.age, 30) / 30
    f[~u] = 0
    return f, np.where(u[:, None], s[:, [0, 1, 6, 7]], 0).astype(np.float32)


def _player_boss(raw: np.ndarray, prev: np.ndarray):
    """Raw observations (T, ...) and the ones a step earlier -> player tokens (T, FP), boss tokens (T, FB)
    and the x, y, vx, vy of both (T, 4) each."""
    T = len(raw)
    px, py = raw[:, P.I_P_X], raw[:, P.I_P_Y]
    has_box = raw.shape[1] >= P.OBS_LEN_V036
    pw = raw[:, P.PBOX0 + 2] if has_box else np.zeros(T, np.float32)
    ph = raw[:, P.PBOX0 + 3] if has_box else np.zeros(T, np.float32)
    pl = np.stack([px / SX, py / SY, (px - prev[:, P.I_P_X]) / 40, (py - prev[:, P.I_P_Y]) / 40,
                   raw[:, P.I_P_GROUNDED], raw[:, P.I_P_DASHING], raw[:, P.I_P_PARRYING], raw[:, P.I_P_DUCKING],
                   raw[:, P.I_P_VULNERABLE], raw[:, P.I_P_DJUMPED], raw[:, P.I_P_ROLLING],
                   pw / SX, ph / SY, (pw > 0).astype(np.float32)], -1).astype(np.float32)
    bx, by = raw[:, P.I_BOSS_X], raw[:, P.I_BOSS_Y]
    stage = raw[:, P.I_STAGE_ORD].astype(np.int64)
    st_oh = np.eye(4, dtype=np.float32)[np.clip(stage, 0, 3)] * (stage >= 0)[:, None]
    att = np.where(stage == 0, raw[:, P.I_BOSS_STATE], -1).astype(np.int64)
    at_oh = np.eye(5, dtype=np.float32)[np.clip(att, 0, 4)] * ((att >= 0) & (att < 5))[:, None]
    hpf = np.clip(raw[:, P.I_BOSS_HP] / np.maximum(raw[:, P.I_BOSS_HP_MAX], 1), 0, 1)
    boss = np.concatenate([np.stack([bx / SX, by / SY, (bx - prev[:, P.I_BOSS_X]) / 40,
                                     (by - prev[:, P.I_BOSS_Y]) / 40], -1), st_oh, at_oh, hpf[:, None]], -1).astype(np.float32)
    kp = np.stack([px, py, px - prev[:, P.I_P_X], py - prev[:, P.I_P_Y]], -1).astype(np.float32)
    kb = np.stack([bx, by, bx - prev[:, P.I_BOSS_X], by - prev[:, P.I_BOSS_Y]], -1).astype(np.float32)
    return pl, boss, kp, kb


class LiveTokens:
    """The same tokens as episode_tokens, one step at a time while playing: update() with each new raw
    observation (the first after a reset too) gives the model's inputs for that step, batch of one."""

    def __init__(self):
        self.tr = HazardTracker()
        self.prev = None

    def reset(self) -> None:
        self.tr = HazardTracker()
        self.prev = None

    def update(self, raw: np.ndarray):
        raw = np.asarray(raw, np.float32)
        if len(raw) < P.OBS_LEN:
            raw = np.concatenate([raw, np.zeros(P.OBS_LEN - len(raw), np.float32)])
        self.tr.update(raw)
        haz, kin_h = _haz_features(self.tr)
        prev = raw if self.prev is None else self.prev
        pl, boss, kp, kb = _player_boss(raw[None], prev[None])
        self.prev = raw
        kin = np.concatenate([kin_h, kp, kb])[None]
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
        return t(haz[None]), t(self.tr.used.copy()[None]), t(pl), t(boss), t(kin)


def episode_tokens(raw: np.ndarray) -> dict:
    """Runs the hazard tracker over one episode's raw observations (T, 220 or 240) and returns per step
    the tokens and the boxes needed for labels and baselines."""
    T = len(raw)
    tr = HazardTracker()
    haz = np.zeros((T, N_HAZ, FH), np.float32)
    kin = np.zeros((T, N_HAZ + 2, 4), np.float32)    # x, y, vx, vy of every token (hazards, player, boss)
    slot_box = np.zeros((T, N_HAZ, 4), np.float32)   # tracked boxes x, y, w, h
    slot_dmg = np.zeros((T, N_HAZ), bool)            # tracked and able to hurt (not the player's own shot)
    slot_acc = np.zeros((T, N_HAZ, 2), np.float32)
    age = np.zeros((T, N_HAZ), np.int16)
    hmask = np.zeros((T, N_HAZ), bool)
    for t in range(T):
        tr.update(raw[t])
        s, u = tr.state, tr.used
        haz[t], kin[t, :N_HAZ] = _haz_features(tr)
        slot_box[t] = np.where(u[:, None], s[:, :4], 0)
        slot_dmg[t] = u & (s[:, 4] != CLASS_OWN)
        slot_acc[t] = np.where(u[:, None], tr.acc, 0)
        age[t] = np.where(u, np.minimum(tr.age, 30000), 0)
        hmask[t] = u

    prev = np.concatenate([raw[:1], raw[:-1]])
    pl, boss, kin[:, N_HAZ], kin[:, N_HAZ + 1] = _player_boss(raw, prev)
    stage = raw[:, P.I_STAGE_ORD].astype(np.int64)

    # the plugin's boxes at each step: the labels of queries about that step
    n = np.minimum(raw[:, P.I_N_HAZ].astype(np.int64), N_HAZ)
    h = raw[:, P.HEADER:P.HEADER + N_HAZ * P.HAZ_DIM].reshape(T, N_HAZ, P.HAZ_DIM)
    present = np.arange(N_HAZ)[None] < n[:, None]
    dmg = present & (_classes(h[..., 4]) != CLASS_OWN)
    live = (raw[:, P.I_GLOBAL_SPEED] > 0) & (raw[:, P.I_P_HP] > 0)
    return {"haz": haz, "hmask": hmask, "player": pl, "boss": boss, "kin": kin,
            "boxes": h[..., :4].astype(np.float32), "dmg": dmg, "slot_box": slot_box, "slot_dmg": slot_dmg,
            "slot_acc": slot_acc, "age": age, "stage": stage, "live": live, "T": T}


def _tokens_from_file(path: str) -> dict:
    with np.load(path) as z:
        return episode_tokens(z["raw"])


def load_episodes(specs, val_every: int = 10, max_episodes: int | None = None, workers: int = 0):
    """Token dicts of the recorded episodes in these folders; every val_every-th episode of each folder
    goes to validation (the same split as the world model and the MLP danger model)."""
    from .dataset import episode_files, parse_spec
    tr_files, va_files = [], []
    for spec in specs:
        d, _ = parse_spec(spec)
        files = episode_files(d)[:max_episodes] if max_episodes else episode_files(d)
        for i, f in enumerate(files):
            (va_files if val_every and i % val_every == 0 else tr_files).append(str(f))
    if workers and workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            tr = list(ex.map(_tokens_from_file, tr_files, chunksize=8))
            va = list(ex.map(_tokens_from_file, va_files, chunksize=8))
    else:
        tr = [_tokens_from_file(f) for f in tr_files]
        va = [_tokens_from_file(f) for f in va_files]
    return tr, va


class MapData:
    """All episodes end to end on one device. A sample is a step where the game runs and the player is
    alive with at least one later step in the same episode."""

    KEYS = ("haz", "hmask", "player", "boss", "kin", "boxes", "dmg", "slot_box", "slot_dmg", "slot_acc", "age")

    def __init__(self, episodes: list[dict], device="cpu"):
        self.device = torch.device(device)
        cat = {k: np.concatenate([e[k] for e in episodes]) for k in self.KEYS}
        for k, v in cat.items():
            setattr(self, k, torch.from_numpy(v.astype(np.int64) if k == "age" else v).to(self.device))
        left = np.concatenate([e["T"] - 1 - np.arange(e["T"]) for e in episodes])
        self.left = torch.from_numpy(left).to(self.device)
        self.stage = np.concatenate([e["stage"] for e in episodes])
        live = np.concatenate([e["live"] for e in episodes])
        self.samples = np.flatnonzero(live & (left >= 1))
        self.samples_t = torch.from_numpy(self.samples).to(self.device)
        self.n_episodes = len(episodes)

    def __len__(self) -> int:
        return len(self.samples)

    def tokens(self, idx: torch.Tensor):
        return self.haz[idx], self.hmask[idx], self.player[idx], self.boss[idx], self.kin[idx]

    def queries(self, idx: torch.Tensor, n_q: int, horizons: tuple, gen: torch.Generator, p_near: float = 0.5):
        """Random queries about the states idx: (qx, qy, horizon index, box w, box h, label, valid)."""
        dev = self.device
        B = len(idx)
        H = torch.as_tensor(horizons, device=dev)
        hi = torch.randint(len(horizons), (B, n_q), device=dev, generator=gen)
        k = H[hi]
        valid = k <= self.left[idx][:, None]
        fut = torch.minimum(idx[:, None] + k, torch.full_like(k, len(self.left) - 1))
        fb, fd = self.boxes[fut], self.dmg[fut] & valid[..., None]               # (B, Q, 16, 4), (B, Q, 16)
        bsel = torch.multinomial(torch.as_tensor(BOX_P, device=dev), B * n_q, replacement=True, generator=gen).view(B, n_q)
        bw = torch.as_tensor([b[0] for b in BOXES], device=dev)[bsel]
        bh = torch.as_tensor([b[1] for b in BOXES], device=dev)[bsel]
        rnd = lambda *s: torch.rand(*s, device=dev, generator=gen)  # noqa: E731
        qx = X_RANGE[0] + rnd(B, n_q) * (X_RANGE[1] - X_RANGE[0])
        qy = Y_RANGE[0] + rnd(B, n_q) * (Y_RANGE[1] - Y_RANGE[0])
        slot = (rnd(B, n_q, N_HAZ) * fd).argmax(-1)                                 # a random dangerous box
        near = (rnd(B, n_q) < p_near) & fd.any(-1)
        hb = fb.gather(2, slot[..., None, None].expand(B, n_q, 1, 4))[:, :, 0]
        nx = hb[..., 0] + (rnd(B, n_q) * 2 - 1) * (hb[..., 2] / 2 + bw / 2 + 48)
        ny = hb[..., 1] + (rnd(B, n_q) * 2 - 1) * (hb[..., 3] / 2 + bh / 2 + 48)
        qx, qy = torch.where(near, nx, qx), torch.where(near, ny, qy)
        y = overlap(qx, qy, bw, bh, fb, fd)
        return qx, qy, hi, bw, bh, y, valid


def overlap(qx, qy, bw, bh, boxes, ok) -> torch.Tensor:
    """Does a bw x bh box centred at (qx, qy) touch any of the boxes (..., 16, 4) where ok?"""
    hx = (qx[..., None] - boxes[..., 0]).abs() * 2 < boxes[..., 2] + bw[..., None]
    hy = (qy[..., None] - boxes[..., 1]).abs() * 2 < boxes[..., 3] + bh[..., None]
    return (hx & hy & ok).any(-1)


# ---------------------------------------------------------------- model
@dataclass
class MapConfig:
    d_model: int = 128
    heads: int = 4
    enc_layers: int = 3
    dec_layers: int = 2
    fourier: int = 6
    horizons: tuple = HORIZONS

    @classmethod
    def from_dict(cls, d: dict) -> "MapConfig":
        names = {f.name for f in fields(cls)}
        c = cls(**{k: v for k, v in d.items() if k in names})
        c.horizons = tuple(c.horizons)
        return c


def _mlp(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, o), nn.SiLU(), nn.Linear(o, o))


class RelCrossBlock(nn.Module):
    """Cross-attention from queries to tokens whose keys and values also see the token's offset from the
    query, now and extrapolated k steps at its velocity; then a feed-forward layer."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln_q, self.ln_m = nn.LayerNorm(d), nn.LayerNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d) for _ in range(4))
        self.rel = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, 2 * d))
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x, mem, pad, rel):
        B, Q, d = x.shape
        N = mem.shape[1]
        q = self.wq(self.ln_q(x)).view(B, Q, self.h, self.dh)
        m = self.ln_m(mem)
        rk, rv = self.rel(rel).chunk(2, -1)                                   # (B, Q, N, d)
        k = (self.wk(m)[:, None] + rk).view(B, Q, N, self.h, self.dh)
        v = (self.wv(m)[:, None] + rv).view(B, Q, N, self.h, self.dh)
        s = torch.einsum("bqhd,bqnhd->bqhn", q, k) / math.sqrt(self.dh)
        s = s.masked_fill(pad[:, None, None, :], float("-inf"))
        a = torch.softmax(s, -1)
        o = torch.einsum("bqhn,bqnhd->bqhd", a, v).reshape(B, Q, d)
        x = x + self.wo(o)
        return x + self.ff(x)

    def forward_fast(self, x, mem, pad, rel):
        """The same as forward, rearranged for inference: the relative MLP's last layer is linear and
        feeds dot products, so it is applied to the query (per head) and to the attention-weighted sum
        instead of to every query-token pair (~20x fewer multiplications per pair)."""
        B, Q, d = x.shape
        N, h, dh = mem.shape[1], self.h, self.dh
        q = self.wq(self.ln_q(x)).view(B, Q, h, dh)
        m = self.ln_m(mem)
        z = nn.functional.silu(self.rel[0](rel))                              # (B, Q, N, d)
        w2, b2 = self.rel[2].weight, self.rel[2].bias                        # (2d, d), (2d,)
        wk2, wv2 = w2[:d].view(h, dh, d), w2[d:].view(h, dh, d)
        bk2, bv2 = b2[:d].view(h, dh), b2[d:].view(h, dh)
        qk = torch.einsum("bqhe,hed->bqhd", q, wk2)                            # query moved through the last layer
        s = (torch.einsum("bqhd,bqnd->bqhn", qk, z)
             + torch.einsum("bqhe,he->bqh", q, bk2)[..., None]
             + torch.einsum("bqhe,bnhe->bqhn", q, self.wk(m).view(B, N, h, dh))) / math.sqrt(dh)
        s = s.masked_fill(pad[:, None, None, :], float("-inf"))
        a = torch.softmax(s, -1)
        az = torch.einsum("bqhn,bqnd->bqhd", a, z)
        o = (torch.einsum("bqhn,bnhe->bqhe", a, self.wv(m).view(B, N, h, dh))
             + torch.einsum("bqhd,hed->bqhe", az, wv2) + bv2).reshape(B, Q, d)
        x = x + self.wo(o)
        return x + self.ff(x)


class DangerMap(nn.Module):
    def __init__(self, cfg: MapConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.haz_in, self.pl_in, self.boss_in = _mlp(FH, d), _mlp(FP, d), _mlp(FB, d)
        self.kind = nn.Parameter(torch.zeros(3, d))
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 2 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.enc_layers, enable_nested_tensor=False)
        self.register_buffer("freq", (2.0 ** torch.arange(cfg.fourier)) * math.pi, persistent=False)
        self.register_buffer("hsteps", torch.as_tensor(cfg.horizons, dtype=torch.float32), persistent=False)
        self.q_in = _mlp(4 * cfg.fourier + 4, d)
        self.h_emb = nn.Embedding(len(cfg.horizons), d)
        self.dec = nn.ModuleList(RelCrossBlock(d, cfg.heads) for _ in range(cfg.dec_layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))

    def encode(self, haz, hmask, player, boss, kin):
        tok = torch.cat([self.haz_in(haz) + self.kind[0], self.pl_in(player)[:, None] + self.kind[1],
                         self.boss_in(boss)[:, None] + self.kind[2]], 1)
        pad = torch.cat([~hmask, torch.zeros(len(hmask), 2, dtype=torch.bool, device=hmask.device)], 1)
        return self.enc(tok, src_key_padding_mask=pad), pad, kin

    def decode(self, enc, qx, qy, hi, bw, bh, fast: bool = False):
        mem, pad, kin = enc
        ux, uy = qx / SX, qy / SY
        ang = torch.stack([ux, uy], -1)[..., None] * self.freq                  # (B, Q, 2, F)
        four = torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)
        x = self.q_in(torch.cat([four, ux[..., None], uy[..., None], (bw / SX)[..., None], (bh / SY)[..., None]], -1))
        x = x + self.h_emb(hi)
        k = self.hsteps[hi][..., None]                                           # (B, Q, 1)
        dx = kin[:, None, :, 0] - qx[..., None]                                  # (B, Q, N)
        dy = kin[:, None, :, 1] - qy[..., None]
        rel = torch.stack([dx, dy, dx + k * kin[:, None, :, 2], dy + k * kin[:, None, :, 3]], -1) / REL
        rel = rel.clamp(-6, 6)
        for blk in self.dec:
            x = blk.forward_fast(x, mem, pad, rel) if fast else blk(x, mem, pad, rel)
        return self.head(x).squeeze(-1)

    def forward(self, tokens, qx, qy, hi, bw, bh):
        return self.decode(self.encode(*tokens), qx, qy, hi, bw, bh)


# ---------------------------------------------------------------- physics baselines and metrics
def physics_overlap(data: MapData, idx, qx, qy, hi, bw, bh, horizons, mode: str) -> torch.Tensor:
    """Baselines: the hazards tracked at step idx, left where they are ("static"), moved k steps at their
    velocity ("velocity"), or with their last change of velocity too ("accel")."""
    k = torch.as_tensor(horizons, device=data.device, dtype=torch.float32)[hi][..., None]   # (B, Q, 1)
    b = data.slot_box[idx][:, None].expand(-1, qx.shape[1], -1, -1).clone()               # (B, Q, 16, 4)
    if mode != "static":
        kin = data.kin[idx][:, None, :N_HAZ]
        b[..., 0] = b[..., 0] + k * kin[..., 2]
        b[..., 1] = b[..., 1] + k * kin[..., 3]
        if mode == "accel":
            acc = data.slot_acc[idx][:, None]
            b[..., 0] = b[..., 0] + k * (k + 1) / 2 * acc[..., 0]
            b[..., 1] = b[..., 1] + k * (k + 1) / 2 * acc[..., 1]
    ok = data.slot_dmg[idx][:, None].expand(-1, qx.shape[1], -1)
    return overlap(qx, qy, bw, bh, b, ok)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.empty(len(p))
    r[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = y.astype(bool)
    if not y.any():
        return float("nan")
    ys = y[np.argsort(-p, kind="mergesort")]
    return float((np.cumsum(ys) / np.arange(1, len(ys) + 1))[ys].mean())


def recall_at_precision(y: np.ndarray, p: np.ndarray, precision: float) -> float:
    """The model's recall at the highest threshold that keeps precision >= the given one."""
    y = y.astype(bool)
    if not y.any():
        return float("nan")
    ys = y[np.argsort(-p, kind="mergesort")]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    ok = np.flatnonzero(prec >= precision)
    return float(tp[ok[-1]] / ys.sum()) if len(ok) else 0.0


@torch.no_grad()
def predict(model: DangerMap, data: MapData, idx, qx, qy, hi, bw, bh, chunk: int = 512) -> torch.Tensor:
    model.eval()
    out = []
    for s in range(0, len(idx), chunk):
        sl = slice(s, s + chunk)
        with torch.autocast(data.device.type, dtype=torch.bfloat16, enabled=data.device.type == "cuda"):
            lg = model(data.tokens(idx[sl]), qx[sl], qy[sl], hi[sl], bw[sl], bh[sl])
        out.append(torch.sigmoid(lg.float()))
    return torch.cat(out)


def fixed_queries(data: MapData, n_states: int, n_q: int, horizons, seed: int = 123):
    gen = torch.Generator(device=data.device).manual_seed(seed)
    sel = np.linspace(0, len(data) - 1, min(n_states, len(data))).astype(np.int64)
    idx = data.samples_t[torch.as_tensor(sel, device=data.device)]
    return (idx, *data.queries(idx, n_q, horizons, gen))


def evaluate(model: DangerMap, data: MapData, n_states: int = 20000, n_q: int = 64, safe_states: int = 5000) -> dict:
    cfg = model.cfg
    idx, qx, qy, hi, bw, bh, y, valid = fixed_queries(data, n_states, n_q, cfg.horizons)
    p = predict(model, data, idx, qx, qy, hi, bw, bh)
    base = {m: physics_overlap(data, idx, qx, qy, hi, bw, bh, cfg.horizons, m) for m in ("static", "velocity", "accel")}
    # positives caused only by hazards that did not exist yet at the query's step
    k = torch.as_tensor(cfg.horizons, device=data.device)[hi]
    fut = torch.minimum(idx[:, None] + k, torch.full_like(k, len(data.left) - 1))
    fb, fd, fage = data.boxes[fut], data.dmg[fut], data.age[fut]
    hx = (qx[..., None] - fb[..., 0]).abs() * 2 < fb[..., 2] + bw[..., None]
    hy = (qy[..., None] - fb[..., 1]).abs() * 2 < fb[..., 3] + bh[..., None]
    cover = hx & hy & fd
    # boxes are in the plugin's order and ages in tracker slots: count a positive as "new" when no tracked
    # slot at the future step that is older than k covers the point
    old_slots = data.slot_dmg[fut] & (fage >= k[..., None])
    sb = data.slot_box[fut]
    old_cover = ((qx[..., None] - sb[..., 0]).abs() * 2 < sb[..., 2] + bw[..., None]) & \
                ((qy[..., None] - sb[..., 1]).abs() * 2 < sb[..., 3] + bh[..., None]) & old_slots
    spawned = cover.any(-1) & ~old_cover.any(-1)
    stage1 = torch.as_tensor(data.stage, device=data.device)[idx][:, None].expand_as(y) == 0

    res = {"states": int(len(idx)), "queries_per_state": n_q, "by_horizon": {}}
    V = valid.cpu().numpy()
    Y, Pn = y.cpu().numpy(), p.cpu().numpy()
    Hn, S1, SP = hi.cpu().numpy(), stage1.cpu().numpy(), spawned.cpu().numpy()
    Bn = {m: b.cpu().numpy() for m, b in base.items()}
    for i, h in enumerate(cfg.horizons):
        m = V & (Hn == i)
        yy, pp = Y[m], Pn[m]
        row = {"rate": float(yy.mean()), "auc": auc(yy, pp), "ap": average_precision(yy, pp),
               "recall@0.5": float(((pp >= 0.5) & yy).sum() / max(yy.sum(), 1)),
               "precision@0.5": float(((pp >= 0.5) & yy).sum() / max((pp >= 0.5).sum(), 1)),
               "stage1_auc": auc(Y[m & S1], Pn[m & S1]),
               "new_hazard_share": float(SP[m].sum() / max(yy.sum(), 1)),
               "new_hazard_recall@0.5": float(((Pn >= 0.5) & SP & m).sum() / max((SP & m).sum(), 1))}
        for name, b in Bn.items():
            bb = b[m]
            tp = (bb & yy).sum()
            prec = float(tp / max(bb.sum(), 1))
            row[name] = {"recall": float(tp / max(yy.sum(), 1)), "precision": prec,
                         "model_recall_at_same_precision": recall_at_precision(yy, pp, prec),
                         "new_hazard_recall": float((b & SP & m).sum() / max((SP & m).sum(), 1))}
        res["by_horizon"][str(h)] = row
    res["safe_spot"] = safe_spot_test(model, data, safe_states)
    return res


@torch.no_grad()
def safe_spot_test(model: DangerMap, data: MapData, n_states: int, horizon: int = 6) -> dict:
    """Stage 1, player vulnerable: among the points the player could reach (a lattice around it, not
    below the floor), which one stays untouched for `horizon` steps? The model's pick against staying,
    a random reachable point and the safest point by the velocity baseline."""
    cfg = model.cfg
    if horizon not in cfg.horizons:
        horizon = cfg.horizons[len(cfg.horizons) // 2]
    dev = data.device
    s1 = np.flatnonzero(data.stage[data.samples] == 0)
    if len(s1) == 0:
        return {}
    cand = data.samples[s1]
    vul = data.player[torch.as_tensor(cand, device=dev), 8].cpu().numpy() > 0
    left = data.left[torch.as_tensor(cand, device=dev)].cpu().numpy() >= horizon
    cand = cand[vul & left]
    if len(cand) == 0:
        return {}
    cand = cand[np.linspace(0, len(cand) - 1, min(n_states, len(cand))).astype(np.int64)]
    idx = torch.as_tensor(cand, device=dev)
    grounded_y = data.kin[data.samples_t, N_HAZ, 1][data.player[data.samples_t, 4] > 0]
    floor = float(torch.quantile(grounded_y[:200000].float(), 0.02)) if len(grounded_y) else -300.0
    dxs = torch.arange(-240, 241, 40, device=dev, dtype=torch.float32)
    dys = torch.arange(-120, 241, 60, device=dev, dtype=torch.float32)
    gx, gy = torch.meshgrid(dxs, dys, indexing="ij")
    gx, gy = gx.flatten(), gy.flatten()
    px, py = data.kin[idx, N_HAZ, 0], data.kin[idx, N_HAZ, 1]
    qx = (px[:, None] + gx).clamp(X_RANGE[0], X_RANGE[1])
    qy = torch.maximum(py[:, None] + gy, torch.full_like(py[:, None] + gy, floor))
    Q = qx.shape[1]
    bw = torch.full((len(idx), Q), BOXES[0][0], device=dev)
    bh = torch.full((len(idx), Q), BOXES[0][1], device=dev)
    # touched at any step up to the horizon
    truth = torch.zeros(len(idx), Q, dtype=torch.bool, device=dev)
    for s in range(1, horizon + 1):
        f = idx + s
        truth |= overlap(qx, qy, bw, bh, data.boxes[f][:, None].expand(-1, Q, -1, -1), data.dmg[f][:, None].expand(-1, Q, -1))
    # danger of a point = touched at any of the model's horizons up to this one
    safe_p = torch.ones(len(idx), Q, device=dev)
    phys = torch.zeros(len(idx), Q, dtype=torch.bool, device=dev)
    for i, h in enumerate(cfg.horizons):
        if h > horizon:
            continue
        hi = torch.full((len(idx), Q), i, device=dev)
        safe_p *= 1 - predict(model, data, idx, qx, qy, hi, bw, bh)
        phys |= physics_overlap(data, idx, qx, qy, hi, bw, bh, cfg.horizons, "velocity")
    p = 1 - safe_p
    dist = gx.abs() + gy.abs()
    stay = torch.argmin(dist).item()
    pick_model = torch.argmin(p + 1e-4 * dist, 1)
    pick_phys = torch.argmin(phys.float() + 1e-4 * dist, 1)
    pick_rand = torch.randint(Q, (len(idx),), device=dev, generator=torch.Generator(device=dev).manual_seed(0))
    take = lambda pick: truth.gather(1, pick[:, None])[:, 0].float().mean().item()  # noqa: E731
    return {"horizon": horizon, "states": int(len(idx)), "points": int(Q), "floor_y": floor,
            "touched_if_staying": truth[:, stay].float().mean().item(),
            "touched_random_point": take(pick_rand), "touched_velocity_pick": take(pick_phys),
            "touched_model_pick": take(pick_model), "touched_best_possible": truth.all(1).float().mean().item(),
            "model_says_safe_spot_exists": float((p.min(1).values < 0.1).float().mean().item())}


def report(res: dict) -> str:
    L = [f"{res['states']} validation states x {res['queries_per_state']} points; a point is 'touched' if a "
         f"player-sized box there overlaps a hazard k steps later (1 step = 4 frames)"]
    L.append(f"{'k':>3s} {'rate':>6s} {'AUC':>6s} {'AP':>6s} {'rec/prec@.5':>12s} | {'static rec/prec':>16s} "
             f"{'velocity rec/prec':>18s} {'accel rec/prec':>15s} | model recall at velocity's precision | "
             f"new hazards: share of touches, recall model / velocity")
    for h, r in res["by_horizon"].items():
        s, v, a = r["static"], r["velocity"], r["accel"]
        L.append(f"{h:>3s} {r['rate']:6.3f} {r['auc']:6.3f} {r['ap']:6.3f} {r['recall@0.5']:5.2f}/{r['precision@0.5']:4.2f}  | "
                 f"{s['recall']:7.2f}/{s['precision']:4.2f}    {v['recall']:9.2f}/{v['precision']:4.2f}    "
                 f"{a['recall']:6.2f}/{a['precision']:4.2f} | {v['model_recall_at_same_precision']:.2f} | "
                 f"{r['new_hazard_share']:.2f}, {r['new_hazard_recall@0.5']:.2f} / {v['new_hazard_recall']:.2f}")
    s = res.get("safe_spot")
    if s:
        L.append(f"safe spot, stage 1, {s['states']} states, {s['points']} reachable points, touched within "
                 f"{s['horizon']} steps: staying {s['touched_if_staying']:.1%}, random point {s['touched_random_point']:.1%}, "
                 f"velocity baseline's pick {s['touched_velocity_pick']:.1%}, model's pick {s['touched_model_pick']:.1%} "
                 f"(every point touched: {s['touched_best_possible']:.1%})")
    return "\n".join(L)


# ---------------------------------------------------------------- training
def train(train_data: MapData, val_data: MapData, cfg: MapConfig, run_dir: Path, steps: int = 30000,
          batch: int = 256, n_q: int = 128, lr: float = 3e-4, eval_every: int = 3000, seed: int = 0, log=print) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    dev = train_data.device
    model = DangerMap(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / max(steps, 1), 1.0)))))
    gen = torch.Generator(device=dev).manual_seed(seed)
    vq = fixed_queries(val_data, 4000, 64, cfg.horizons, seed=7)
    bce = nn.functional.binary_cross_entropy_with_logits
    amp = dev.type == "cuda"
    best, run, t0 = float("inf"), None, time.perf_counter()

    def val_loss() -> float:
        idx, qx, qy, hi, bw, bh, y, valid = vq
        p = predict(model, val_data, idx, qx, qy, hi, bw, bh).clamp(1e-6, 1 - 1e-6)
        l = -(y * p.log() + (~y) * (1 - p).log())
        return float((l * valid).sum() / valid.sum())

    for step in range(1, steps + 1):
        model.train()
        j = torch.randint(len(train_data), (batch,), device=dev, generator=gen)
        idx = train_data.samples_t[j]
        qx, qy, hi, bw, bh, y, valid = train_data.queries(idx, n_q, cfg.horizons, gen)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lg = model(train_data.tokens(idx), qx, qy, hi, bw, bh)
        loss = (bce(lg.float(), y.float(), reduction="none") * valid).sum() / valid.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % 200 == 0:
            log(f"step {step:6d} | loss {run:.4f} | lr {sched.get_last_lr()[0]:.1e} | {step / (time.perf_counter() - t0):.1f} steps/s")
        if step % eval_every == 0 or step == steps:
            v = val_loss()
            if v < best:
                best = v
                save(model, run_dir / "danger_map.pt", {"step": step, "val_loss": v})
            log(f"--- step {step}: val loss {v:.4f} (best {best:.4f})")
    model = load(run_dir / "danger_map.pt", dev)
    res = evaluate(model, val_data)
    res["best_val_loss"] = best
    return res


def save(model: DangerMap, path: Path, extra: dict | None = None) -> None:
    torch.save({"kind": "danger_map", "cfg": asdict(model.cfg), "model": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> DangerMap:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DangerMap(MapConfig.from_dict(ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# ---------------------------------------------------------------- pictures
@torch.no_grad()
def plot_heatmaps(model: DangerMap, data: MapData, path: Path, n: int = 4, horizons=(2, 6), cell: float = 20.0) -> None:
    """A few stage-1 validation moments: predicted danger over the arena for two horizons, with the
    hazards now (white) and where they really were k steps later (cyan), and the player (green)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    dev = data.device
    horizons = [h for h in horizons if h in model.cfg.horizons]
    s = data.samples[data.stage[data.samples] == 0]
    if len(s) == 0:
        s = data.samples
    left = data.left[torch.as_tensor(s, device=dev)].cpu().numpy()
    nh = data.hmask[torch.as_tensor(s, device=dev)].sum(1).cpu().numpy()
    s = s[(left >= max(horizons)) & (nh >= 4)]
    if len(s) == 0:
        return
    picks = s[np.linspace(0, len(s) - 1, n).astype(np.int64)]
    xs = torch.arange(X_RANGE[0], X_RANGE[1], cell, device=dev) + cell / 2
    ys = torch.arange(Y_RANGE[0], Y_RANGE[1], cell, device=dev) + cell / 2
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    fig, axes = plt.subplots(n, len(horizons), figsize=(6.5 * len(horizons), 4.2 * n), squeeze=False)
    for r, t in enumerate(picks):
        idx = torch.as_tensor([t], device=dev)
        enc = model.encode(*data.tokens(idx))
        for c, h in enumerate(horizons):
            qx, qy = gx.flatten()[None], gy.flatten()[None]
            hi = torch.full_like(qx, model.cfg.horizons.index(h), dtype=torch.long)
            bw, bh = torch.full_like(qx, BOXES[0][0]), torch.full_like(qx, BOXES[0][1])
            p = torch.sigmoid(model.decode(enc, qx, qy, hi, bw, bh)).view(len(ys), len(xs)).cpu().numpy()
            ax = axes[r, c]
            ax.imshow(p, origin="lower", extent=(X_RANGE[0], X_RANGE[1], Y_RANGE[0], Y_RANGE[1]), cmap="magma", vmin=0, vmax=1)
            for b, ok, col, ls in ((data.boxes[t], data.dmg[t], "white", "-"), (data.boxes[t + h], data.dmg[t + h], "cyan", "--")):
                for (x, y, w, hh), o in zip(b.cpu().numpy(), ok.cpu().numpy()):
                    if o:
                        ax.add_patch(Rectangle((x - w / 2, y - hh / 2), w, hh, fill=False, ec=col, ls=ls, lw=1))
            pxy = data.kin[t, N_HAZ, :2].cpu().numpy()
            ax.add_patch(Rectangle((pxy[0] - 25, pxy[1] - 52), 50, 105, fill=False, ec="lime", lw=1.5))
            ax.set_xlim(*X_RANGE)
            ax.set_ylim(*Y_RANGE)
            ax.set_title(f"step {int(t)}: danger within {h} steps ({h * 4 / 60:.2f} s)", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("predicted danger for a standing player (bright = touched); white: hazards now, "
                 "cyan dashed: hazards k steps later, green: player", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
