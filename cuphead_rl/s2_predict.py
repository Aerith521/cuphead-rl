"""Saltbaker stage 2 (Regular; Expert's faster numbers: MODE_CONSTS): where every hazard will be, from the game's own attack code.

The motion rules come from the game (LevelProperties.Saltbaker, SaltbakerLevelJumper.arc_cr, SaltBakerLevelLeaf.move_cr,
SaltbakerLevelFeistTurret.shoot_cr / AniEvent_SpawnProjectile; see runs/stage2_attacks_20261215.md) and their numbers
were measured on 137 recorded stage-2 fights (scripts/s2_predict_eval.py checks the result):

- turret (enemy 140x200): fixed on the wall; when it fires it rises and sinks back (floor turrets y -283..-243,
  upper ones 283..307).
- turret bullet (16x16): a straight line at 465 px/s, aimed at the player's centre when it was fired; it leaves the
  turret 150 px along that line, so a bullet seen once already tells its direction.
- mint leaf (32x15): moves by its age alone: an eased swing 200 px right over ~12 steps, then left, ... (49 steps
  for two swings), falling 100-400 px/s with the swing, until it reaches the floor (y -363..-371) and stops hurting.
  Its phase is re-fitted every step from its last moves (a fraction of a step matters: it moves up to 26 px a step).
- jumper (56x56, rests on the floor at y -302): a parabola under -1423 px/s^2, launched at 1340 px/s (top y ~328,
  it hangs a step there), landing back at y -302 where the player stood when it jumped. The moment it jumps is the
  game's choice and is not predicted; once it moves, its whole flight is.
- a 56x56 first seen off screen (|x| > 650) is a phase-1 sugar cube still crossing: constant velocity.
- anything else: constant velocity from its last two positions (or still, if seen once).
(No swooper shows in the Regular stage-2 recordings, although the stage's properties list one.)

One step = 4 game frames = 1/15 s, as in the env.
"""
from __future__ import annotations

import numpy as np

from . import protocol as P

DT = 4 / 60
G_JUMPER = -1423.0
V0_JUMPER = 1340.0
FLOOR_REST = -302.0
LEAF_FLOOR = -363.0
BULLET_SPEED = 465.0
# Expert (the Hard block of LevelProperties.Saltbaker.GetMode, tools/gamecode/saltbaker_getmode_dump.txt): turret
# bullets at 556 px/s (Regular 465, and fired every 0.8 s instead of 1.8), two jumpers reaching the top in 0.75 s
# (apexTime; Regular one, 0.95 s): same height, so launch speed x 0.95/0.75 and gravity x (0.95/0.75)^2. Leaves are
# the same (3-5 a wave instead of 3-4). set_mode() swaps the constants; S2Predictor.update calls it when the game's
# difficulty (raw[P.I_MODE]) changes. Simple (0) keeps Regular's.
MODE_CONSTS = {
    1: dict(BULLET_SPEED=465.0, G_JUMPER=-1423.0, V0_JUMPER=1340.0),
    2: dict(BULLET_SPEED=556.0, G_JUMPER=-1423.0 * (0.95 / 0.75) ** 2, V0_JUMPER=1340.0 * 0.95 / 0.75),
}
_MODE = [1]


def set_mode(mode) -> None:
    """Regular (1) or Expert (2) constants, from the game's difficulty (anything else: Regular)."""
    m = 2 if int(mode) == 2 else 1
    if m != _MODE[0]:
        globals().update(MODE_CONSTS[m])
        _MODE[0] = m
TURRET_Y = {False: (-283.0, -243.0), True: (283.0, 307.0)}    # upper turret? -> lowest, highest y
# How far beyond its reported box a hazard still hurts (px, 90th percentile of the box gap at the hit over the
# recorded hits): mint leaves (their box lags their animation) and turrets (while they pop up to fire).
HURT_PAD = {"leaf": 18.0, "turret": 12.0}

# Mint leaf displacement per step by age (steps since it appeared at the ceiling), median of ~3000 leaves;
# the pattern repeats every 49 steps (two swings of 48 frames + 1 turning frame each).
LEAF_DX = np.array([5.1, 11.5, 17.2, 21.7, 24.7, 26.0, 25.6, 23.4, 19.6, 14.5, 8.4, 1.9, -3.4, -10.0, -15.9, -20.7,
                    -24.1, -25.9, -25.9, -24.1, -20.7, -15.9, -10.0, -3.4, 1.9, 8.4, 14.5, 19.6, 23.4, 25.6, 26.0,
                    24.7, 21.7, 17.2, 11.5, 5.1, -0.6, -6.8, -13.1, -18.5, -22.6, -25.2, -26.0, -24.7, -22.6, -18.5,
                    -13.1, -6.8, -0.6])
LEAF_DY = np.array([-9.6, -12.9, -16.2, -19.6, -22.9, -25.8, -23.8, -20.4, -17.1, -13.8, -10.4, -7.3, -8.8, -12.1,
                    -15.4, -18.8, -22.1, -25.4, -24.6, -21.2, -17.9, -14.6, -11.2, -7.9, -7.9, -11.2, -14.6, -17.9,
                    -21.3, -24.6, -25.4, -22.1, -18.8, -15.4, -12.1, -8.8, -7.3, -10.4, -13.8, -17.1, -20.4, -23.8,
                    -25.4, -22.1, -19.6, -16.2, -12.9, -9.6, -7.3])
LEAF_PERIOD = len(LEAF_DX)
_CX = np.concatenate([[0.0], np.cumsum(LEAF_DX)])      # leaf position by age over one period (age 0 = 0)
_CY = np.concatenate([[0.0], np.cumsum(LEAF_DY)])
_AGES = np.arange(LEAF_PERIOD + 1)


def leaf_offset(age) -> tuple[np.ndarray, np.ndarray]:
    """The leaf template's position at (fractional) age, relative to age 0."""
    age = np.asarray(age, np.float64)
    n, r = np.divmod(age, LEAF_PERIOD)
    return np.interp(r, _AGES, _CX) + n * _CX[-1], np.interp(r, _AGES, _CY) + n * _CY[-1]


def classify(kind: float, w: float, h: float) -> str:
    k = int(round(kind))
    if k == P.HAZ_ENEMY and abs(w - 140) < 8 and abs(h - 200) < 8:
        return "turret"
    if k in (P.HAZ_PROJECTILE, P.HAZ_PARRY):
        if abs(w - 16) < 3 and abs(h - 16) < 3:
            return "bullet"
        if abs(w - 32) < 3 and abs(h - 15) < 3:
            return "leaf"
        if abs(w - 56) < 4 and abs(h - 56) < 4:
            return "arc"          # a jumper (or a leftover sugar cube), told apart by how it moves
    return "other"


def box_gap(ax, ay, aw, ah, bx, by, bw, bh):
    """Distance between two centre/size boxes (0 when they touch); works on numpy arrays."""
    dx = np.maximum(0.0, np.abs(ax - bx) - (aw + bw) / 2)
    dy = np.maximum(0.0, np.abs(ay - by) - (ah + bh) / 2)
    return np.hypot(dx, dy)


class _Track:
    __slots__ = ("cls", "w", "h", "hist", "age", "flight", "phase")

    def __init__(self, cls, w, h):
        self.cls, self.w, self.h = cls, w, h
        self.hist: list[tuple[float, float]] = []   # last positions, one per step, newest last
        self.age = 0          # steps seen
        self.flight = 0       # jumper: steps in the air so far
        self.phase = None     # leaf: template age of its latest position (fractional)


class S2Predictor:
    """Feed every raw observation of the fight in order with update(raw); predict(H) then gives each visible
    hazard's box for the next H steps."""

    def __init__(self) -> None:
        self.tracks: dict[int, _Track] = {}
        self.turrets: list[tuple[float, float]] = []

    def reset(self) -> None:
        self.tracks.clear()
        self.turrets = []

    def update(self, raw: np.ndarray) -> None:
        if len(raw) > P.I_MODE:
            set_mode(raw[P.I_MODE])
        n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
        H = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
        ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64) if len(raw) >= P.OBS_LEN_V036 else np.arange(1, n + 1)
        seen = {}
        self.turrets = []
        for h, i in zip(H, ids):
            if int(round(h[4])) == P.HAZ_OWN_PARRY or i == 0:
                continue
            x, y, w, hh = (float(v) for v in h[:4])
            tr = self.tracks.get(int(i))
            new = tr is None
            if new:
                tr = _Track(classify(h[4], w, hh), w, hh)
                if tr.cls == "arc" and abs(x) > 650:
                    tr.cls = "other"          # a phase-1 sugar cube still crossing (sine path from off screen)
            tr.w, tr.h = w, hh
            if tr.cls == "leaf":
                if new and y > 440:
                    tr.phase = 0.0            # just appeared at the ceiling: age 0
                else:
                    tr.phase = self._leaf_phase(tr, x, y)
            elif tr.cls in ("arc", "jumper"):
                if abs(y - FLOOR_REST) < 3:
                    tr.cls, tr.flight = "jumper", 0
                else:
                    tr.flight += 1
                    if tr.cls == "arc" and len(tr.hist) >= 2:     # first seen in the air: is it a jumper's arc?
                        a = (y - 2 * tr.hist[-1][1] + tr.hist[-2][1]) / DT ** 2
                        tr.cls = "jumper" if abs(a - G_JUMPER) < 250 else "other"
            tr.hist = (tr.hist + [(x, y)])[-4:]
            tr.age += 1
            if tr.cls == "turret":
                self.turrets.append((x, y))
            seen[int(i)] = tr
        self.tracks = seen

    @staticmethod
    def _leaf_phase(tr: _Track, x: float, y: float):
        """Template age of the leaf's new position: the one whose last moves best match the observed ones, near
        the expected age if the leaf has been followed since it appeared (None while that is unknown)."""
        pts = np.array(tr.hist + [(x, y)])
        if len(pts) < 2:
            return None
        d = np.diff(pts, axis=0)[-3:]                    # (k, 2) last moves, oldest first
        k = len(d)
        if tr.phase is not None:
            cand = tr.phase + 1 + np.arange(-1.5, 1.51, 0.25)
        elif k >= 2:
            cand = np.arange(k, k + LEAF_PERIOD, 0.25)
        else:
            return None
        cand = cand[cand >= k]
        if len(cand) == 0:
            return tr.phase + 1 if tr.phase is not None else None
        ages = cand[:, None] - np.arange(k, -1, -1)[None, :]   # (C, k+1) ages of the last k+1 points
        ox, oy = leaf_offset(ages)
        e = ((np.diff(ox, axis=1) - d[None, :, 0]) ** 2 + (np.diff(oy, axis=1) - d[None, :, 1]) ** 2).sum(1)
        return float(cand[int(np.argmin(e))])

    def current(self) -> np.ndarray:
        """Boxes (N, 4) of the tracked hazards now, in the order predict() uses."""
        return np.array([[*t.hist[-1], t.w, t.h] for t in self.tracks.values()], np.float32).reshape(-1, 4)

    def predict(self, H: int) -> tuple[np.ndarray, list[str]]:
        """Boxes (H, N, 4) = centre x, y, w, h of every tracked hazard 1..H steps ahead (w = h = 0: gone),
        and each one's class."""
        trs = list(self.tracks.values())
        out = np.zeros((H, len(trs), 4), np.float32)
        ks = np.arange(1, H + 1) * DT
        for j, tr in enumerate(trs):
            x, y = tr.hist[-1]
            w, h = np.full(H, tr.w), np.full(H, tr.h)
            vx = vy = 0.0
            if len(tr.hist) >= 2:
                vx, vy = (x - tr.hist[-2][0]) / DT, (y - tr.hist[-2][1]) / DT
            if tr.cls == "turret":
                lo, hi = TURRET_Y[y > 0]
                xs, ys = np.full(H, x), np.clip(y + vy * ks, lo, hi)
            elif tr.cls == "bullet":
                if len(tr.hist) < 2 and self.turrets:
                    tx, ty = min(self.turrets, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
                    d = np.hypot(x - tx, y - ty)
                    if d > 1:
                        vx, vy = BULLET_SPEED * (x - tx) / d, BULLET_SPEED * (y - ty) / d
                xs, ys = x + vx * ks, y + vy * ks
            elif tr.cls == "leaf" and tr.phase is not None:
                ox, oy = leaf_offset(tr.phase + np.arange(0, H + 1))
                xs, ys = x + ox[1:] - ox[0], y + oy[1:] - oy[0]
                down = np.flatnonzero(ys <= LEAF_FLOOR)
                if len(down):                      # it stops at the floor and its collider goes off a step later
                    k0 = down[0]
                    ys[k0:] = ys[k0]
                    xs[k0:] = xs[k0]
                    w[k0 + 1:] = h[k0 + 1:] = 0.0
            elif tr.cls == "jumper" and tr.flight >= 1:
                if tr.flight == 1 or len(tr.hist) < 2:     # just took off: launch speed, less what it has climbed
                    vy = float(np.sqrt(max(V0_JUMPER ** 2 + 2 * G_JUMPER * (y - FLOOR_REST), 0.0)))
                else:
                    vy += G_JUMPER * DT / 2                     # the last step's average -> the velocity now
                xs, ys = x + vx * ks, y + vy * ks + G_JUMPER * ks ** 2 / 2
                landed = (vy + G_JUMPER * ks < 0) & (ys <= FLOOR_REST)
                if landed.any():
                    k0 = int(np.argmax(landed))
                    xs[k0:], ys[k0:] = xs[k0], FLOOR_REST
            else:
                xs, ys = x + vx * ks, y + vy * ks
            out[:, j] = np.stack([xs, ys, w, h], -1)
        return out, [t.cls for t in trs]


def predict_simple(hist_raw: list[np.ndarray], H: int, mode: str) -> np.ndarray:
    """Baselines for the evaluation: 'static' (hazards stay where they are) or 'linear' (constant velocity from the
    last two observations, matched by id). Boxes (H, N, 4)."""
    raw = hist_raw[-1]
    n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
    Hz = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64)
    keep = (np.round(Hz[:, 4]) != P.HAZ_OWN_PARRY) & (ids != 0)
    Hz, ids = Hz[keep], ids[keep]
    vel = np.zeros((len(Hz), 2))
    if mode == "linear" and len(hist_raw) >= 2:
        q = hist_raw[-2]
        m = min(int(q[P.I_N_HAZ]), P.MAX_HAZ)
        Q = q[P.HEADER:P.HEADER + m * P.HAZ_DIM].reshape(m, P.HAZ_DIM)
        qid = q[P.HAZ_ID0:P.HAZ_ID0 + m].astype(np.int64)
        pos = {int(i): (Q[k, 0], Q[k, 1]) for k, i in enumerate(qid) if i != 0}
        for k, i in enumerate(ids):
            if int(i) in pos:
                vel[k] = ((Hz[k, 0] - pos[int(i)][0]) / DT, (Hz[k, 1] - pos[int(i)][1]) / DT)
    ks = (np.arange(1, H + 1) * DT)[:, None]
    xs = Hz[None, :, 0] + vel[None, :, 0] * ks
    ys = Hz[None, :, 1] + vel[None, :, 1] * ks
    return np.stack([xs, ys, np.broadcast_to(Hz[:, 2], xs.shape), np.broadcast_to(Hz[:, 3], xs.shape)], -1)
