"""Saltbaker stage 3 (PhaseThree, Regular): where every hazard will be, from the game's attack code and the recorded
stage-3 fights (data/salt_stage3_v1, the stage-3 network's ~29000 episodes).

What hurts in stage 3 (1200 episodes of salt_stage3_v1 at 1 HP, 167 hits): the bouncing body 61%, the pizza-cutter
wheels 22%, turret bullets 17%.

- the body (SaltbakerLevelBouncer.jump_cr): four enemy boxes that move as one: 220x300 (230x300 in some frames), and
  550x40 / 350x100 / 40x350 with their centres 65 below / 25 above / 25 below it (BODY_DY). Each round:
    * it appears at y ~700 right above the player (jump_cr reads her position) and drops straight down, its y
      falling 8 px/step more every step (initDropYGravity);
    * it lands (the 220x300 box's centre at -156) and leaves sideways in a random direction (Rand.Bool): both
      directions are predicted (two copies of the body) until it has moved;
    * it bounces: 9.5 px/frame sideways (38 a step), falling 11.1 px/step more every step (jumpGravity), turned
      back at the walls (|x| 760, per frame); the landing frame (3..6 frames after the last sample in the air,
      Euler) sets the landing step's sideways move, 1 or 2 samples on the ground and the launch: the sprite jumps
      76 px up and 29.9 px sideways, then flies (LAND_PHASES, fitted on 734 landings); ~3 bounces, then it
      explodes and a new round starts 3.5 s later. Inside the launch step it stands on the ground until the jump
      (frame_spans tells the shield, which otherwise interpolates a step linearly).
- cutter wheel (SaltbakerLevelCutter, projectile 100x100): stands still for 11 samples where it appears, then rolls
  on the floor (y -344) at 18.3 px/step, to either side (half each, both predicted until it moves); past |x| 765
  rolling outwards it rolls back the next step (sometimes standing one step at the edge).
- bullet (20x20, some pink): the stage-2 turrets' parting shots at the stage's start, straight lines at 31 px/step
  (465 px/s) aimed at the player: seen once, it is taken as flying at her.
- turret (enemy 140x200): the stage-2 turrets during the first steps; still.
- anything else: constant velocity from its last two positions (or still, if seen once).

One step = 4 game frames = 1/15 s, as in the env. Accuracy on 600 recorded episodes (scripts/s3_predict_check.py):
9 steps ahead p50/p90 px: body 0.2/0.5 (constant velocity 500/1083), wheels 0/9, bullets 0/0.
"""
from __future__ import annotations

import numpy as np

from . import protocol as P

DT = 4 / 60
BODY_DY = {(220, 300): 0.0, (230, 300): 0.0, (550, 40): -65.0, (350, 100): 25.0, (40, 350): -25.0}
G_BOUNCE = -11.1              # px/step^2 while it bounces
G_DROP = -8.0                 # px/step^2 in the opening drop
VX_BOUNCE = 38.0              # px/step sideways while it bounces
DROP_Y = 600.0                # first seen above this and not moving sideways: the opening drop
WHEEL_Y = -344.0
WHEEL_V = 18.3
WHEEL_TURN = 765.0           # rolling outwards past this, it rolls back the next step
WHEEL_START = 11             # samples it stands still after appearing
BULLET_V = 31.0
# How far beyond its reported box a hazard still hurts (px): the gap the shield predicts in the step of each recorded
# hit (600 episodes, real buttons): body 32 of 39 at 0, the rest 3.6..13.4 (she stands up / walks next to the brim on
# the ground) -> 6 + the 8 px margin covers all; bullets and wheels all at 0..0.8
HURT_PAD: dict[str, float] = {"body": 6.0}


def classify(kind: float, w: float, h: float) -> str:
    k = int(round(kind))
    sz = (int(round(w / 10) * 10), int(round(h / 10) * 10))
    if k == P.HAZ_ENEMY:
        if sz in BODY_DY:
            return "body"
        if sz == (140, 200):
            return "turret"
    if k in (P.HAZ_PROJECTILE, P.HAZ_PARRY):
        if sz == (100, 100):
            return "wheel"
        if w < 30 and h < 30:
            return "bullet"
    return "other"


def body_dy(w: float, h: float) -> float:
    return BODY_DY.get((int(round(w / 10) * 10), int(round(h / 10) * 10)), 0.0)


G_FRAME = G_BOUNCE / 16        # px/frame^2 (one step = 4 frames, Euler: a step's move changes by 16 g)
VX_FRAME = VX_BOUNCE / 4       # px/frame sideways
X_CLAMP = 760.0                # per frame: past it, it is put back at it and turns (mean error 0.5 px at the walls)
GROUND_Y = -155.7
# Landing, by the frame L its fall reaches the ground counted from the last sample in the air (Euler from that
# sample's move; it is always 3..6): the landing step's sideways move, steps on the ground (the landing sample
# included), the launch step's (rise, sideways move: a 76 px up / 29.9 px sideways jump of the sprite + its flight),
# the step after's rise; from then on the rise falls 11.1 px a step. Measured on 734 landings, no exceptions.
LAND_PHASES = {3: (30.5, 1, 99.1, 39.4, 85.6), 4: (40.0, 1, 76.0, 29.9, 88.4),
               5: (49.5, 2, 143.3, 58.4, 80.1), 6: (59.0, 2, 121.6, 48.9, 82.8)}
DROP_LAND = (0.0, 1, 121.6, 48.9, 82.8)        # the landing after the drop (120 of 123): either direction


def _xmove(x: float, d: float, frames: int) -> tuple[float, float]:
    """`frames` frames sideways in direction d (+-1), clamped at +-X_CLAMP where it turns."""
    for _ in range(frames):
        x += d * VX_FRAME
        if abs(x) > X_CLAMP:
            x, d = np.sign(x) * X_CLAMP, -d
    return x, d


def _land_frame(y: float, dy: float) -> int:
    """Frames from a sample in the air (last move dy) until its fall reaches the ground."""
    v = (dy + 6 * G_FRAME) / 4          # its velocity at that sample (Euler: a step moves 4 v0 + 10 g)
    for L in range(1, 64):
        v += G_FRAME
        y += v
        if y <= GROUND_Y:
            return L
    return 64


def body_path(hist: list[tuple[float, float]], H: int, drop: bool) -> list[np.ndarray]:
    """The 220x300 box's centre 1..H steps ahead, (H, 4) per branch = x, y, a, b: one branch while it bounces, two
    (left, right) while its direction is not known (the drop and its landing; the number of branches depends on
    the state alone, not on H). a, b: inside the step into a sample, frames 1..a are still at the previous sample
    (the launch: it stands on the ground until the sprite jumps), from frame b on it is at this one (the landing
    frame); linear in between. hist: its centre over the last steps, newest last."""
    x, y = hist[-1]
    dx, dy = (x - hist[-2][0], y - hist[-2][1]) if len(hist) >= 2 else (0.0, 2.0 - G_DROP if drop else 0.0)
    on_ground = abs(y - GROUND_Y) < 1.0
    if not on_ground and (drop or abs(dx) < 0.5):              # dropping straight down
        out = _blank(H)
        k = 0
        while k < H:
            dy += G_DROP
            if y + dy <= GROUND_Y:
                y = GROUND_Y
                out[k, :2] = x, y
                k += 1
                break
            y += dy
            out[k, :2] = x, y
            k += 1
        return [_launch(out.copy(), k, x, s, DROP_LAND, H) for s in (-1.0, 1.0)]
    if on_ground:
        prev_ground = len(hist) >= 2 and abs(hist[-2][1] - GROUND_Y) < 1.0
        if len(hist) >= 2 and abs(dx) < 0.5 and not prev_ground:   # landed from the drop: leaves either way
            return [_launch(_blank(H), 0, x, s, DROP_LAND, H) for s in (-1.0, 1.0)]
        # landed from a bounce: its phase from the landing step's sideways move
        if prev_ground and len(hist) >= 3:
            land_dx, side, left = hist[-2][0] - hist[-3][0], np.sign(hist[-2][0] - hist[-3][0]), 0
        else:
            land_dx, side, left = dx, np.sign(dx), 1
        L = min(LAND_PHASES, key=lambda q: abs(LAND_PHASES[q][0] - abs(land_dx)))
        ph = LAND_PHASES[L]
        if prev_ground:
            left = 0
        else:
            left = ph[1] - 1
        out = _blank(H)
        k = 0
        while k < H and left > 0:
            out[k, :2] = x, GROUND_Y
            k += 1
            left -= 1
        if side == 0:
            return [_launch(out.copy(), k, x, s, ph, H) for s in (-1.0, 1.0)]
        return [_launch(out, k, x, side, ph, H)]
    side = np.sign(dx)
    after = None
    if len(hist) >= 2 and abs(hist[-2][1] - GROUND_Y) < 1.0:     # this is a launch sample: its next rise is set
        after = min(LAND_PHASES.values(), key=lambda q: abs(q[2] - dy))[4]
    return [_flight(_blank(H), 0, x, y, side, dy, H, after)]


def _blank(H: int) -> np.ndarray:
    out = np.empty((H, 4))
    out[:, 2], out[:, 3] = 0.0, 4.0
    return out


def _launch(out, k, x, side, ph, H):
    """From the ground: the launch step (the sprite's 29.9 px jump sideways and 76 px up, then its first frames of
    flight: rise ph[2], sideways ph[3] in all), the next step (rise ph[4]), then the flight."""
    if k >= H:
        return out
    n = int(round((ph[3] - 29.9) / VX_FRAME))      # frames it flew after the sprite's jump, before the sample
    x = float(np.clip(x + side * 29.9, -X_CLAMP, X_CLAMP))
    x, side = _xmove(x, side, n)
    y = GROUND_Y + ph[2]
    out[k] = x, y, min(4 - n, 3), 4.0
    return _flight(out, k + 1, x, y, side, ph[2], H, ph[4])


def _flight(out, k, x, y, side, dy, H, after=None):
    """In the air from (x, y) whose last move was dy; `after`: the next rise when it is not dy - 11.1."""
    while k < H:
        L = _land_frame(y, dy)
        if L <= 6:                                              # the next sample is on the ground
            ph = LAND_PHASES[max(L, 3)]
            x, side = _xmove(x, side, max(L, 3))
            x += side * (ph[0] - VX_FRAME * max(L, 3))
            y = GROUND_Y
            out[k] = x, y, 0.0, min(L, 4)
            k += 1
            for _ in range(ph[1] - 1):
                if k < H:
                    out[k, :2] = x, y
                    k += 1
            return _launch(out, k, x, side, ph, H)
        dy = after if after is not None else dy + G_BOUNCE
        after = None
        x, side = _xmove(x, side, 4)
        y += dy
        out[k, :2] = x, y
        k += 1
    return out


def wheel_path(x: float, v: float, still: int, H: int) -> list[np.ndarray]:
    """A wheel's x 1..H steps ahead per branch: rolling at v (px/step), turning back once past WHEEL_TURN; not
    rolling yet (v = 0, `still` samples seen since it appeared): it starts after WHEEL_START still samples, either
    way (two branches)."""
    if abs(v) < 0.5:
        out = []
        for d in (-1.0, 1.0):
            xs = np.empty(H)
            xx = x
            for k in range(H):
                if still + k + 1 > WHEEL_START:
                    xx += d * WHEEL_V
                xs[k] = xx
            out.append(xs)
        return out
    xs = np.empty(H)
    for k in range(H):
        if abs(x) >= WHEEL_TURN and np.sign(v) == np.sign(x):
            v = -v
        x += v
        xs[k] = x
    return [xs]


class _Track:
    __slots__ = ("cls", "w", "h", "hist", "age", "moved")

    def __init__(self, cls, w, h):
        self.cls, self.w, self.h = cls, w, h
        self.hist: list[tuple[float, float]] = []
        self.age = 0
        self.moved = False   # wheel: has rolled


class S3Predictor:
    """Feed every raw observation of the fight in order with update(raw); predict(H) then gives each visible
    hazard's box for the next H steps; a hazard whose direction is not known yet (the body in its drop, a wheel
    before it rolls) gets two columns, one per direction (how many depends on the state alone, not on H)."""

    def __init__(self) -> None:
        self.tracks: dict[int, _Track] = {}
        self.body: list[tuple[float, float]] = []     # the 220x300 box's centre, one per step while it is seen
        self.body_drop = False
        self.player = (0.0, 0.0)

    def reset(self) -> None:
        self.tracks.clear()
        self.body = []
        self.body_drop = False

    def update(self, raw: np.ndarray) -> None:
        n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
        H = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
        ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64)
        self.player = (float(raw[P.PBOX0]), float(raw[P.PBOX0 + 1]))
        seen, main = {}, None
        for h, i in zip(H, ids):
            if int(round(h[4])) == P.HAZ_OWN_PARRY or i == 0:
                continue
            x, y, w, hh = (float(v) for v in h[:4])
            tr = self.tracks.get(int(i))
            if tr is None:
                tr = _Track(classify(h[4], w, hh), w, hh)
            tr.w, tr.h = w, hh
            if tr.hist and abs(x - tr.hist[-1][0]) > 0.5:
                tr.moved = True
            tr.hist = (tr.hist + [(x, y)])[-4:]
            tr.age += 1
            seen[int(i)] = tr
            if tr.cls == "body":
                main = (x, y - body_dy(w, hh))
        self.tracks = seen
        if main is None:
            self.body, self.body_drop = [], False
        else:
            if not self.body:
                self.body_drop = main[1] > DROP_Y
            elif abs(main[0] - self.body[-1][0]) > 0.5:
                self.body_drop = False
            self.body = (self.body + [main])[-4:]

    def _vx(self, tr: _Track) -> float:
        return tr.hist[-1][0] - tr.hist[-2][0] if len(tr.hist) >= 2 else 0.0

    def _n_cols(self, tr: _Track, n_body: int) -> int:
        if tr.cls == "body":
            return n_body
        if tr.cls == "wheel":
            return 2 if abs(self._vx(tr)) < 0.5 and not tr.moved else 1
        return 1

    def _n_body(self) -> int:
        return len(body_path(self.body, 1, self.body_drop)) if self.body else 1

    def current(self) -> np.ndarray:
        """Boxes (N, 4) now, in the order predict() uses."""
        nb = self._n_body()
        rows = [[*t.hist[-1], t.w, t.h] for t in self.tracks.values() for _ in range(self._n_cols(t, nb))]
        return np.array(rows, np.float32).reshape(-1, 4)

    def column_ids(self) -> list[int]:
        """The hazard id of each column of current() / predict()."""
        nb = self._n_body()
        return [i for i, t in self.tracks.items() for _ in range(self._n_cols(t, nb))]

    def frame_spans(self, H: int) -> np.ndarray:
        """(H, N, 2) = a, b per step and column of predict(H) (see body_path): how the shield interpolates inside a
        step; 0, 4 (linear) for all but the body."""
        nb = self._n_body()
        paths = body_path(self.body, H, self.body_drop) if self.body else []
        cols = []
        for t in self.tracks.values():
            if t.cls == "body" and paths:
                cols += [p[:, 2:4] for p in paths]
            else:
                cols += [np.tile([0.0, 4.0], (H, 1))] * self._n_cols(t, nb)
        return np.stack(cols, 1) if cols else np.zeros((H, 0, 2))

    def predict(self, H: int) -> tuple[np.ndarray, list[str]]:
        """Boxes (H, N, 4) = centre x, y, w, h of every tracked hazard 1..H steps ahead, and each one's class."""
        paths = body_path(self.body, H, self.body_drop) if self.body else []
        cols, cls = [], []
        ks = np.arange(1, H + 1)
        for tr in self.tracks.values():
            x, y = tr.hist[-1]
            vx, vy = (x - tr.hist[-2][0], y - tr.hist[-2][1]) if len(tr.hist) >= 2 else (0.0, 0.0)
            w, h = np.full(H, tr.w), np.full(H, tr.h)
            if tr.cls == "body" and paths:
                dyp = body_dy(tr.w, tr.h)
                for p in paths:
                    cols.append(np.stack([p[:, 0], p[:, 1] + dyp, w, h], -1))
                    cls.append("body")
                continue
            if tr.cls == "wheel":
                v = vx if (abs(vx) > 0.5 or tr.moved) else 0.0
                if tr.moved and abs(vx) < 0.5:                     # a one-step pause at the edge: rolls back
                    v = -np.sign(x) * WHEEL_V
                for xs in wheel_path(x, v, tr.age, H):
                    cols.append(np.stack([xs, np.full(H, WHEEL_Y), w, h], -1))
                    cls.append("wheel")
                continue
            if tr.cls == "bullet":
                if len(tr.hist) < 2:
                    px, py = self.player
                    d = np.hypot(px - x, py - y)
                    if d > 1:
                        vx, vy = BULLET_V * (px - x) / d, BULLET_V * (py - y) / d
                cols.append(np.stack([x + vx * ks, y + vy * ks, w, h], -1))
            else:
                cols.append(np.stack([x + vx * ks, y + vy * ks, w, h], -1))
            cls.append(tr.cls)
        if not cols:
            return np.zeros((H, 0, 4), np.float32), []
        return np.stack(cols, 1).astype(np.float32), cls
