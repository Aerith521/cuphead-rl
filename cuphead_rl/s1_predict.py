"""Saltbaker stage 1 (Regular; Expert's faster numbers: MODE_CONSTS): where every hazard will be, from the game's own attack code.

The rules come from the game (LevelProperties.Saltbaker.GetMode(Normal), state 1; SaltbakerLevelSaltbaker
strawberries_cr / sugarcubes_cr / limes_cr / dough_cr / intro_cr; SaltbakerLevelSugarcube.move_cr,
SaltbakerLevelLime.move_cr, SaltbakerLevelDough.jump_cr, SaltbakerLevelJumper.arc_cr with isSwooper; see
runs/stage1_attacks_20261215.md). The game moves them once per fixed frame (1/60 s); so does this, and samples every
4th frame (one env step). Boxes are the colliders the plugin reports (centre x, y, width, height):

- strawberry (36x36): a straight line down-left at 550 px/s (rotation 315 deg: 25.93 px per step on each axis),
  gone at the floor (y < -280).
- sugar cube (54x54, some pink and parryable): x at +-522 px/s (sineFreq 2.9 x sineWavelength 180), y = -100 + 200
  sin(theta) with theta advancing 2.9 rad/s; gone past x +-860 (level edge 810 + 50). theta from the last two boxes.
- lime (70x70): starts at a level edge (x -+810) at y -50 ("high") or -225 ("low"), flies across at 730 px/s until
  x reaches +-650, then loops half an ellipse around (+-650, mid-height) with x radius 100 and y radius 125 / 137.5,
  its angle speed easing 5 -> 2.5 rad/s over 1.6 s, to y -300 (high) or 50 (low), then flies back at 730 px/s
  accelerating 730 px/s^2. Which part it is in, and how far, comes from its box every step.
- dough cookie (enemy 110x110, can be shot): parabolic hops under 3600 px/s^2 at a fixed |vx| 380/450/500/550 with
  launch speed 1600/2000/1350/1850 (by type); it lands when its box falls below about -196 (then rests at about
  -260), waits 7 frames and hops again the same way.
- swooper (56x56, one, spawned on the ceiling 1.5 s into the fight): rests at y 349.9 for ~2.7 s, then dives in a
  parabola (launch -1232 px/s, +1232 px/s^2: the bottom, y ~ -266, 1 s later) to the ceiling above where the player
  was when it set off, 2 s in all. When it sets off is the game's choice and is not predicted; once it moves, its
  whole dive is.
- the boss's own collider (enemy, 190x346) never hurt the player in the recordings and is left out.
- anything else: constant velocity from its last two positions.
"""
from __future__ import annotations

import numpy as np

from . import protocol as P
from .s2_predict import box_gap  # noqa: F401  (re-exported for the shield)

DT = 4 / 60
FR = 1 / 60
FRAMES = 4
LEFT, RIGHT = -810.0, 810.0

STRAW_STEP = 25.93                  # px per step on each axis (550 px/s at 45 deg)
STRAW_END_Y = -280.0
SUGAR_VX, SUGAR_W, SUGAR_C, SUGAR_A = 522.0, 2.9, -100.0, 200.0
SUGAR_END_X = RIGHT + 50.0
LIME_V, LIME_G, LIME_TURN, LIME_LOOP_X = 730.0, 730.0, 650.0, 100.0
LIME_HIGH = (-50.0, -300.0)          # start y, end y
LIME_LOW = (-225.0, 50.0)
LIME_END_X = RIGHT + 300.0
DOUGH_G = 3600.0
DOUGH_VY0 = {380: 1600.0, 450: 2000.0, 500: 1350.0, 550: 1850.0}
DOUGH_LAND = -196.0                  # box y + one frame's fall at or below this: it lands (fitted, see the notes)
DOUGH_REST, DOUGH_TAKEOFF = -260.0, -210.0
DOUGH_REST_BOX = (-242.0, 60.0)      # resting: box centre y and extra height covering the bounce
DOUGH_PAUSE = 7                      # frames on the floor between hops
UNKNOWN_AIR = -10_000
SWOOP_Y = 349.9
SWOOP_V0, SWOOP_G = -1232.0, 1232.0
SWOOP_APEX_F = 60                    # frames from the ceiling down to the bottom of the dive

# Expert (the Hard block of LevelProperties.Saltbaker.GetMode, tools/gamecode/saltbaker_getmode_dump.txt; Regular is
# the block with one swooper and limes at 730): strawberries at 575 px/s (Regular 550), limes at 830 px/s and
# 830 px/s^2 (730), and two fire swoopers whose dive reaches the bottom in 0.75 s (apexTime; Regular one swooper,
# 1 s): same height, so launch speed x 4/3 and gravity x 16/9. Sugar cubes, dough and the lime loop are the same.
# set_mode() swaps the module constants; S1Predictor.update calls it when the game's difficulty (raw[P.I_MODE])
# changes. Simple (0) keeps Regular's.
MODE_CONSTS = {
    1: dict(STRAW_STEP=25.93, LIME_V=730.0, LIME_G=730.0, SWOOP_V0=-1232.0, SWOOP_G=1232.0, SWOOP_APEX_F=60),
    2: dict(STRAW_STEP=25.93 * 575 / 550, LIME_V=830.0, LIME_G=830.0, SWOOP_V0=-1232.0 / 0.75,
            SWOOP_G=1232.0 / 0.75 ** 2, SWOOP_APEX_F=45),
}
_MODE = [1]


def set_mode(mode) -> None:
    """Regular (1) or Expert (2) constants, from the game's difficulty (anything else: Regular)."""
    m = 2 if int(mode) == 2 else 1
    if m != _MODE[0]:
        globals().update(MODE_CONSTS[m])
        _MODE[0] = m
# How far beyond its reported box a hazard still hurts (px), on top of the shield's 8 px margin. Measured as for
# s3_predict: the gap the shield itself predicts in the step of each hit with the buttons really pressed (200
# episodes of salt_stage1_v1, 144 hits): lime, sugar, swooper, straw p90 0..3.7 px, 95-100% within the margin at
# pad 0 (the rest 50-100 px away, which no pad fixes); dough needs 4. (Until 2026-12-16 it was lime 12, swooper 13,
# straw 8 from the real boxes swept from the step before the hit to the hit sample: her box there is after the
# knockback, which inflated it; with those pads 71% of the doomed presses were not followed by a hit, now 60%, as
# in stage 2, and "no way out" falls from 1.16% to 0.93% of the steps.)
HURT_PAD = {"dough": 4.0}


def _lime_loop_table() -> np.ndarray:
    """Lime angle after each frame of its loop (frame 1, 2, ...); the loop's last frame is the first >= pi."""
    ang, t, out = 0.0, 0.0, []
    while True:
        t += FR
        s = 5.0 + (2.5 - 5.0) * min(t / 1.6, 1.0)
        ang += s * FR
        out.append(ang)
        if ang >= np.pi:
            return np.array(out)


LIME_LOOP = _lime_loop_table()


def classify(kind: float, w: float, h: float) -> str:
    k = int(round(kind))
    if k == P.HAZ_ENEMY:
        if h > 250:
            return "boss"
        if abs(w - 110) < 8 and abs(h - 110) < 8:
            return "dough"
        return "other"
    if k in (P.HAZ_PROJECTILE, P.HAZ_PARRY):
        if abs(w - 36) < 3 and abs(h - 36) < 3:
            return "straw"
        if abs(w - 54) < 1.5 and abs(h - 54) < 1.5:
            return "sugar"
        if abs(w - 70) < 3 and abs(h - 70) < 3:
            return "lime"
        if abs(w - 56) < 1.5 and abs(h - 56) < 1.5:
            return "swooper"
    return "other"


class _Track:
    __slots__ = ("cls", "w", "h", "hist", "age", "start_y", "dir", "rest", "vx", "rest_x")

    def __init__(self, cls, w, h):
        self.cls, self.w, self.h = cls, w, h
        self.hist: list[tuple[float, float]] = []
        self.age = 0
        self.start_y = None   # lime: its flight height
        self.dir = 0          # lime: +1 if it set off rightwards
        self.rest = -1        # dough: frames on the floor so far (-1 in the air); swooper: steps resting
        self.vx = 0.0         # dough: |vx| of its hops
        self.rest_x = None    # swooper: x where it rested before this dive


class S1Predictor:
    """Feed every raw observation of the fight in order with update(raw); predict(H) then gives each visible
    hazard's box for the next H steps."""

    def __init__(self) -> None:
        self.tracks: dict[int, _Track] = {}

    def reset(self) -> None:
        self.tracks.clear()

    # ------------------------------------------------------------------ tracking
    def update(self, raw: np.ndarray) -> None:
        if len(raw) > P.I_MODE:
            set_mode(raw[P.I_MODE])
        n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
        H = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
        ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64) if len(raw) >= P.OBS_LEN_V036 else np.arange(1, n + 1)
        seen = {}
        for h, i in zip(H, ids):
            if int(round(h[4])) == P.HAZ_OWN_PARRY or i == 0:
                continue
            x, y, w, hh = (float(v) for v in h[:4])
            tr = self.tracks.get(int(i))
            if tr is None:
                tr = _Track(classify(h[4], w, hh), w, hh)
            if tr.cls == "boss":
                continue
            tr.w, tr.h = w, hh
            if tr.cls == "lime":
                self._lime_seen(tr, x, y)
            elif tr.cls == "dough":
                self._dough_seen(tr, x, y)
            elif tr.cls == "swooper":
                if abs(y - SWOOP_Y) < 0.5:
                    tr.rest_x = x
            tr.hist = (tr.hist + [(x, y)])[-4:]
            tr.age += 1
            seen[int(i)] = tr
        self.tracks = seen

    @staticmethod
    def _lime_seen(tr: _Track, x: float, y: float) -> None:
        if tr.start_y is None:
            for sy in (LIME_HIGH[0], LIME_LOW[0]):
                if abs(y - sy) < 1.0:
                    tr.start_y = sy
        if tr.dir == 0:
            if tr.hist and abs(x - tr.hist[-1][0]) > 1.0 and tr.start_y is not None and abs(y - tr.start_y) < 1.0:
                tr.dir = 1 if x > tr.hist[-1][0] else -1
            elif not tr.hist and abs(x) > 600 and tr.start_y is not None:
                tr.dir = -1 if x > 0 else 1

    @staticmethod
    def _dough_seen(tr: _Track, x: float, y: float) -> None:
        """tr.rest: >= 0 frames waited on the floor; -1 - m: m frames into a hop; UNKNOWN_AIR: in the air, frames
        unknown. tr.vx: |vx| of its hops (0 while unknown)."""
        if not tr.hist:
            tr.rest = UNKNOWN_AIR
            d = (RIGHT + 100 - abs(x)) * 60                 # spawned at x -+910 k frames ago: d = |vx| k
            for v in DOUGH_VY0:
                k = d / v
                if 0.5 < k < 8.5 and abs(k - round(k)) * v < 30:
                    tr.vx, tr.rest = float(v), -1 - int(round(k))
                    break
            return
        dx = abs(x - tr.hist[-1][0])
        if not tr.vx:                                       # |vx| from a whole step in the air
            v = min(DOUGH_VY0, key=lambda k: abs(k - dx * 15))
            if abs(v - dx * 15) < 3:
                tr.vx = float(v)
        m = int(round(dx * 60 / tr.vx)) if tr.vx else (4 if dx > 1 else 0)   # frames it moved this step
        m = min(m, 4)
        if tr.rest >= 0:                                    # was on the floor
            tr.rest = tr.rest + 4 if m == 0 else -1 - m
        elif m < 4:                                         # was in the air, moved only m frames: landed
            tr.rest = 4 - m
        elif tr.rest != UNKNOWN_AIR:
            tr.rest -= 4

    def _slots(self) -> list[tuple[_Track, int]]:
        """(track, variant): a sugar cube seen only once could be on the rising or the falling side of its wave,
        so it gets a second slot (variant 1) for the other side."""
        out = []
        for t in self.tracks.values():
            out.append((t, 0))
            if t.cls == "sugar" and len(t.hist) < 2 and abs(t.hist[-1][1] - SUGAR_C) < SUGAR_A * 0.98:
                out.append((t, 1))
        return out

    def current(self) -> np.ndarray:
        """Boxes (N, 4) of the tracked hazards now, in the order predict() uses."""
        return np.array([[*t.hist[-1], t.w, t.h] for t, _ in self._slots()], np.float32).reshape(-1, 4)

    # ------------------------------------------------------------------ prediction
    def predict(self, H: int) -> tuple[np.ndarray, list[str]]:
        """Boxes (H, N, 4) = centre x, y, w, h of every tracked hazard 1..H steps ahead (w = h = 0: gone),
        and each one's class."""
        slots = self._slots()
        out = np.zeros((H, len(slots), 4), np.float32)
        ks = np.arange(1, H + 1)
        for j, (tr, var) in enumerate(slots):
            x, y = tr.hist[-1]
            w, h = np.full(H, tr.w), np.full(H, tr.h)
            vx = vy = 0.0
            if len(tr.hist) >= 2:
                vx, vy = (x - tr.hist[-2][0]) / DT, (y - tr.hist[-2][1]) / DT
            if tr.cls == "straw":
                if len(tr.hist) >= 2:
                    xs, ys = x + vx * DT * ks, y + vy * DT * ks
                else:
                    xs, ys = x - STRAW_STEP * ks, y - STRAW_STEP * ks
                w[ys < STRAW_END_Y] = h[ys < STRAW_END_Y] = 0.0
            elif tr.cls == "sugar":
                xs, ys = self._sugar(tr, x, y, vx, H, var)
                gone = np.abs(xs) > SUGAR_END_X
                w[gone] = h[gone] = 0.0
            elif tr.cls == "lime" and tr.start_y is not None and tr.dir != 0:
                xs, ys = self._lime(tr, x, y, H)
                gone = np.abs(xs) > LIME_END_X
                w[gone] = h[gone] = 0.0
            elif tr.cls == "dough" and tr.vx:
                xs, ys = self._dough(tr, x, y, vx, vy, H)
                down = ys == DOUGH_REST              # on the floor its box shifts with the bounce (-270..-213):
                ys[down] = DOUGH_REST_BOX[0]         # one box over all of it
                h[down] = tr.h + DOUGH_REST_BOX[1]
            elif tr.cls == "swooper":
                xs, ys = self._swooper(tr, x, y, vx, vy, H)
            else:
                xs, ys = x + vx * ks * DT, y + vy * ks * DT
            out[:, j] = np.stack([xs, ys, w, h], -1)
        return out, [t.cls for t, _ in slots]

    @staticmethod
    def _sugar(tr, x, y, vx, H, var=0):
        s = float(np.clip((y - SUGAR_C) / SUGAR_A, -1.0, 1.0))
        a = float(np.arcsin(s))
        th = a if var == 0 else np.pi - a
        if len(tr.hist) >= 2:
            yp = tr.hist[-2][1]
            cands = (a, np.pi - a)
            th = min(cands, key=lambda c: abs(SUGAR_C + SUGAR_A * np.sin(c - SUGAR_W * DT) - yp))
        sgn = np.sign(vx) if abs(vx) > 1 else (-1.0 if x > 0 else 1.0)
        ks = np.arange(1, H + 1)
        return x + sgn * SUGAR_VX * DT * ks, SUGAR_C + SUGAR_A * np.sin(th + SUGAR_W * DT * ks)

    @staticmethod
    def _lime(tr, x, y, H):
        high = tr.start_y == LIME_HIGH[0]
        y0, y1 = LIME_HIGH if high else LIME_LOW
        piv_y = (y0 + y1) / 2
        ry = abs(piv_y - y0) * (1.0 if high else -1.0)
        d = tr.dir
        nf = H * FRAMES
        xs, ys = np.empty(nf), np.empty(nf)
        u = d * x                                           # distance along its way out
        if abs(y - y0) < 0.5 and u < LIME_TURN:             # flying out
            phase, f, cx = "A", 0, x
        elif abs(y - y1) < 1.5 and not (abs(y - y0) < 0.5):  # flying back (or the loop's last frame)
            phase = "C"
            dist = max(LIME_TURN - u, 0.0)                  # travelled back from the turn
            # dist = V f/60 + G f(f+1)/(2*3600): solve for f
            a2, b2 = LIME_G / 7200, LIME_V / 60 + LIME_G / 7200
            f = int(round((-b2 + np.sqrt(b2 * b2 + 4 * a2 * dist)) / (2 * a2))) if dist > 0 else 0
            cx = x
        else:                                               # in the loop (or about to start it)
            phase = "B"
            if abs(y - y0) < 0.5:
                f = 0
            else:
                sa = np.clip((u - LIME_TURN) / LIME_LOOP_X, -1.0, 1.0)
                ca = np.clip((y - piv_y) / ry, -1.0, 1.0)
                ang = float(np.arctan2(sa, ca)) % (2 * np.pi)
                f = int(np.argmin(np.abs(LIME_LOOP - ang))) + 1
            cx = x
        cy = y
        speed = LIME_V + LIME_G * f / 60 if phase == "C" else LIME_V
        for k in range(nf):
            if phase == "A":
                cx += d * LIME_V * FR
                if d * cx >= LIME_TURN:
                    phase, f = "B", 0
            elif phase == "B":
                f += 1
                ang = LIME_LOOP[min(f, len(LIME_LOOP)) - 1]
                cx = d * (LIME_TURN + LIME_LOOP_X * np.sin(ang))
                cy = piv_y + ry * np.cos(ang)
                if f >= len(LIME_LOOP):
                    phase, speed = "C", LIME_V
            else:
                speed += LIME_G * FR
                cx -= d * speed * FR
            xs[k], ys[k] = cx, cy
        return xs[FRAMES - 1::FRAMES], ys[FRAMES - 1::FRAMES]

    @staticmethod
    def _dough(tr, x, y, vx, vy, H):
        sgn = np.sign(vx) if abs(vx) > 1 else (1.0 if x < 0 else -1.0)
        if abs(vx) <= 1 and len(tr.hist) >= 2:
            # standing: the hop direction is the one it came from
            for a, b in zip(tr.hist[-1::-1], tr.hist[-2::-1]):
                if abs(a[0] - b[0]) > 1:
                    sgn = np.sign(a[0] - b[0])
                    break
        v0 = DOUGH_VY0[int(tr.vx)]
        nf = H * FRAMES
        xs, ys = np.empty(nf), np.empty(nf)
        cx, cy = x, y
        if tr.rest >= 0:                                    # on the floor: frames already waited
            wait, vyf = max(DOUGH_PAUSE - tr.rest, 0), None
        else:
            wait = 0
            if tr.rest != UNKNOWN_AIR:                      # m frames into the hop: frame 1 has no gravity
                vyf = v0 - DOUGH_G / 60 * (-tr.rest - 2)
            elif len(tr.hist) >= 2:                         # a whole step in the air: dy = (4 vy + 6 g/60) / 60
                vyf = 15 * (y - tr.hist[-2][1]) - 1.5 * DOUGH_G / 60
            else:
                vyf = v0
        for k in range(nf):
            if vyf is None:                                 # waiting on the floor
                if wait > 0:
                    wait -= 1
                else:                                       # hop: first frame without gravity
                    vyf = v0
                    cy = DOUGH_TAKEOFF
                    cx += sgn * tr.vx * FR
                    cy += vyf * FR
            else:
                vyf -= DOUGH_G * FR
                cx += sgn * tr.vx * FR
                cy += vyf * FR
                if vyf < 0 and cy - vyf * FR <= DOUGH_LAND:
                    cy, vyf, wait = DOUGH_REST, None, DOUGH_PAUSE
            xs[k], ys[k] = cx, cy
        return xs[FRAMES - 1::FRAMES], ys[FRAMES - 1::FRAMES]

    @staticmethod
    def _swooper(tr, x, y, vx, vy, H):
        ks = np.arange(1, H + 1)
        if abs(y - SWOOP_Y) < 0.5:                          # resting on the ceiling
            return np.full(H, x), np.full(H, y)
        # frames since the dive began: y - Y = (V0 f + G f (f+1) / 120) / 60
        a2, b2, c2 = SWOOP_G / 7200, SWOOP_V0 / 60 + SWOOP_G / 7200, -(y - SWOOP_Y)
        disc = max(b2 * b2 - 4 * a2 * c2, 0.0)
        r1, r2 = (-b2 - np.sqrt(disc)) / (2 * a2), (-b2 + np.sqrt(disc)) / (2 * a2)
        f = int(round(r1 if vy < 0 or len(tr.hist) < 2 else r2))
        f = max(f, 1)
        if len(tr.hist) >= 2 and abs(tr.hist[-2][1] - SWOOP_Y) > 0.5:
            vxs = vx
        elif tr.rest_x is not None:
            vxs = (x - tr.rest_x) * 60 / f
        else:
            vxs = vx
        fr = f + np.arange(1, H * FRAMES + 1)
        yy = SWOOP_Y + (SWOOP_V0 * fr + SWOOP_G * fr * (fr + 1) / 120) / 60
        xx = x + vxs * (fr - f) / 60
        back = (fr > SWOOP_APEX_F) & (yy >= SWOOP_Y)
        if back.any():
            k0 = int(np.argmax(back))
            yy[k0:] = SWOOP_Y
            xx[k0:] = xx[k0]
        return xx[FRAMES - 1::FRAMES], yy[FRAMES - 1::FRAMES]
