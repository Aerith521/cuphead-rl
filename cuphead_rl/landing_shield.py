"""Landing shield for Saltbaker's stage 4 (2026-12-14).

Rounds 1-3 learned to dodge once the danger heatmap (a) showed each move's risk and (b) corrected risky moves,
so that every correction was a labelled example (shield BC). Stage 4's pit had (a) since spec v2 (landing map,
platforms.landing_features) but not (b): a missed jump is punished ~1-1.5 s later, when the player falls in.

This shield checks the move the policy is about to make against the landing simulator (platforms.simulate's
physics, vectorised): the first step is the policy's (direction, new jump press or not) and the rest is any
of a family of continuations (direction held afterwards, later jump / double-jump presses). A first move is
"lost" when every continuation reaches the pit line before landing on a platform. If the policy's first move
is lost and another first move is not, the shield presses that one instead (closest to the policy's: same
jump choice first, then the nearest direction). It stays out when the player dashes (the simulator has no
dash, and a dash is Ms. Chalice's parry), stands on ground that is not a stage-4 platform (the floor before
it collapses), or outside stage 4.

Physics (measured on the demos and v2's fights, 2026-12-14; separate from platforms.py, whose numbers the
trained networks' landing-map inputs use): a jump held >= 3 steps rises 61, 61, 56, 31, 5 px per step, a double
jump 53, 53, 51, 29, 3, then gravity ~26 px/step^2 down to -112. A rise already under way continues its arc (the
first simulator restarted gravity from the current speed, ~50-100 px too low, and so missed one-way platforms
the player did reach). An air dash moves 73 px/step for 4 steps at constant height, then falls from rest. The
continuations include air dashes, since v2 saved most of the falls the first version called lost with one.
Also out: a bounce faster than any jump (> 75 px/step up: the pit throws an invincible player back up), the 2 s
after losing HP (invincible: the pit bounces instead of hurting), a parry.
"""
from __future__ import annotations

import numpy as np

from . import protocol as P
from .platforms import FALL_MAX, GRAVITY, LAND_SIDE, LAND_TOL, LAND_VY, RUN, STAGE4, X_LIMIT, _platforms, _sink_speed

JUMP_PROFILE = (61.0, 61.0, 56.0, 31.0, 5.0)
DJUMP_PROFILE = (53.0, 53.0, 51.0, 29.0, 3.0)
DASH_SPEED, DASH_STEPS = 73.0, 4
BOUNCE_VY = 75.0
INVINCIBLE_STEPS = 30
PHASE_TOL = 6.0

HORIZON = 20                                   # 1.33 s
FIRSTS = [(h, p) for p in (0, 1) for h in (-1, 0, 1)]   # (direction, new jump press) on the first step
CONT_PRESSED = ((), (3,), (5,), (7,), (10,))   # after a jump press now: when to double jump
CONT_NOT_PRESSED = ((), (1,), (2,), (4,), (6,), (9,), (1, 6), (2, 7), (4, 9), (6, 11))
H_REST = (-1, 0, 1)
DASHES = ((-1, 0), (2, -1), (2, 1), (5, -1), (5, 1))   # (step, direction) of an air dash, (-1, 0) = none
H_OF_HEAD = {0: 0, 1: -1, 2: 1}                # action head 0: none / left / right
HEAD_OF_H = {0: 0, -1: 1, 1: 2}
A_H, A_JUMP, A_DASH = 0, 2, 4


def _plans(horizon: int = HORIZON):
    """(first-move index (n,), direction per step (n, T), jump press per step (n, T), air-dash step (n,) or -1,
    its direction (n,)) for every first move."""
    owner, hs, js, dk, dd = [], [], [], [], []
    for c, (h0, p0) in enumerate(FIRSTS):
        for hr in H_REST:
            for later in (CONT_PRESSED if p0 else CONT_NOT_PRESSED):
                for k, d in DASHES:
                    h = np.full(horizon, hr, np.float32)
                    h[0] = h0
                    j = np.zeros(horizon, bool)
                    j[0] = bool(p0)
                    j[[i for i in later if i < horizon]] = True
                    owner.append(c), hs.append(h), js.append(j), dk.append(k), dd.append(d)
    return np.array(owner), np.stack(hs), np.stack(js), np.array(dk), np.array(dd, np.float32)


OWNER, HS, JS, DK, DD = _plans()


def floor_present(raw: np.ndarray) -> bool:
    """The stage-4 floor (wide ground pieces ~350 x 160) is still there: it collapses ~3.3 s in."""
    n = min(int(raw[P.I_N_SOLID]), P.MAX_SOLID)
    s = raw[P.SOLID0:P.SOLID0 + n * P.SOLID_DIM].reshape(n, P.SOLID_DIM)
    return bool(((s[:, 4] == P.SOLID_GROUND) & (s[:, 2] > 310) & (s[:, 3] < 250)).any())


def simulate_many(raw: np.ndarray, prev: np.ndarray | None, hs: np.ndarray, js: np.ndarray,
                  plats: np.ndarray, sink: float, dk: np.ndarray | None = None, dd: np.ndarray | None = None):
    """n plans at once: feet (n, T), x (n, T), riding (n, T) (standing on a platform)."""
    n, T = hs.shape
    dk = np.full(n, -1) if dk is None else dk
    dd = np.zeros(n, np.float32) if dd is None else dd
    feet0 = float(raw[P.I_P_FEET_Y])
    feet = np.full(n, feet0)
    x = np.full(n, float(raw[P.I_P_X]))
    vy = np.full(n, feet0 - float(prev[P.I_P_FEET_Y]) if prev is not None else 0.0)
    djumped = np.full(n, raw[P.I_P_DJUMPED] > 0)
    left, right = plats[:, 0] - plats[:, 2] / 2, plats[:, 0] + plats[:, 2] / 2
    tops = plats[:, 1] + plats[:, 3] / 2
    support = np.full(n, support_index(raw, plats), np.int64)
    prof = np.zeros(n, np.int64)            # 0 none, 1 jump, 2 double jump
    pk = np.zeros(n, np.int64)
    jp, dp, L = np.asarray(JUMP_PROFILE), np.asarray(DJUMP_PROFILE), len(JUMP_PROFILE)
    if support[0] < 0 and vy[0] > 0:        # a rise under way: carry on along its arc
        arc = dp if djumped[0] else jp
        near = np.flatnonzero(np.abs(arc - vy[0]) <= PHASE_TOL)
        if len(near):
            prof[:], pk[:] = (2 if djumped[0] else 1), near[0] + 1
    dash_left = np.zeros(n, np.int64)
    F, X, R = np.empty((n, T)), np.empty((n, T)), np.empty((n, T), bool)
    for k in range(T):
        start = (dk == k) & (support < 0) & (dash_left == 0)
        dash_left = np.where(start, DASH_STEPS, dash_left)
        prof = np.where(start, 0, prof)
        dashing = dash_left > 0
        press = js[:, k] & ((support >= 0) | ~djumped) & ~dashing
        on_ground = support >= 0
        djumped |= press & ~on_ground
        prof = np.where(press, np.where(on_ground, 1, 2), prof)
        pk = np.where(press, 0, pk)
        support = np.where(press, -1, support)
        x = np.clip(x + np.where(dashing, dd * DASH_SPEED, hs[:, k] * RUN), -X_LIMIT, X_LIMIT)
        riding = support >= 0
        if riding.any():
            s = np.where(riding, support, 0)
            inside = riding & (x >= left[s] - LAND_SIDE) & (x <= right[s] + LAND_SIDE)
            feet = np.where(inside, feet - sink, feet)
            vy = np.where(inside, -sink, vy)
            support = np.where(riding & ~inside, -1, support)
        air = support < 0
        inprof = air & (prof > 0) & (pk < L)
        step = np.where(prof == 1, jp[np.minimum(pk, L - 1)], dp[np.minimum(pk, L - 1)])
        vy = np.where(inprof, step, np.where(air, np.maximum(vy - GRAVITY, -FALL_MAX), vy))
        vy = np.where(dashing, 0.0, vy)                 # level flight, then falling from rest
        dash_left = np.maximum(dash_left - 1, 0)
        pk = pk + inprof
        feet = np.where(air, feet + vy, feet)
        F[:, k], X[:, k], R[:, k] = feet, x, ~air
    return F, X, R


def support_index(raw: np.ndarray, plats: np.ndarray) -> int:
    """The platform the player stands on (the highest one under the feet), or -1."""
    if raw[P.I_P_GROUNDED] <= 0 or not len(plats):
        return -1
    feet, x = float(raw[P.I_P_FEET_Y]), float(raw[P.I_P_X])
    tops = plats[:, 1] + plats[:, 3] / 2
    on = np.flatnonzero((np.abs(tops - feet) < LAND_TOL) & (x >= plats[:, 0] - plats[:, 2] / 2 - LAND_SIDE)
                        & (x <= plats[:, 0] + plats[:, 2] / 2 + LAND_SIDE))
    return int(on[np.argmax(tops[on])]) if len(on) else -1


def outcomes(raw, F, X, R, plats, sink, line):
    """Per plan: +1 landed on a platform (from the air) above the pit line, -1 fell below the pit line first,
    0 neither within the horizon; and the landing's height gain over the feet now (nan if none)."""
    n, T = F.shape
    left = plats[:, 0] - plats[:, 2] / 2 - LAND_SIDE
    right = plats[:, 0] + plats[:, 2] / 2 + LAND_SIDE
    top = plats[:, 1] + plats[:, 3] / 2
    out, gain = np.zeros(n, np.int64), np.full(n, np.nan)
    feet0 = float(raw[P.I_P_FEET_Y])
    prev_f, prev_air = np.full(n, feet0), np.full(n, raw[P.I_P_GROUNDED] <= 0)
    for k in range(1, T + 1):
        f, x, air = F[:, k - 1], X[:, k - 1], ~R[:, k - 1]
        open_ = out == 0
        tk, tk1 = top - sink * k, top - sink * (k - 1)
        inside = (x[:, None] >= left) & (x[:, None] <= right)
        hit = inside & (((np.abs(f[:, None] - tk) <= LAND_TOL) & ((f - prev_f)[:, None] <= LAND_VY))
                        | ((prev_f[:, None] >= tk1) & (f[:, None] <= tk) & (f < prev_f)[:, None]))
        hit &= tk > line
        land = open_ & air & (k >= 2) & hit.any(1)
        if land.any():
            best = np.where(hit, tk, -np.inf).max(1)
            gain = np.where(land, best - feet0, gain)
            out = np.where(land, 1, out)
        fell = (out == 0) & (f < line)
        out = np.where(fell, -1, out)
        prev_f, prev_air = f, air
    return out, gain


class LandingShield:
    """decide(raw, prev, action, last_action) -> replacement action or None. Counts what it did in .stats."""

    def __init__(self, horizon: int = HORIZON, dash_rescue: bool = True):
        """dash_rescue: a first move also counts as saved when only an air dash later saves it."""
        self.owner, self.hs, self.js, self.dk, self.dd = (OWNER, HS, JS, DK, DD) if horizon == HORIZON else _plans(horizon)
        if not dash_rescue:
            keep = self.dk < 0
            self.owner, self.hs, self.js, self.dk, self.dd = (v[keep] for v in (self.owner, self.hs, self.js, self.dk, self.dd))
        self.stats = {"checked": 0, "lost": 0, "replaced": 0}
        self.since_hit = INVINCIBLE_STEPS
        self.last = None   # (first-move outcomes (6,), the policy's first move, the chosen one) at the last check

    def first_moves(self, raw, prev, allowed=None):
        """Per first move (FIRSTS): 1 if some continuation lands or stays clear of the pit, 0 if all fall in,
        -1 if not checked; and the best landing gain per first move."""
        from .map_shield import pit_line_feet
        line, _ = pit_line_feet(raw)
        plats = _platforms(raw)
        if line is None or not len(plats):
            return None, None
        sink = _sink_speed(plats, prev)
        sel = np.ones(len(self.owner), bool) if allowed is None else np.isin(self.owner, allowed)
        F, X, R = simulate_many(raw, prev, self.hs[sel], self.js[sel], plats, sink, self.dk[sel], self.dd[sel])
        out, gain = outcomes(raw, F, X, R, plats, sink, line)
        owner = self.owner[sel]
        ok, best = np.full(len(FIRSTS), -1), np.full(len(FIRSTS), np.nan)
        for c in np.unique(owner):
            m = owner == c
            ok[c] = int((out[m] >= 0).any())
            g = gain[m][out[m] == 1]
            best[c] = g.max() if len(g) else np.nan
        return ok, best

    def reset(self):
        self.since_hit = INVINCIBLE_STEPS
        self.last = None

    def decide(self, raw: np.ndarray, prev: np.ndarray | None, action, last_action=None):
        """Call once per step, in order (it counts the steps since the player last lost HP)."""
        self.last = None
        hurt = prev is not None and raw[P.I_P_HP] < prev[P.I_P_HP]
        self.since_hit = 0 if hurt else self.since_hit + 1
        if int(raw[P.I_STAGE_ORD]) != STAGE4 or action[A_DASH] > 0 or raw[P.I_P_DASHING] > 0:
            return None
        if self.since_hit < INVINCIBLE_STEPS or raw[P.I_P_PARRYING] > 0 or floor_present(raw):
            return None
        if prev is not None and raw[P.I_P_FEET_Y] - prev[P.I_P_FEET_Y] > BOUNCE_VY:
            return None
        if raw[P.I_P_GROUNDED] > 0 and support_index(raw, _platforms(raw)) < 0:
            return None   # standing on something the simulator does not know
        held = last_action is not None and last_action[A_JUMP] > 0
        h0 = H_OF_HEAD[int(action[A_H])]
        p0 = int(action[A_JUMP] > 0 and not held)
        mine = FIRSTS.index((h0, p0))
        self.stats["checked"] += 1
        ok, _ = self.first_moves(raw, prev, allowed=[mine])
        if ok is None or ok[mine] != 0:
            return None
        self.stats["lost"] += 1
        cands = [c for c, (h, p) in enumerate(FIRSTS) if c != mine and not (p and held)]
        ok2, best = self.first_moves(raw, prev, allowed=cands)
        good = [c for c in cands if ok2[c] == 1]
        if not good:
            self.last = (ok2, mine, None)
            return None
        # closest to the policy's move: same jump choice, then the nearest direction, then the higher landing
        pick = min(good, key=lambda c: (FIRSTS[c][1] != p0, abs(FIRSTS[c][0] - h0),
                                        -(best[c] if np.isfinite(best[c]) else -1e9)))
        h, p = FIRSTS[pick]
        a = np.array(action, dtype=np.int64, copy=True)
        a[A_H] = HEAD_OF_H[h]
        if p != p0:
            a[A_JUMP] = 1 if p else 0
        self.stats["replaced"] += 1
        self.last = (ok2, mine, pick)
        return a
