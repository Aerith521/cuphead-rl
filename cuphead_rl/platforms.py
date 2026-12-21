"""Platform map for Saltbaker's stage 4 (train_ppo --plat-features): where the player can climb to next.

The policy already gets the 12 nearest solids as raw boxes (salt_env), sorted by distance, so a platform's slot
changes whenever distances change, and nothing says which platform the player stands on, how long it has before
it sinks into the pit, or which ones a jump can reach. Round 6 and the stage-4 specialist landed higher than
they took off ~11 times a minute, the player's own demos ~25. This turns the boxes into fixed slots with that
meaning, the way the danger heatmap turns hazards into "what happens if I press this":

  0 known: Saltbaker stage 4 with at least one platform in view
  1 standing on a platform (grounded, feet within FEET_TOL of its top, inside its span)
  2 that platform's time left before its top reaches the pit line, / SINK_MAX_S (1 = SINK_MAX_S or more)
  3 room to that platform's nearer edge / 150 px (clipped to 2)
  then K_TARGETS other platforms, reachable higher ones first (highest first), then the rest highest first,
  6 numbers each:
     present, dx to the nearest point of its span / 300 (0 = right above or below), top above the feet / 230
     (a double jump's rise), width / 300, reachable (higher by 20..REACH_UP px and within REACH_SIDE px
     sideways), time left before it reaches the pit line / SINK_MAX_S
"""
from __future__ import annotations

import numpy as np

from . import protocol as P
from .map_shield import pit_line_feet

STAGE4 = 3
K_TARGETS = 3
N_PLAT_FEAT = 4 + 6 * K_TARGETS          # 22
PLAT_W = (150.0, 310.0)                  # stage-4 platforms: 165-300 px wide, thin
PLAT_H_MAX = 100.0
FEET_TOL = 15.0
REACH_UP, REACH_SIDE = 220.0, 300.0      # double jump rises ~230 px
SINK_MAX_S = 3.0
STEPS_PER_S = 15.0                       # frame skip 4 at 60 fps


def _platforms(o: np.ndarray) -> np.ndarray:
    n = min(int(o[P.I_N_SOLID]), P.MAX_SOLID)
    s = o[P.SOLID0:P.SOLID0 + n * P.SOLID_DIM].reshape(n, P.SOLID_DIM)
    keep = ((s[:, 4] != P.SOLID_WALL) & (s[:, 4] != P.SOLID_CEILING) & (s[:, 2] >= PLAT_W[0])
            & (s[:, 2] <= PLAT_W[1]) & (s[:, 3] < PLAT_H_MAX))
    return s[keep]


def _sink_speed(cur: np.ndarray, prev: np.ndarray | None) -> float:
    """Median downward speed of the platforms in px per step (0 if unknown)."""
    if prev is None or not len(cur):
        return 0.0
    old = _platforms(prev)
    dys = []
    for r in cur:
        c = old[np.abs(old[:, 2] - r[2]) < 1.0]
        if len(c):
            j = np.argmin(np.hypot(c[:, 0] - r[0], c[:, 1] - r[1]))
            if np.hypot(c[j, 0] - r[0], c[j, 1] - r[1]) < 80.0:
                dys.append(r[1] - c[j, 1])
    return max(0.0, -float(np.median(dys))) if dys else 0.0


def platform_features(raw: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    f = np.zeros(N_PLAT_FEAT, np.float32)
    if int(raw[P.I_STAGE_ORD]) != STAGE4:
        return f
    line, feet = pit_line_feet(raw)
    plats = _platforms(raw)
    if line is None or not len(plats):
        return f
    f[0] = 1.0
    px = float(raw[P.I_P_X])
    sink = _sink_speed(plats, prev)

    def time_left(top: float) -> float:
        if sink <= 0.5:
            return 1.0
        return float(np.clip((top - line) / sink / STEPS_PER_S / SINK_MAX_S, 0.0, 1.0))

    left, right = plats[:, 0] - plats[:, 2] / 2, plats[:, 0] + plats[:, 2] / 2
    tops = plats[:, 1] + plats[:, 3] / 2
    dx = np.where(px < left, left - px, np.where(px > right, right - px, 0.0))  # to the nearest point of the span
    dy = tops - feet
    on = (raw[P.I_P_GROUNDED] > 0) & (np.abs(dy) < FEET_TOL) & (dx == 0.0)
    support = int(np.argmax(on)) if on.any() else -1
    if support >= 0:
        f[1] = 1.0
        f[2] = time_left(tops[support])
        f[3] = min(2.0, min(px - left[support], right[support] - px) / 150.0)
    reach = (dy > 20.0) & (dy <= REACH_UP) & (np.abs(dx) <= REACH_SIDE)
    others = [i for i in range(len(plats)) if i != support]
    others.sort(key=lambda i: (not reach[i], -dy[i]))
    for k, i in enumerate(others[:K_TARGETS]):
        b = 4 + 6 * k
        f[b:b + 6] = (1.0, np.clip(dx[i] / 300.0, -3.0, 3.0), np.clip(dy[i] / 230.0, -3.0, 3.0),
                      plats[i, 2] / 300.0, float(reach[i]), time_left(tops[i]))
    return f


# ---------------------------------------------------------------------------------------------------------
# Landing map (train_ppo --landing-features): for a few ways of moving over the next second, where the player
# lands. The heatmap tells the policy "this move gets you hit"; this tells it "this move puts you on that
# platform / in the pit". Ms. Chalice's moves, measured on stage-4 recordings (feet change per step, frame
# skip 4): a jump from the ground rises ~210 px in 5 steps, a double jump ~180, falling speeds up by ~26 px per
# step to ~112, left/right is 33 px per step on the ground and in the air. The platforms are one-way and sink
# ~21 px per step: the player lands when their feet meet a top while not rising fast (the apex or falling).
JUMP_PROFILE = (50.0, 61.0, 56.0, 33.0, 8.0)       # feet change per step after a jump from the ground
DJUMP_PROFILE = (53.0, 53.0, 48.0, 23.0, 0.0)      # ... after a double jump
GRAVITY, FALL_MAX, RUN = 26.0, 112.0, 32.7
X_LIMIT = 640.0
LAND_TOL, LAND_SIDE, LAND_VY = 25.0, 20.0, 15.0
HORIZON = 15                                       # 1 s
# the candidate moves: left / none / right, each with no jump, a jump now, or a jump now and another 6 steps later
PLANS = [(h, jumps) for h in (-1, 0, 1) for jumps in ((), (0,), (0, 6))]
N_LAND_FEAT = 4 * len(PLANS)                       # 36


def simulate(raw: np.ndarray, prev: np.ndarray | None, h: int, jumps: tuple, horizon: int = HORIZON,
             plats: np.ndarray | None = None, sink: float | None = None):
    """Feet height and x over the next `horizon` steps if the player holds direction h (-1, 0, 1, or one per
    step) and presses jump at the steps in `jumps`; returns (feet (horizon,), x (horizon,)). Standing on a
    platform without jumping, the player rides it down until walking off its edge."""
    hs = np.broadcast_to(np.asarray(h, np.float32), (horizon,))
    plats = _platforms(raw) if plats is None else plats
    sink = _sink_speed(plats, prev) if sink is None else sink
    feet, x = float(raw[P.I_P_FEET_Y]), float(raw[P.I_P_X])
    vy = feet - float(prev[P.I_P_FEET_Y]) if prev is not None else 0.0
    grounded, djumped = raw[P.I_P_GROUNDED] > 0, raw[P.I_P_DJUMPED] > 0
    left, right = plats[:, 0] - plats[:, 2] / 2, plats[:, 0] + plats[:, 2] / 2
    tops = plats[:, 1] + plats[:, 3] / 2
    on = np.flatnonzero((np.abs(tops - feet) < LAND_TOL) & (x >= left - LAND_SIDE) & (x <= right + LAND_SIDE)) if grounded else []
    support = int(on[np.argmax(tops[on])]) if len(on) else -1
    profile, pk = None, 0
    fs, xs = np.empty(horizon, np.float32), np.empty(horizon, np.float32)
    for k in range(horizon):
        if k in jumps and (support >= 0 or not djumped):
            if support < 0:
                djumped = True
            profile, pk, support = (JUMP_PROFILE if support >= 0 else DJUMP_PROFILE), 0, -1
        x = float(np.clip(x + hs[k] * RUN, -X_LIMIT, X_LIMIT))
        if support >= 0:                                   # riding the platform down
            if left[support] - LAND_SIDE <= x <= right[support] + LAND_SIDE:
                feet -= sink
                vy = -sink
            else:
                support = -1
        if support < 0:
            if profile is not None and pk < len(profile):
                vy = profile[pk]
                pk += 1
            else:
                vy = max(vy - GRAVITY, -FALL_MAX)
            feet += vy
        fs[k], xs[k] = feet, x
    return fs, xs


def first_landing(raw: np.ndarray, feet_path, x_path, plats: np.ndarray, sink: float, from_k: int = 2):
    """(height gain over the feet now, step) of the first landing along a path, or (None, None)."""
    left, right = plats[:, 0] - plats[:, 2] / 2 - LAND_SIDE, plats[:, 0] + plats[:, 2] / 2 + LAND_SIDE
    top = plats[:, 1] + plats[:, 3] / 2
    feet0 = float(raw[P.I_P_FEET_Y])
    prev_f = feet0
    for k in range(1, len(feet_path) + 1):
        f, x = float(feet_path[k - 1]), float(x_path[k - 1])
        tk, tk1 = top - sink * k, top - sink * (k - 1)
        inside = (x >= left) & (x <= right)
        hit = inside & (((np.abs(f - tk) <= LAND_TOL) & (f - prev_f <= LAND_VY)) | ((prev_f >= tk1) & (f <= tk) & (f < prev_f)))
        if k >= from_k and hit.any():
            j = np.flatnonzero(hit)[np.argmax(tk[hit])]
            return float(tk[j] - feet0), k
        prev_f = f
    return None, None


def landing_features(raw: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """Per candidate move (PLANS): lands within 1 s, height gain at the landing / 230, steps to it / 15, and
    pit: the path reaches the pit line without landing."""
    f = np.zeros(N_LAND_FEAT, np.float32)
    if int(raw[P.I_STAGE_ORD]) != STAGE4:
        return f
    line, _ = pit_line_feet(raw)
    plats = _platforms(raw)
    if line is None or not len(plats):
        return f
    sink = _sink_speed(plats, prev)
    for i, (h, jumps) in enumerate(PLANS):
        fs, xs = simulate(raw, prev, h, jumps, plats=plats, sink=sink)
        g, k = first_landing(raw, fs, xs, plats, sink, from_k=1 if not jumps else 2)
        b = 4 * i
        if g is not None:
            f[b:b + 3] = (1.0, np.clip(g / 230.0, -3.0, 3.0), k / HORIZON)
        else:
            f[b + 3] = float(fs.min() <= line)
    return f
