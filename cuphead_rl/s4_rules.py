"""Stage-4 rules for the rule shield (S2Shield with stage label 3, train_ppo --s4-shield): where Ms. Chalice goes on
the sinking platforms, and what can hurt her there.

What hurts in Saltbaker's last stage (3000 recorded episodes of the stage-4 expert salt_s4_spec_v2, 4 HP, 2.6 hits a
fight): the two salt pillars 49% (85% of those while dashing: an air dash covers 330 px and the arena is 710 px wide
once they have closed in), the pit 38% (missing the next platform), the dark heart 11%.

The game's rules, from Assembly-CSharp (tools/gamecode/IL.cs) and the recordings:
  - pillars (SaltbakerLevelPillarHandler.move_horizontal_cr): centres lerp from +-650 to +-475 over phaseTime 20 s,
    then stay; 250 px wide hazards in the observation (|x| 597 at the start of a recorded stage, 475 from 20 s on).
    Over a 0.6 s horizon they move < 6 px: taken as standing still.
  - the heart (SaltbakerLevelHeart): 625 px/s (41.7 px a step) along the observed direction (I_HEART_DX/DY, 0.995
    cosine with its observed moves), bouncing off the camera's top and bottom and the pillars' inner faces
    (CheckBounds; the new direction gets a small pattern offset, taken as a mirror bounce). Parryable 95% of the
    time: touching it while her parry dash is on (Chalice parries with the dash) is a parry, not a hit, and bounces
    her up (OnParryComplete: velocity.y = parryPower, the dash ends, the platform manager resets).
  - platforms: one-way boxes 165-300 px wide sinking 19-23 px a step (median 21.8); standing feet are 11 px above a
    box's top; she stands while her x is within the span widened by 25 px (half her width); walking off an edge
    she falls (coyote time as on the floor).
  - the pit (LevelPit): her transform y (I_P_FEET_Y) below the pit line (I_PIT_Y, -501.5) is a hit.

rollout() is player_sim_nb.rollout's frame rules (LevelPlayerMotor) with the floor replaced by these platforms; it
also returns her feet and her parry (off, or the facing of the parry dash) every frame. danger() turns that into S2Shield's answer: the
first step a plan touches a hazard or reaches the pit line, unless a parry of the heart comes first (then the plan
counts as safe: the parry bounce lifts her).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import player_sim as S
from . import player_sim_nb as NB
from . import protocol as P
from .platforms import _platforms, _sink_speed
from .s2_predict import box_gap

STAGE4 = 3
FEET_ABOVE = 11.0          # standing feet above a platform box's top
STAND_SIDE = 25.0          # stands while x is within the span widened by this
FEET_TOL = 15.0            # grounded on a platform: feet within this of its standing height
SINK_DEFAULT = 21.8        # px a step when it cannot be measured
FLOOR4 = -345.0            # standing height on the floor in the stage's opening, before the platforms come
UP_SKIN = 2.0              # one-way: lands only if the feet were not more than this below the top a frame ago
HEART_SPEED = 625.0        # px/s (I_HEART_SPEED)
HEART_Y_LIM = 450.0        # heart centre within the camera centre +- this (recorded 1st..99th pct: -437..448)
HEART_X_GAP = 0.0          # heart centre turns this far inside a pillar's inner face (see heart_x_limits)
PILLAR_H_MIN = 900.0
HURT_PAD = {"pillar": 0.0, "heart": 0.0, "heart_pink": 0.0, "other": 0.0}
# Chalice's parry (LevelPlayerParryEffect.SetPlayer, AbstractParryEffect.Create / SetPlayer / lifetime_cr): a circle
# collider of radius 80 at (29.5, 10) from her centre (x mirrored with her facing), parented to her, so it moves
# with her; it lives 0.3 s (her dash) and is cancelled when she lands, is hit or starts an EX
PARRY_R, PARRY_DX, PARRY_DY = 80.0, 29.5, 10.0

F32 = np.float32


# ---------------------------------------------------------------------------------------------------------------
# platforms
def platform_arrays(raw: np.ndarray, prev: np.ndarray | None):
    """(left, right, standing height, sink in px per step) of the platforms in view, each (m,). Each platform's
    sink is its own move since the last observation (same width, within 80 px), else the median of the others,
    else SINK_DEFAULT. In the stage's opening, while the pillars' phase timer is still 0 (I_PILLAR_TIMER; the first
    platforms already fall in then), the floor is there too: one more wide platform at the floor's standing height
    (FLOOR4, or her feet if she stands on it) that does not sink."""
    pl = _platforms(raw)
    floor = None
    if raw[P.I_PILLAR_TIMER] == 0:
        feet = float(raw[P.I_P_FEET_Y])
        stand = feet if raw[P.I_P_GROUNDED] > 0 and abs(feet - FLOOR4) < 40 else FLOOR4
        floor = (np.array([-2000.0]), np.array([2000.0]), np.array([stand]), np.zeros(1))
    if not len(pl):
        if floor is not None:
            return floor
        z = np.zeros(0)
        return z, z, z, z
    left = (pl[:, 0] - pl[:, 2] / 2).astype(np.float64)
    right = (pl[:, 0] + pl[:, 2] / 2).astype(np.float64)
    stand = (pl[:, 1] + pl[:, 3] / 2 + FEET_ABOVE).astype(np.float64)
    sink = np.full(len(pl), np.nan)
    old = _platforms(prev) if prev is not None and int(prev[P.I_STAGE_ORD]) == STAGE4 else np.zeros((0, 5))
    for i, r in enumerate(pl):
        c = old[np.abs(old[:, 2] - r[2]) < 1.0] if len(old) else old
        if len(c):
            j = np.argmin(np.hypot(c[:, 0] - r[0], c[:, 1] - r[1]))
            dy = c[j, 1] - r[1]
            if np.hypot(c[j, 0] - r[0], dy) < 80.0 and 10.0 <= dy <= 35.0:
                sink[i] = dy
    ok = ~np.isnan(sink)
    sink[~ok] = np.median(sink[ok]) if ok.any() else SINK_DEFAULT
    if floor is not None:
        return tuple(np.concatenate([a, b]) for a, b in zip((left, right, stand, sink), floor))
    return left, right, stand, sink


def support_of(raw: np.ndarray, left, right, stand) -> int:
    """The platform she stands on (index), -1 in the air, -2 grounded on something that is not a platform in view
    (the floor before it falls away): it then stays where it is."""
    if raw[P.I_P_GROUNDED] <= 0:
        return -1
    feet, x = float(raw[P.I_P_FEET_Y]), float(raw[P.I_P_X])
    ok = (np.abs(stand - feet) < FEET_TOL) & (x >= left - STAND_SIDE) & (x <= right + STAND_SIDE)
    if ok.any():
        return int(np.flatnonzero(ok)[np.argmax(stand[ok])])
    return -2


# ---------------------------------------------------------------------------------------------------------------
# her movement on the platforms (player_sim_nb.rollout with platforms instead of the stage-2 floor)
B_DASH, B_AIR1, B_AIR2, B_DUCK, B_STAND = NB.B_DASH, NB.B_AIR1, NB.B_AIR2, NB.B_DUCK, NB.B_STAND
NONE, BUF_JUMP, BUF_DASH, BUF_SUPER = NB.NONE, NB.BUF_JUMP, NB.BUF_DASH, NB.BUF_SUPER


@njit(cache=True)
def rollout(s0, plans, a_prev, frames, pl, pr, pstand, psink, support0):
    """s0, plans, a_prev as player_sim_nb.rollout; pl, pr, pstand (m,): platform spans and standing heights now;
    psink (m,): px each sinks per frame; support0: support_of(). Returns the hurt box (n, K*frames, 4), the feet
    (n, K*frames), the parry (n, K*frames: 0 off, else the facing of the parry dash, +-1) and whether she rolls
    (n, K*frames: a duck dash, no damage) after every frame."""
    n, K = plans.shape[0], plans.shape[1]
    KF = K * frames
    out = np.empty((n, KF, 4))
    feet_out = np.empty((n, KF))
    parry_out = np.zeros((n, KF))
    inv_out = np.zeros((n, KF), np.bool_)
    m = pl.shape[0]
    z32 = F32(0.0)
    one32 = F32(1.0)
    DT32, DTD, C_FALL, G32 = NB.DT32, NB.DTD, NB.C_FALL, NB.G32
    for p in range(n):
        x = s0[0]
        feet = s0[1]
        yv = F32(s0[2])
        grounded = s0[3] != 0.0
        jstate = int(s0[4])
        jtimer = F32(s0[5])
        tia = F32(s0[6])
        djumped = s0[7] != 0.0
        dstate = int(s0[8])
        dtimer = F32(s0[9])
        ddir = F32(s0[10])
        gdash = s0[11] != 0.0
        tsgd = F32(s0[12])
        pcool = s0[13] != 0.0
        pcool_t = F32(s0[14])
        duckd = s0[15] != 0.0
        buf = int(s0[16])
        tbuf = F32(s0[17])
        face = F32(s0[18])
        locked = s0[19] != 0.0
        move = F32(s0[20])
        dashv = F32(s0[21])
        parry = s0[22] != 0.0
        ex_t = int(s0[23])
        ex_kb = s0[24] != 0.0
        ex_air = s0[25] != 0.0
        meter = F32(s0[26])
        nograv = int(s0[27])
        ducking = s0[30] != 0.0
        bstate = int(s0[31])
        wl = s0[32]
        wr = s0[33]
        support = support0
        if not grounded:
            support = -1
        pa2, pa4, pa5 = a_prev[2], a_prev[4], a_prev[5]
        i = 0
        for k in range(K):
            a0, a1, a2, a4, a5, a6 = plans[p, k, 0], plans[p, k, 1], plans[p, k, 2], plans[p, k, 4], plans[p, k, 5], plans[p, k, 6]
            h = F32(-1.0) if a0 == 1 else (F32(1.0) if a0 == 2 else z32)
            hm = F32(h * NB.MOVE32)
            down = a1 == 2
            vnz = a1 > 0
            jump = a2 > 0
            dash = a4 > 0
            lock = a6 > 0
            sup = a5 > 0
            pj, pd, ps = pa2 > 0, pa4 > 0, pa5 > 0
            for f in range(frames):
                first = f == 0
                jdown = first and jump and not pj
                jup = first and (not jump) and pj
                ddown = first and dash and not pd
                sdown = first and sup and not ps
                st = dstate
                two = st == 1 or st == 2
                if two:
                    bstate = B_DASH
                elif not grounded:
                    bstate = B_AIR2 if djumped else B_AIR1
                elif ducking:
                    bstate = B_DUCK
                else:
                    bstate = B_STAND
                feet_prev = feet
                busy = False
                if ex_t >= 0:
                    ex_t += 1
                    frozen = ex_t <= NB.EX_FREEZE
                    kb = ex_t > NB.EX_FREEZE and ex_t <= NB.EX_KB_END
                    if ex_t > NB.EX_KB_END:
                        ex_t = -1
                        yv = z32
                        nograv = 2
                        jstate = 0 if grounded else 2
                    busy = frozen or kb
                    if kb:
                        if jdown:
                            buf = BUF_JUMP
                            tbuf = z32
                        elif ddown:
                            buf = BUF_DASH
                            tbuf = z32
                        elif sdown:
                            buf = BUF_SUPER
                            tbuf = z32
                        tbuf = F32(tbuf + DT32)
                        vx = F32(-face * NB.KB32) if ex_kb else z32
                        x = x + np.float64(F32(vx * DT32))
                        if x < wl:
                            x = wl
                        if x > wr:
                            x = wr
                if not busy:
                    d1, d4 = st == 1, st == 4
                    if h != z32:
                        face = h
                    tbuf = F32(tbuf + DT32)
                    tsgd = F32(tsgd + DT32)
                    if two and jdown:
                        buf = BUF_JUMP
                        tbuf = z32
                    start = False
                    if st == 0 and (ddown or (buf == BUF_DASH and tbuf < NB.BUFFER32)) and not (grounded and tsgd <= NB.GDCD32):
                        start = True
                        duck_now = down and (not locked) and grounded
                        buf = NONE
                        dstate = 1
                        ddir = face
                        gdash = grounded
                        duckd = duck_now
                        if jstate == 1:
                            jstate = 2
                        move = z32
                    if d1:
                        dstate = 2
                        if (not duckd) and (not pcool):
                            parry = True
                            pcool = True
                    if two:
                        dashv = F32(NB.DASH32 * ddir)
                        dtimer = F32(dtimer + DT32)
                        yv = z32
                        if dtimer >= NB.DASH_TIME32:
                            dstate = 4
                            dtimer = z32
                            dashv = z32
                    if d4:
                        if grounded:
                            dstate = 0
                            if gdash:
                                tsgd = z32
                            pcool = False
                            pcool_t = z32
                        else:
                            gdash = False
                        duckd = False
                        if not pcool:
                            dstate = 0
                        else:
                            pcool_t = F32(pcool_t + DT32)
                            if pcool_t >= NB.PCD32:
                                pcool = False
                                pcool_t = z32
                    nh = not (start or two)
                    if nh and jstate == 0 and (jdown or (buf == BUF_JUMP and tbuf < NB.BUFFER32)):
                        buf = NONE
                        jstate = 1
                        grounded = False
                        tia = z32
                        yv = NB.JUMP1_32
                        jtimer = DT32
                    if nh and jstate == 1:
                        stop = (not jump) or jtimer >= NB.HOLD_MAX32 or jup
                        if jtimer >= NB.HOLD_MIN32 and stop:
                            jstate = 2
                            jtimer = z32
                        yv = NB.JUMP2_32 if djumped else NB.JUMP1_32
                        jtimer = F32(jtimer + DT32)
                    if nh and (not djumped) and jstate == 2 and (jdown or (buf == BUF_JUMP and tbuf < NB.BUFFER32)):
                        buf = NONE
                        if dstate == 4 and not parry:
                            dstate = 0
                        jstate = 1
                        if grounded:
                            yv = z32
                        grounded = False
                        djumped = True
                        yv = NB.JUMP2_32
                        jtimer = DT32
                    g = grounded
                    if nh:
                        locked = lock and g
                    ducking = down and (not locked) and g
                    still = (down and g) or locked
                    if nh:
                        move = z32 if still else hm
                    dashing = dstate == 1 or dstate == 2
                    fall = g or not dashing
                    if nograv == 1:
                        fall = False
                    if nograv > 0:
                        nograv -= 1
                    if fall:
                        t = F32(yv + G32)
                        yv = one32 if t > one32 else t
                    air = not g
                    if air:
                        tia = F32(tia + DT32)
                        if jstate == 0 and tia > NB.COYOTE32:
                            jstate = 2
                    # Move: walls, then the platforms instead of the floor
                    x = x + np.float64(F32(move + dashv)) * DTD
                    if x < wl:
                        x = wl
                    if x > wr:
                        x = wr
                    if not grounded:
                        support = -1
                    if grounded:
                        if support >= 0:
                            if x < pl[support] - STAND_SIDE or x > pr[support] + STAND_SIDE:
                                grounded = False          # walked (or dashed) off its edge
                                support = -1
                                yv = z32
                                tia = z32
                            else:
                                feet = pstand[support] - psink[support] * (i + 1)
                        # support -2: the ground she stands on stays put
                    else:
                        feet = feet - C_FALL * np.float64(yv)
                        if yv > z32 and m > 0:
                            best = -1
                            for j in range(m):
                                if x < pl[j] - STAND_SIDE or x > pr[j] + STAND_SIDE:
                                    continue
                                top_now = pstand[j] - psink[j] * (i + 1)
                                top_prev = pstand[j] - psink[j] * i
                                if feet_prev >= top_prev - UP_SKIN and feet <= top_now + S.LAND_SKIN:
                                    if best < 0 or top_now > pstand[best] - psink[best] * (i + 1):
                                        best = j
                            if best >= 0:
                                support = best
                                feet = pstand[best] - psink[best] * (i + 1)
                                grounded = True
                                djumped = False
                                jstate = 0
                                parry = False
                                yv = z32
                                tsgd = NB.TSGD_LAND32
                                ex_air = False
                    exb = buf == BUF_SUPER and tbuf < NB.BUFFER32
                    if (sdown or exb) and meter >= NB.EXMIN32 and (grounded or not ex_air) and ex_t < 0:
                        dashing = dstate == 1 or dstate == 2
                        ex_t = 0
                        ex_kb = (not (h == z32 and vnz)) or dashing
                        meter = F32(meter - NB.EXCOST32)
                        if not grounded:
                            ex_air = True
                        if exb:
                            buf = NONE
                        if dashing:
                            dstate = 4
                            dashv = z32
                            dtimer = z32
                        move = z32
                out[p, i, 0] = x
                out[p, i, 1] = feet + NB.B_OFF[bstate]
                out[p, i, 2] = NB.WIDTH
                out[p, i, 3] = NB.B_H[bstate]
                feet_out[p, i] = feet
                if parry and (dstate == 1 or dstate == 2):
                    parry_out[p, i] = ddir
                inv_out[p, i] = (dstate == 1 or dstate == 2) and duckd
                i += 1
            pa2, pa4, pa5 = a2, a4, a5
    return out, feet_out, parry_out, inv_out


def rollout_plans(tracker, plans: np.ndarray, raw: np.ndarray, prev: np.ndarray | None):
    """Tracker (player_sim.Tracker following the real player) + plans (n, K, 7) -> boxes (n, KF, 4), feet (n, KF),
    parry (n, KF; 0 off, else its facing), rolling (n, KF; no damage), from the platforms in raw."""
    left, right, stand, sink = platform_arrays(raw, prev)
    sup = support_of(raw, left, right, stand)
    return rollout(NB.pack(tracker.sim), np.ascontiguousarray(plans, np.int64),
                   np.ascontiguousarray(tracker.a_prev, np.int64), S.FRAMES,
                   left, right, stand, sink / S.FRAMES, sup)


# ---------------------------------------------------------------------------------------------------------------
# hazards
def _hazard_rows(raw: np.ndarray):
    n = min(int(raw[P.I_N_HAZ]), P.MAX_HAZ)
    H = raw[P.HEADER:P.HEADER + n * P.HAZ_DIM].reshape(n, P.HAZ_DIM)
    ids = raw[P.HAZ_ID0:P.HAZ_ID0 + n].astype(np.int64) if len(raw) >= P.OBS_LEN_V036 else np.arange(1, n + 1)
    return H, ids


def classify(h) -> str | None:
    """'pillar', 'heart' / 'heart_pink' or 'other' for a hazard row; None for what cannot hurt (own shots)."""
    x, y, w, hh, ty, par = (float(v) for v in h)
    if w <= 0 or ty == 4:
        return None
    if ty == 1 and hh > PILLAR_H_MIN:
        return "pillar"
    if ty == 1 and 100 < w < 140 and 100 < hh < 140:
        return "heart_pink" if par > 0 else "heart"
    return "other"


class S4Predictor:
    """Feed every raw observation in order with update(raw); predict(H) gives every hazard's box 1..H steps ahead:
    pillars stand still, the heart flies and bounces as the game moves it, anything else keeps its last move."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.last: dict[int, tuple[float, float]] = {}
        self.rows: list[tuple[int, str, np.ndarray]] = []
        self.raw = None

    def update(self, raw: np.ndarray) -> None:
        self.raw = raw
        H, ids = _hazard_rows(raw)
        rows, seen = [], {}
        for h, i in zip(H, ids):
            c = classify(h)
            if c is None:
                continue
            rows.append((int(i), c, np.array(h[:4], np.float64), self.last.get(int(i))))
            seen[int(i)] = (float(h[0]), float(h[1]))
        self.rows = rows
        self.last = seen

    def current(self) -> np.ndarray:
        return np.array([r[2] for r in self.rows], np.float32).reshape(-1, 4)

    def heart_x_limits(self) -> tuple[float, float]:
        """x range of the heart's centre: the pillars' inner faces (the observation's boxes) minus HEART_X_GAP."""
        lo, hi = -1e9, 1e9
        for _, c, b, _ in self.rows:
            if c == "pillar":
                if b[0] < 0:
                    lo = max(lo, b[0] + b[2] / 2 + HEART_X_GAP)
                else:
                    hi = min(hi, b[0] - b[2] / 2 - HEART_X_GAP)
        return lo, hi

    def predict(self, H: int) -> tuple[np.ndarray, list[str]]:
        out = np.zeros((H, len(self.rows), 4), np.float32)
        cls = []
        raw = self.raw
        for j, (_, c, b, prev) in enumerate(self.rows):
            cls.append(c)
            out[:, j, 2:] = b[2:]
            if c == "pillar":
                out[:, j, :2] = b[:2]
            elif c.startswith("heart"):
                moving = raw[P.I_HEART_MOVING] > 0
                d = np.array([raw[P.I_HEART_DX], raw[P.I_HEART_DY]], np.float64)
                nd = np.hypot(*d)
                sp = float(raw[P.I_HEART_SPEED]) or HEART_SPEED
                v = d / nd * sp / 60.0 if moving and nd > 0.5 else np.zeros(2)
                xlo, xhi = self.heart_x_limits()
                cy = float(raw[P.I_CAM_Y])
                ylo, yhi = cy - HEART_Y_LIM, cy + HEART_Y_LIM
                x, y = float(b[0]), float(b[1])
                for k in range(H):
                    for _ in range(S.FRAMES):
                        x += v[0]
                        y += v[1]
                        if (x < xlo and v[0] < 0) or (x > xhi and v[0] > 0):
                            v[0] = -v[0]
                        if (y < ylo and v[1] < 0) or (y > yhi and v[1] > 0):
                            v[1] = -v[1]
                    out[k, j, 0], out[k, j, 1] = x, y
            else:
                vx, vy = (b[0] - prev[0], b[1] - prev[1]) if prev is not None else (0.0, 0.0)
                for k in range(H):
                    out[k, j, 0], out[k, j, 1] = b[0] + vx * (k + 1), b[1] + vy * (k + 1)
        return out, cls


# ---------------------------------------------------------------------------------------------------------------
def danger(pb, feet, parry, hazards, pit_line: float | None, margin: float, horizon: int, no_hit: int, inv=None):
    """S2Shield._danger for stage 4: for each plan the first step (1..horizon) she comes within `margin` px of a hurt
    area or her feet go below the pit line, unless she parries the pink heart before that (its box meets her parry
    circle, PARRY_R around her centre + (PARRY_DX x facing, PARRY_DY), while the parry is on): then no_hit, the
    parry bounces her up. Touching the pink heart while the parry is on is never a hit. Also the smallest gap over
    the horizon. pb (n, KF, 4), feet (n, KF), parry (n, KF: 0 off, else the facing); hazards = (hf (KF, N, 4),
    live (KF, N), pad (N,), pink (N,) bool) or None; inv (n, KF): she rolls (a duck dash), no hazard hurts her (the
    pit still does)."""
    n, KF = feet.shape
    F = KF // horizon
    big = KF + 1
    on = parry != 0
    if hazards is None:
        g = np.full((n, KF), 1e4)
        first_parry = np.full(n, big)
        touch = np.zeros((n, KF), bool)
    else:
        hf, live, pad, pink = hazards
        gap = box_gap(hf[None, :, :, 0], hf[None, :, :, 1], hf[None, :, :, 2], hf[None, :, :, 3],
                      pb[:, :, None, 0], pb[:, :, None, 1], pb[:, :, None, 2], pb[:, :, None, 3])   # (n, KF, N)
        gap = np.where(live[None], np.maximum(gap - pad, 0.0), 1e4)
        hurt = (gap <= margin) & ~(pink[None, None, :] & on[:, :, None])
        touch = hurt.any(2)
        g = gap.min(2)
        if inv is not None:
            touch = touch & ~inv
            g = np.where(inv, 1e4, g)
        if pink.any():
            hp = hf[:, pink]                                                                      # (KF, M, 4)
            cx = (pb[:, :, 0] + PARRY_DX * parry)[:, :, None]
            cy = (pb[:, :, 1] + PARRY_DY)[:, :, None]
            dx = np.maximum(np.abs(cx - hp[None, :, :, 0]) - hp[None, :, :, 2] / 2, 0.0)
            dy = np.maximum(np.abs(cy - hp[None, :, :, 1]) - hp[None, :, :, 3] / 2, 0.0)
            parried = ((dx * dx + dy * dy <= PARRY_R * PARRY_R) & live[None][:, :, pink]).any(2) & on   # (n, KF)
            first_parry = np.where(parried.any(1), parried.argmax(1), big)
        else:
            first_parry = np.full(n, big)
    if pit_line is not None:
        touch = touch | (feet < pit_line)
    first_touch = np.where(touch.any(1), touch.argmax(1), big)
    hit = first_touch < first_parry
    first = np.where(hit, first_touch // F + 1, no_hit)
    gs = g.reshape(n, horizon, F).min(2)
    return first, gs.min(1)
